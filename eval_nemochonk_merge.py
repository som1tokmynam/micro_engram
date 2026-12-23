"""
How much of a NemoChonk LoRA survives the merge back into MXFP4 experts: held-out loss of the same rows
under four variants of one model (all GPUs, the trainer's sharding and tokenization):

  base               no LoRA at all
  lora               every adapter applied, unmerged (what training optimized)
  merged-nearest     routed experts = MXFP4(W + scale B A), round to nearest (ties to even), on their
                     original block scales -- what merge_lora.py writes by default; trunk LoRA unmerged
                     (its bf16 merge is near-exact), so only the expert merge differs from `lora`
  merged-stochastic  the same with stochastic rounding (merge_lora.py --expert-rounding stochastic --seed N)

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc-per-node 6 eval_nemochonk_merge.py \\
        --config configs/your_training.yaml --adapter /path/to/run/checkpoint-N \\
        --data held_out.jsonl --rows 36 [--seeds 0 1 2]

--data: a .jsonl in the same format as the training data (the first dataset's mappings apply); without it
the training data's own rows are used (then the numbers say how well the run fits its data, not how it
generalizes). --rows: packed rows of sequence_len tokens (spread over the GPUs). Prints, per variant: mean
loss over the trained tokens, the share of the base -> lora improvement it keeps, and how many expert values
the rounding changed. Needs the GPUs to itself (not alongside a training run).
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from micro_engram.nemochonk.lora import ADAPTER_CONFIG, ADAPTER_FILE  # noqa: E402
from micro_engram.nemochonk.quant import dequant_mxfp4, requant_mxfp4  # noqa: E402
from micro_engram.nemochonk.train import build_model, load_config, setup_dist  # noqa: E402
from micro_engram.train.data import collate, pack  # noqa: E402


def run_config(args):
    """The training config with the adapter's own LoRA shapes (so its tensors fit) and the eval data."""
    cfg = load_config(args.config)
    with open(os.path.join(args.adapter, ADAPTER_CONFIG)) as f:
        ac = json.load(f)
    upd = {"lora_groups": ac["lora_groups"], "lora_r": ac["r"], "lora_alpha": ac["alpha"],
           "peft_use_rslora": ac.get("rslora", False), "lora_dropout": 0.0,
           "expert_lora_r": ac.get("expert_r"), "expert_lora_alpha": ac.get("expert_alpha"),
           "activation_offloading": False, "expert_parallel": True}
    if args.data:
        ds = cfg.datasets[0].model_copy(update={"path": args.data})
        upd.update(datasets=[ds], dataset_prepared_path=None)
    return cfg.model_copy(update=upd), ac


@torch.no_grad()
def load_adapter(model, folder):
    from safetensors.torch import load_file

    sd = load_file(os.path.join(folder, ADAPTER_FILE))
    rep = dict(model.lora_named_parameters())
    missing = [n for n in rep if n not in sd]
    if missing:
        raise KeyError(f"{folder}: adapter lacks {len(missing)} tensors, e.g. {missing[:3]}")
    for n, p in rep.items():
        p.copy_(sd[n].to(p.dtype))
    if model.local_lora_named_parameters():
        model.load_expert_lora(sd)


@torch.no_grad()
def eval_loss(model, batches):
    total = torch.zeros((), dtype=torch.float64, device=model.device)
    count = torch.zeros((), dtype=torch.float64, device=model.device)
    for b in batches:
        s, n = model.loss_sum(b["input_ids"], b["position_ids"], b["labels"])
        model.end_step()
        total += s.double()
        count += n.double()
    dist.all_reduce(total)
    dist.all_reduce(count)
    return float(total / count.clamp_min(1)), int(count)


class Switch:
    """Turns LoRA on / off and swaps the routed experts' packed weights between the original and merged."""

    def __init__(self, model):
        self.model = model
        self.trunk = [m for m in model.module.modules() if getattr(m, "lora_A", None) is not None]
        self.trunk_scale = [m.lora_scale for m in self.trunk]
        self.experts = [model.module.layers[b].experts for b in model.ep]
        self.expert_scale = [ex.lora_scale for ex in self.experts]
        # originals stay on the CPU: the GPU holds one version at a time
        self.orig = [(ex.w1_packed.detach().cpu(), ex.w2_packed.detach().cpu()) for ex in self.experts]

    def set(self, trunk_lora, expert_lora):
        for m, s in zip(self.trunk, self.trunk_scale):
            m.lora_scale = s if trunk_lora else 0.0
        for ex, s in zip(self.experts, self.expert_scale):
            ex.lora_scale = s if expert_lora else 0.0

    @torch.no_grad()
    def restore(self):
        for ex, (w1, w2) in zip(self.experts, self.orig):
            ex.w1_packed.copy_(w1.to(ex.w1_packed.device))
            ex.w2_packed.copy_(w2.to(ex.w2_packed.device))

    @torch.no_grad()
    def merge(self, rounding, seed, chunk=16):
        """Each local expert's w1 / w2 <- MXFP4(W + scale B A) on its block scales; returns (changed, total)
        expert values on this GPU."""
        changed = total = 0
        for li, (ex, s) in enumerate(zip(self.experts, self.expert_scale)):
            if not ex.has_lora():
                continue
            for w, A, B in (("w1", ex.lora_A1, ex.lora_B1), ("w2", ex.lora_A2, ex.lora_B2)):
                packed, scale = getattr(ex, f"{w}_packed"), getattr(ex, f"{w}_scale")
                g = torch.Generator(device=packed.device).manual_seed(
                    seed * 1_000_003 + self.model.rank * 1009 + li * 2 + (w == "w2"))
                for a in range(0, packed.shape[0], chunk):
                    b = min(a + chunk, packed.shape[0])
                    old = dequant_mxfp4(packed[a:b], scale[a:b], torch.float32)
                    new = requant_mxfp4(old + torch.bmm(B[a:b].float(), A[a:b].float()) * s, scale[a:b],
                                        rounding, g)
                    changed += int((dequant_mxfp4(new, scale[a:b], torch.float32) != old).sum())
                    total += old.numel()
                    packed[a:b].copy_(new)
        return changed, total


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="the training YAML (base model, tokenization, data mappings)")
    ap.add_argument("--adapter", required=True, help="a checkpoint-N folder or the run's output_dir")
    ap.add_argument("--data", help="held-out .jsonl (default: the training data)")
    ap.add_argument("--rows", type=int, default=36, help="packed rows of sequence_len tokens")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0], help="stochastic rounding seeds (one variant each)")
    args = ap.parse_args(argv)

    from micro_engram.nemochonk.data import Tekken, prepare

    cfg, ac = run_config(args)
    rank, world, device = setup_dist(cfg.ddp_timeout)
    log = (lambda m: print(m, flush=True)) if rank == 0 else (lambda m: None)
    tok = Tekken(cfg.base_model, cfg.reasoning_effort)
    samples = prepare(cfg, tok, rank, barrier=dist.barrier)
    bins = pack(samples.lengths(), cfg.sequence_len, seed=1234)[:args.rows]
    mine = bins[rank::world]
    if len(mine) != len(bins[0::world]):  # every GPU must run the same number of rows (collectives)
        mine = mine + [[]] * (len(bins[0::world]) - len(mine))
    batches = []
    for b in mine:
        c = collate(samples, [b] if b else [[]], cfg.sequence_len, tok.pad_id)
        batches.append({k: v.reshape(-1).to(device) for k, v in c.items()})
    log(f"[eval] {len(bins)} rows of {cfg.sequence_len} tokens ({'held-out ' + args.data if args.data else 'TRAINING data'}); "
        f"adapter {args.adapter}: r={ac['r']}, groups {', '.join(ac['lora_groups'])}"
        + (f", expert r={ac['expert_r']}" if ac.get("expert_r") else ""))

    t0 = time.time()
    model = build_model(cfg, rank, world, device)
    model.module.eval()
    load_adapter(model, args.adapter)
    sw = Switch(model)
    log(f"[eval] model + adapter loaded in {time.time() - t0:.0f} s")

    if ac.get("expert_merge_aware"):
        log("[eval] this adapter was trained with expert_merge_aware: `merged-nearest` is the model it trained; "
            "`lora` (unrounded experts) is not")
    res = []

    def run(name, trunk, expert, merge=None):
        sw.restore()
        changed = total = 0
        if merge is not None:
            changed, total = sw.merge(*merge)
        sw.set(trunk, expert)
        t = time.time()
        loss, n = eval_loss(model, batches)
        ct = torch.tensor([changed, total], dtype=torch.float64, device=device)
        dist.all_reduce(ct)
        res.append((name, loss, float(ct[0] / ct[1].clamp_min(1)) if merge else None))
        log(f"[eval] {name:22s} loss {loss:.5f} over {n:,} tokens ({time.time() - t:.0f} s)")

    run("base", False, False)
    run("lora", True, True)
    has_experts = any(ex.has_lora() for ex in sw.experts)
    if has_experts:
        run("merged-nearest", True, False, ("nearest", 0))
        for s in args.seeds:
            run(f"merged-stochastic s{s}", True, False, ("stochastic", s))
    else:
        log("[eval] this adapter has no expert LoRA: nothing to merge into the experts (trunk merge is bf16)")
    sw.restore()

    base, lora = res[0][1], res[1][1]
    gain = base - lora
    log("\n[eval] variant                 loss      vs lora   keeps of base->lora gain   expert values changed")
    for name, loss, ch in res:
        keep = "" if name == "base" or abs(gain) < 1e-12 else f"{100 * (base - loss) / gain:6.1f}%"
        log(f"[eval] {name:22s} {loss:.5f}  {loss - lora:+.5f}   {keep:>10s}               "
            + ("" if ch is None else f"{100 * ch:.3f}%"))
    log(f"[eval] (ppl: base {math.exp(base):.3f}, lora {math.exp(lora):.3f})")
    return res, [b for b in bins]


if __name__ == "__main__":
    main()
    dist.destroy_process_group()
