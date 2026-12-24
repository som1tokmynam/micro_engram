"""CPU tests for LoRA + train_phases in micro_engram.train. Run: python test_train_lora.py

Same tiny Gemma 4 / data as test_train.py, 2 processes on gloo:
  1. config: LoRA keys accepted with adapter: lora; rank 1, LoRA keys without adapter and bad
     phases are errors
  2. step 1 (lora_B = 0) gives the plain HF loss; LoRA wraps q/k/v/o/gate/up/down of every layer
  3. phases: LoRA-only steps move only LoRA and never call the engram; engram-only steps move
     only the engram while LoRA still acts (frozen); combined steps move both
  4. LoRA gradients match a single-process reference (HF model + the same adapter, unsharded, bf16):
     cosine of all gradients together and their total size (per-matrix bf16 noise is large here)
  5. the PEFT adapter written by the trainer, loaded with PEFT, gives the trainer's loss
  6. save -> resume -> next step identical (LoRA, its AdamW state, the engram, part starts)
  7. LR per part: warmup from the part's first step, epoch decay counted from its first epoch
"""
import json
import os
import shutil
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["MICRO_ENGRAM_CPU"] = "1"

from test_train import V, _engram_state, _init, _trainer, base_cfg, make_assets  # noqa: E402

FAIL = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""), flush=True)
    if not ok:
        FAIL.append(name)


def lora_cfg(root, model_dir, data, out, **over):
    c = base_cfg(root, model_dir, data, out, adapter="lora", lora_r=4, lora_alpha=8, lora_lr=2e-2,
                 peft_use_rslora=True)
    c.update(over)
    return c


def lora_state(t):
    return {n: (p.full_tensor() if hasattr(p, "full_tensor") else p).detach().clone() for n, p in t.lora_named}


def changed(a, b):
    return {k for k in a if not torch.equal(a[k], b[k])}


def worker(rank, world, port, root, model_dir, data, q):
    _init(rank, world, port)
    from transformers import Gemma4ForCausalLM

    res = {}
    out = os.path.join(root, "lora_a")
    # 4 steps per epoch on this data: phases at 0.5 / 0.75 / 1.0 = 2 lora, 1 engram, 1 both
    phases = [{"until_epoch": 0.5, "train": ["lora"]}, {"until_epoch": 0.75, "train": ["engram"]},
              {"until_epoch": 1.0, "train": ["lora", "engram"]}]
    cfg = lora_cfg(root, model_dir, data, out, train_phases=phases, lr_scheduler="constant")
    t = _trainer(cfg)
    res["n_wrapped"] = len(t.lora)
    res["steps_per_epoch"] = t.plan.steps_per_epoch(0)

    # 2. step 1 == plain HF (lora_B = 0, engram skipped)
    micro = t.plan.micro_batches(0, 0, rank)
    batches = [t._micro_batch(b) for b in micro]
    ref = Gemma4ForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa")
    s = torch.zeros(2)
    with torch.no_grad():
        for b in batches:
            lg = ref(input_ids=b["input_ids"], position_ids=b["position_ids"]).logits.float()
            s[0] += torch.nn.functional.cross_entropy(lg.reshape(-1, V), b["labels"].reshape(-1), ignore_index=-100,
                                                      reduction="sum")
            s[1] += (b["labels"] != -100).sum()
    dist.all_reduce(s)
    res["ref_loss"] = float(s[0] / s[1])

    calls = {"n": 0}
    for sl in t.slots:
        sl.engram.register_forward_hook(lambda *a: calls.__setitem__("n", calls["n"] + 1))

    # 3. phases, step by step (as the loop drives them)
    hist = []
    for k in range(res["steps_per_epoch"]):
        e0, l0, c0 = _engram_state(t), lora_state(t), calls["n"]
        logs = t.train_step(t.plan.micro_batches(0, k, rank))
        t.global_step += 1
        t.step_in_epoch += 1
        e1, l1 = _engram_state(t), lora_state(t)
        hist.append({"phase": logs["phase"], "loss": logs["loss"], "engram_moved": bool(changed(e0, e1)),
                     "lora_moved": bool(changed(l0, l1)), "engram_calls": calls["n"] - c0,
                     "lora_lr": logs.get("lora_lr"), "lr": logs.get("learning_rate")})
    res["hist"] = hist
    res["first_loss"] = hist[0]["loss"]

    # 4. LoRA gradients == single-process reference (fresh trainer, B randomized, engram off)
    t4 = _trainer(lora_cfg(root, model_dir, data, os.path.join(root, "lora_g"), train_phases=[
        {"until_epoch": 1.0, "train": ["lora"]}], lr_scheduler="constant"))
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for n, p in t4.lora_named:
            full = torch.randn(p.shape, generator=g) * 0.1
            if hasattr(p, "to_local"):
                from torch.distributed.tensor import distribute_tensor

                p.copy_(distribute_tensor(full, p.device_mesh, p.placements))
            else:
                p.copy_(full)
    full_lora = lora_state(t4)
    t4._set_phase()
    mb = t4._micro_batch(t4.plan.micro_batches(0, 0, rank)[0])
    cnt = torch.tensor([(mb["labels"] != -100).sum()], dtype=torch.float32)
    dist.all_reduce(cnt)
    # train_step's scale: world / all tokens, then FSDP2 averages over GPUs (NCCL AVG). gloo sums
    # instead and train_step divides by world: the same here, so this is the trainer's gradient
    t4.forward_loss(mb, world / float(cnt))
    mine = {n: (p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad).clone() / world
            for n, p in t4.lora_named}
    # reference: plain HF + the same LoRA, both GPUs' micro-batches in one process
    import copy

    from micro_engram.train.lora import LoRALinear

    refm = copy.deepcopy(ref)  # bf16 like the trainer: Gemma 4's gradients are touchy, fp32 vs bf16 differs ~20%
    for n, _ in t4.lora_named:
        mod = n.rsplit(".", 1)[0]
        parent, child = ("model." + mod).rsplit(".", 1)
        par = refm.get_submodule(parent)
        if not isinstance(getattr(par, child), LoRALinear):
            setattr(par, child, LoRALinear(getattr(par, child), 4, 8, 0.0, True))
    for n, _ in t4.lora_named:
        getattr(refm.get_submodule("model." + n.rsplit(".", 1)[0]), n.rsplit(".", 1)[1]).data.copy_(full_lora[n])
    gathered = [None] * world
    dist.all_gather_object(gathered, {k: v.cpu() for k, v in mb.items()})
    tot = torch.zeros(())
    for b in gathered:
        lg = refm(input_ids=b["input_ids"].reshape(1, -1), position_ids=b["position_ids"].reshape(1, -1)).logits
        tot = tot + torch.nn.functional.cross_entropy(lg.float().reshape(-1, V), b["labels"].reshape(-1),
                                                      ignore_index=-100, reduction="sum")
    (tot / float(cnt)).backward()
    a_all, r_all = [], []
    for n, _ in t4.lora_named:
        rg = refm.get_submodule("model." + n.rsplit(".", 1)[0])
        rg = getattr(rg, n.rsplit(".", 1)[1]).grad.float()
        a_all.append(mine[n].reshape(-1))
        r_all.append(rg.reshape(-1))
    a_all, r_all = torch.cat(a_all), torch.cat(r_all)
    res["grad_cos"] = float(torch.nn.functional.cosine_similarity(a_all, r_all, dim=0))
    res["grad_norm_ratio"] = float(a_all.norm() / r_all.norm())
    del refm

    # 5. PEFT adapter == the trainer's forward
    from micro_engram.train.lora import save_adapter

    adir = os.path.join(root, "adapter_t4")
    save_adapter(t4.lora, adir, t4.text_prefix, t4.cfg, rank)
    dist.barrier()
    with torch.no_grad():
        t4.ctx["ids"], t4.ctx["pos"] = None, None
        ids = mb["input_ids"].reshape(1, -1)
        emb = t4.vocab.embed(ids)
        h = t4.text(inputs_embeds=emb, position_ids=mb["position_ids"].reshape(1, -1), attention_mask=None,
                    use_cache=False).last_hidden_state
        tl, tc = t4.vocab.loss_sum(h.reshape(-1, h.shape[-1]), mb["labels"].reshape(-1))
    res["trainer_loss5"] = float(tl / mb["labels"].ne(-100).sum())
    if rank == 0:
        from peft import PeftModel

        pm = PeftModel.from_pretrained(Gemma4ForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16,
                                                                         attn_implementation="sdpa"), adir)
        with torch.no_grad():
            lg = pm(input_ids=ids, position_ids=mb["position_ids"].reshape(1, -1)).logits.float()
            pl = torch.nn.functional.cross_entropy(lg.reshape(-1, V), mb["labels"].reshape(-1), ignore_index=-100)
        res["peft_loss5"] = float(pl)
        res["peft_rslora"] = json.load(open(os.path.join(adir, "adapter_config.json")))["use_rslora"]
    del t4

    # 6. save -> resume == uninterrupted (save after step 2: the next step is the engram-only phase,
    # and the one after combined)
    cfg6 = {**cfg, "output_dir": os.path.join(root, "lora_r")}
    t6 = _trainer(cfg6)
    for k in range(2):
        t6.train_step(t6.plan.micro_batches(0, k, rank))
        t6.global_step += 1
        t6.step_in_epoch += 1
    t6.save_checkpoint()
    for k in (2, 3):
        t6.train_step(t6.plan.micro_batches(0, k, rank))
        t6.global_step += 1
        t6.step_in_epoch += 1
    a_l, a_e = lora_state(t6), _engram_state(t6)
    del t6
    t7 = _trainer({**cfg6, "resume_from_checkpoint": os.path.join(root, "lora_r", "checkpoint-2")})
    t7._maybe_resume()
    res["resume_step"] = t7.global_step
    res["resume_parts"] = dict(t7.part_start)
    for k in (2, 3):
        t7.train_step(t7.plan.micro_batches(0, k, rank))
        t7.global_step += 1
        t7.step_in_epoch += 1
    b_l, b_e = lora_state(t7), _engram_state(t7)
    res["resume_lora_same"] = all(torch.allclose(a_l[k], b_l[k], atol=1e-6) for k in a_l)
    res["resume_engram_same"] = all(torch.allclose(a_e[k], b_e[k], atol=1e-6) for k in a_e)
    res["ckpt_files"] = sorted(os.listdir(os.path.join(root, "lora_r", "checkpoint-2")))
    del t7

    # 7. LR per part
    t8 = _trainer(lora_cfg(root, model_dir, data, os.path.join(root, "lora_lr"), num_epochs=3, warmup_steps=2,
                           lr_scheduler="constant_with_warmup", micro_engram_lr_epoch_decay=0.5,
                           train_phases=[{"until_epoch": 1.0, "train": ["lora"]},
                                         {"until_epoch": 3.0, "train": ["lora", "engram"]}]))
    n = t8.plan.steps_per_epoch(0)
    t8.part_start = {"lora": 0, "engram": n}
    res["lr_lora"] = [t8._part_factor("lora", s) for s in range(3 * n)]
    res["lr_engram"] = [t8._part_factor("engram", s) for s in range(n, 3 * n)]
    res["lr_n"] = n
    del t8
    q.put((rank, res))
    dist.destroy_process_group()


def main():
    root = tempfile.mkdtemp(prefix="me_lora_")
    try:
        model_dir, data = make_assets(root)
        from micro_engram.train.config import load_config

        ok = load_config(lora_cfg(root, model_dir, data, "o", lora_target_linear=True, lora_dropout=0.0))
        check("config: adapter: lora with lora_r / lora_alpha / lora_lr / rsLoRA is accepted",
              ok.adapter == "lora" and ok.lora_r == 4 and ok.peft_use_rslora)
        bad = [({"lora_r": 1}, "rank 1 (placeholder)"), ({"lora_lr": None}, "no lora_lr"),
               ({"adapter": None}, "LoRA keys without adapter"), ({"lr_scheduler": "cosine"}, "cosine with an adapter"),
               ({"train_phases": [{"until_epoch": 1.0, "train": ["lora"]}, {"until_epoch": 0.5, "train": ["engram"]}]},
                "phases not increasing"), ({"unfrozen_parameters": ["x"]}, "unfrozen_parameters")]
        for over, why in bad:
            try:
                load_config(lora_cfg(root, model_dir, data, "o", **over))
                check(f"config: {why} is an error", False)
            except Exception:  # noqa: BLE001
                check(f"config: {why} is an error", True)
        try:
            load_config(base_cfg(root, model_dir, data, "o", train_phases=[{"until_epoch": 1.0, "train": ["lora"]}]))
            check("config: phases training lora without an adapter is an error", False)
        except Exception:  # noqa: BLE001
            check("config: phases training lora without an adapter is an error", True)

        world = 2
        q = mp.get_context("spawn").SimpleQueue()
        mp.spawn(worker, args=(world, 29660, root, model_dir, data, q), nprocs=world)
        res = dict(q.get() for _ in range(world))
        r0 = res[0]
        check("LoRA wraps the 7 projections of each of the 4 layers (the global layer has no v_proj? -> 27/28)",
              r0["n_wrapped"] in (27, 28), r0["n_wrapped"])
        check("step 1 (lora_B = 0, engram not trained yet) == plain HF loss",
              abs(r0["first_loss"] - r0["ref_loss"]) < 2e-2 * r0["ref_loss"], f"{r0['first_loss']} vs {r0['ref_loss']}")
        h = r0["hist"]
        phases = [x["phase"] for x in h]
        spe = r0["steps_per_epoch"]
        want = ["lora" if k / spe < 0.5 else "engram" if k / spe < 0.75 else "engram+lora" for k in range(spe)]
        check(f"phases follow train_phases ({spe} steps/epoch: {want})",
              phases == want and {"lora", "engram", "engram+lora"} <= set(want), phases)
        by = {p: [x for x in h if x["phase"] == p] for p in ("lora", "engram", "engram+lora")}
        check("LoRA-only steps: LoRA moves, the engram neither moves nor runs",
              all(x["lora_moved"] and not x["engram_moved"] and x["engram_calls"] == 0 for x in by["lora"]), by["lora"])
        check("engram-only steps: the engram moves and runs, LoRA stays (and still acts)",
              all(x["engram_moved"] and not x["lora_moved"] and x["engram_calls"] > 0 for x in by["engram"]), by["engram"])
        check("combined steps: both move", all(x["engram_moved"] and x["lora_moved"] for x in by["engram+lora"]),
              by["engram+lora"])
        check("LoRA gradients match a single-process bf16 reference (HF + the same adapter, both GPUs' batches): "
              "same direction (cosine) and size (no world-size scaling error)",
              r0["grad_cos"] > 0.97 and abs(r0["grad_norm_ratio"] - 1) < 0.05,
              f"cos {r0['grad_cos']:.4f}, norm ratio {r0['grad_norm_ratio']:.4f}")
        check("PEFT loads the adapter (rsLoRA) and gives the trainer's loss",
              r0.get("peft_rslora") is True and abs(r0["peft_loss5"] - r0["trainer_loss5"]) < 1e-2 * r0["peft_loss5"],
              f"peft {r0.get('peft_loss5')} vs trainer {r0['trainer_loss5']}")
        check("save -> resume across a phase boundary: LoRA, its optimizer, the engram, part starts identical",
              all(res[r]["resume_lora_same"] and res[r]["resume_engram_same"] for r in res)
              and r0["resume_step"] == 2 and r0["resume_parts"] == {"lora": 0},
              (r0["resume_step"], r0["resume_parts"], [(res[r]["resume_lora_same"], res[r]["resume_engram_same"]) for r in res]))
        check("checkpoint holds the PEFT adapter and the sharded LoRA state",
              {"adapter_config.json", "adapter_model.safetensors", "lora_dcp"} <= set(r0["ckpt_files"]), r0["ckpt_files"])
        n = r0["lr_n"]
        want_l = [min(1.0, s / 2) * 0.5 ** (s // n) for s in range(3 * n)]
        want_e = [min(1.0, k / 2) * 0.5 ** (k // n) for k in range(2 * n)]
        check("LR per part: LoRA warms up from step 0 and halves each epoch; the engram warms up from its own "
              "start (epoch 1) and halves from there",
              all(abs(a - b) < 1e-9 for a, b in zip(r0["lr_lora"], want_l))
              and all(abs(a - b) < 1e-9 for a, b in zip(r0["lr_engram"], want_e)),
              (r0["lr_lora"], r0["lr_engram"]))
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"\n{'ALL PASSED' if not FAIL else f'{len(FAIL)} FAILED: {FAIL}'}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
