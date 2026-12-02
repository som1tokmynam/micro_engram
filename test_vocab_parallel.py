"""CPU test for micro_engram.axolotl_port.vocab_parallel (embed_tokens / lm_head as FSDP units of
their own + vocab-parallel loss). Run: python test_vocab_parallel.py

3 processes (gloo, CPU, real FSDP2 fully_shard as Axolotl calls it: decoder layers, then root),
a tiny untied Llama with an uneven vocab split (V=101 -> 34/34/33 rows) and a different number of
tokens on each rank (the shorter ranks are padded to the same chunks). Embedding and head are
frozen, as under LoRA. Each rank checks:
  1. embed_tokens and lm_head became FSDP units of their own, the root holds neither
  2. the training forward never calls lm_head (it is never gathered)
  3. its loss == the full-logits loss of an unsharded copy on its tokens (sum / global count)
  4. every trainable gradient (gathered from the shards) == the reference's
  5. eval keeps the model's own forward (logits returned)
"""
import copy
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def build(V=101):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                      tie_word_embeddings=False, attn_implementation="sdpa")
    torch.manual_seed(0)
    m = LlamaForCausalLM(cfg).float()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.2) if p.dim() > 1 else p.copy_(1 + 0.1 * torch.randn_like(p))
    m.model.embed_tokens.weight.requires_grad_(False)
    m.lm_head.weight.requires_grad_(False)
    return m


def build_ricursive(cm, mm, V):
    cfg = cm.RicursiveConfig(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=5,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                             layer_types=["sliding_attention"] * 4 + ["full_attention"], sliding_window=4,
                             rope_theta=10000.0, rms_norm_eps=1e-6, use_gated_attention=True,
                             gate_full_precision=True, use_valres=True, ffn_clamp_threshold=20.0,
                             embed_scale=4.0, tie_word_embeddings=False, use_cache=False)
    torch.manual_seed(0)
    m = mm.RicursiveForCausalLM(cfg).float()
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.normal_(0, 0.2) if p.dim() > 1 else p.copy_(1 + 0.1 * torch.randn_like(p))
    m.model.embed_tokens.weight.requires_grad_(False)
    m.lm_head.weight.requires_grad_(False)
    return m


def batches(world, V):
    g = torch.Generator().manual_seed(1)
    out = []
    for r in range(world):
        S = 9 + 4 * r  # different token counts per rank
        ids = torch.randint(0, V, (2, S), generator=g)
        lab = ids.clone()
        lab[:, :3] = -100
        out.append((ids, lab))
    return out


def ref_loss_sum(model, ids, lab):
    logits = model(input_ids=ids).logits[:, :-1].float()
    t = lab[:, 1:]
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), t.reshape(-1),
                                             ignore_index=-100, reduction="sum")


def run(rank, world, port, q, kind, chunk):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    from torch.distributed.device_mesh import init_device_mesh

    from micro_engram.axolotl_port import vocab_parallel as VP

    VP.CHUNK_TOKENS = chunk
    if kind == "ricursive":
        os.environ["RIPPLE_MLP_CHUNK"] = "0"
        from test_ricursive_port import load_remote

        cm, mm = load_remote(os.environ["RICURSIVE_MODEL_DIR"])
        globals()["build"] = lambda V=101: build_ricursive(cm, mm, V)
    res = {}
    V = 101
    data = batches(world, V)
    total_items = sum(int((lab[:, 1:] != -100).sum()) for _, lab in data)

    # reference: unsharded copy, every rank's loss summed, so its gradient = sum over ranks
    ref = build(V).train()
    ref_total = sum(ref_loss_sum(ref, ids, lab) for ids, lab in data) / total_items
    ref_total.backward()
    ref_grads = {n: p.grad.clone() for n, p in ref.named_parameters() if p.grad is not None}
    with torch.no_grad():
        ids, lab = data[rank]
        ref_mine = float(ref_loss_sum(ref, ids, lab) / total_items)

    m = build(V).train()
    res["registered"] = VP.register_head_units(m)
    VP.install_fully_shard_hook()
    if kind == "ricursive":  # the plugin's order: Ricursive patches first, vocab-parallel on top
        from micro_engram.axolotl_port import ricursive as R

        R.patch_ricursive_varlen(m)
        R.patch_ricursive_chunked_loss(m, chunk=7)
    res["patched"] = VP.patch_causal_lm(m)
    from torch.distributed.fsdp import FSDPModule, fully_shard  # picks up the wrapper, as Axolotl does

    mesh = init_device_mesh("cpu", (world,))
    for layer in m.model.layers:
        fully_shard(layer, mesh=mesh, reshard_after_forward=True)
    fully_shard(m, mesh=mesh, reshard_after_forward=True)
    res["units"] = (isinstance(m.model.embed_tokens, FSDPModule), isinstance(m.lm_head, FSDPModule))
    calls = {"head": 0}
    m.lm_head.register_forward_pre_hook(lambda *a: calls.__setitem__("head", calls["head"] + 1))

    ids, lab = data[rank]
    out = m(input_ids=ids, labels=lab, num_items_in_batch=total_items)
    out.loss.backward()
    res["head_calls"] = calls["head"]
    res["loss"] = (float(out.loss.detach()), ref_mine)
    res["logits_none"] = out.logits is None
    worst = 0.0
    names = []
    for n, p in m.named_parameters():
        if p.grad is None:
            continue
        full = p.grad.full_tensor() * world  # FSDP averages over ranks; the reference sums them
        r = ref_grads[n]
        worst = max(worst, float((full - r).abs().max() / (r.abs().max() + 1e-12)))
        names.append(n)
    res["grad_worst"] = worst
    res["grad_names"] = (sorted(names) == sorted(ref_grads))
    m.eval()
    with torch.no_grad():
        ev = m(input_ids=ids)
    res["eval_logits"] = ev.logits is not None and ev.logits.shape[-1] == V
    q.put((rank, res))
    dist.destroy_process_group()


def spawn(world, port, kind, chunk):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=run, args=(r, world, port, q, kind, chunk)) for r in range(world)]
    for p in ps:
        p.start()
    results = dict(q.get(timeout=600) for _ in ps)
    for p in ps:
        p.join()
    return results


def main():
    world = 3
    fail = []
    cases = [("llama", 2048, 29641), ("llama", 5, 29651)]
    if os.environ.get("RICURSIVE_MODEL_DIR"):
        cases.append(("ricursive", 5, 29661))
    else:
        print("SKIP Ricursive case (set RICURSIVE_MODEL_DIR)")

    def check(name, ok, detail=""):
        print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
        if not ok:
            fail.append(name)

    for kind, chunk, port in cases:
      results = spawn(world, port, kind, chunk)
      cls = "LlamaForCausalLM" if kind == "llama" else "RicursiveForCausalLM"
      print(f"-- {kind}, {chunk}-token chunks")
      for r in range(world):
        x = results[r]
        check(f"{kind}/{chunk} rank {r}: embed_tokens + lm_head registered, CausalLM forward patched",
              x["registered"] == ["embed_tokens", "lm_head"] and x["patched"] == cls, x)
        check(f"{kind}/{chunk} rank {r}: embed_tokens and lm_head are FSDP units of their own", x["units"] == (True, True), x["units"])
        check(f"{kind}/{chunk} rank {r}: lm_head never called (never gathered) in the training step", x["head_calls"] == 0,
              x["head_calls"])
        lv, lr = x["loss"]
        check(f"{kind}/{chunk} rank {r}: loss == full-logits reference ({lv:.6f})", abs(lv - lr) < 1e-5, x["loss"])
        check(f"{kind}/{chunk} rank {r}: every trainable gradient == reference", x["grad_names"] and x["grad_worst"] < 1e-4,
              x["grad_worst"])
        check(f"{kind}/{chunk} rank {r}: training output has no logits; eval keeps the model's logits",
              x["logits_none"] and x["eval_logits"])
    print(f"\n{'ALL PASSED' if not fail else f'{len(fail)} FAILED: {fail}'}")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
