"""
NemoChonk phase 3 (training), CPU tests:  python test_nemochonk_train.py

3 processes (gloo), the tiny model of micro_engram/nemochonk/testing.py (every block type, MXFP4
experts, rows longer than the indexer's top-k):
  shard     the byte-sharded model (one block gathered at a time, recomputing backward, LoRA
            replicated) == the plain model: loss and every LoRA gradient, with and without
            prefetch, with LoRA dropout (the backward's recompute must draw the same masks)
  load      shards read from a saved checkpoint == shards cut from the module, byte for byte;
            each rank reads only the expert tensors it holds
  data      mistral-common tokenization (tekken.json next to the repo, if present): chat masks
            (assistant turns + </s>), completion chunks, prefix-stable per-message encoding
  gpu       (not in the default set; run `python test_nemochonk_train.py gpu` on one GPU): sharded ==
            plain model with fla, pinned-memory offload and NCCL, then a short training run
  train     the trainer end to end on the tiny checkpoint: loss goes down on a tiny dataset, a
            checkpoint resumes to the same state, the adapter saves and merges
"""
import copy
import json
import math
import os
import sys
import tempfile
import traceback

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from micro_engram.nemochonk.config import NemoChonkConfig  # noqa: E402
from micro_engram.nemochonk.lora import add_lora  # noqa: E402
from micro_engram.nemochonk.model import NemoChonk  # noqa: E402
from micro_engram.nemochonk.testing import init_random, max_rel, tiny_params  # noqa: E402

RESULTS = []
HERE = os.path.dirname(os.path.abspath(__file__))


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))


def tiny_model(seed=0, lora_dropout=0.0, experts=False):
    from micro_engram.nemochonk.lora import GROUPS
    cfg = NemoChonkConfig.from_params(tiny_params())
    torch.manual_seed(seed)
    m = init_random(NemoChonk(cfg), seed=seed)
    groups = GROUPS if experts else [g for g in GROUPS if g != "experts"]
    add_lora(m, groups, r=4, alpha=8, dropout=lora_dropout, expert_r=3, expert_alpha=6)
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():  # non-zero B: A gets gradients too
        for n, p in m.named_parameters():
            if n.endswith(("lora_B", "lora_B1", "lora_B2")):
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
            elif n.endswith(("lora_A1", "lora_A2")):
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)
    return m


def rank_batch(rank, T=40, V=512):
    """Two documents (lengths differ per rank), longer than the tiny top-k (8)."""
    g = torch.Generator().manual_seed(100 + rank)
    a = 17 + 3 * rank
    tokens = torch.randint(0, V, (T,), generator=g)
    pos = torch.cat([torch.arange(a), torch.arange(T - a)])
    labels = torch.full((T,), -100)
    labels[:-1] = tokens[1:]
    labels[:-1][pos[1:] == 0] = -100
    labels[:5] = -100  # some untrained tokens
    return tokens, pos, labels


def _init(rank, world, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.set_num_threads(1)


def _lora_grads(named):
    return {n: (p.grad.clone() if p.grad is not None else torch.zeros_like(p)) for n, p in named}


# --------------------------------------------------------------------------- shard
def worker_shard(rank, world, port, q):
    out = []
    try:
        _init(rank, world, port)
        from micro_engram.nemochonk.shard import ShardedNemoChonk, reference_loss_sum

        tokens, pos, labels = rank_batch(rank)
        count = torch.tensor(float((labels != -100).sum()))
        dist.all_reduce(count)
        for dropout in (0.0, 0.2):
            ref = tiny_model(lora_dropout=dropout)
            ref.train()
            # reference: every rank's batch through the plain model, gradients summed
            if dropout:
                torch.manual_seed(7 + rank)
            loss_ref = reference_loss_sum(ref, tokens, pos, labels)
            (loss_ref / count).backward()
            g_ref = _lora_grads((n, p) for n, p in ref.named_parameters() if p.requires_grad)
            for g in g_ref.values():
                dist.all_reduce(g)
            # bf16 noise floor: the same plain model, the loss scaled after the backward instead
            ref2 = tiny_model(lora_dropout=dropout)
            ref2.train()
            if dropout:
                torch.manual_seed(7 + rank)
            reference_loss_sum(ref2, tokens, pos, labels).backward()
            g_floor = _lora_grads((n, p) for n, p in ref2.named_parameters() if p.requires_grad)
            for g in g_floor.values():
                dist.all_reduce(g)
                g /= count
            floor = max(float((g_floor[k] - g_ref[k]).norm() / g_ref[k].norm().clamp_min(1e-12)) for k in g_ref)
            if not dropout:  # expert_combine: bf16 (half the bytes): runs, stays close (not exact)
                mod = tiny_model()
                mod.train()
                sm = ShardedNemoChonk.from_module(mod, rank, world, torch.device("cpu"), chunk_tokens=16,
                                                  expert_combine="bf16", expert_chunk=3)
                total, _ = sm.loss_sum(tokens, pos, labels)
                (total / count).backward()
                sm.end_step()
                out.append(("shard: expert_combine bf16 loss close to the plain model (one extra bf16 rounding)",
                            float(total), float(loss_ref.detach())))
            if not dropout:
                for mode in ("pairwise", "nccl"):  # (allgather: the default, run below)
                    mod = tiny_model()
                    mod.train()
                    sm = ShardedNemoChonk.from_module(mod, rank, world, torch.device("cpu"), chunk_tokens=16,
                                                      expert_chunk=3, expert_exchange=mode)
                    total, _ = sm.loss_sum(tokens, pos, labels)
                    (total / count).backward()
                    sm.end_step()
                    out.append((f"shard: loss == plain model (expert_exchange {mode})", float(total),
                                float(loss_ref.detach())))
            for prefetch, ep in ((True, True), (False, True), (True, False)):
                mod = tiny_model(lora_dropout=dropout)
                mod.train()
                sm = ShardedNemoChonk.from_module(mod, rank, world, torch.device("cpu"), chunk_tokens=16,
                                                  prefetch=prefetch, expert_parallel=ep, expert_chunk=3)
                if dropout:
                    torch.manual_seed(7 + rank)
                total, n = sm.loss_sum(tokens, pos, labels)
                (total / count).backward()
                sm.end_step()
                tag = f"dropout {dropout}, prefetch {prefetch}, expert parallel {ep}"
                out.append((f"shard: loss == plain model ({tag})", float(total), float(loss_ref.detach())))
                g = _lora_grads(sm.lora_named_parameters())
                for t in g.values():
                    dist.all_reduce(t)
                worst = max(max_rel(g[k], g_ref[k]) for k in g_ref)
                norm = max(float((g[k] - g_ref[k]).norm() / g_ref[k].norm().clamp_min(1e-12)) for k in g_ref)
                out.append((f"shard: LoRA grads, error / norm per tensor <= the plain model's own bf16 noise ({tag})",
                            norm, floor))
                zero = sum(1 for k in g_ref if g_ref[k].abs().max() == 0)
                out.append((f"shard: LoRA grads == plain model ({tag}; {len(g)} tensors, {zero} zero)",
                            worst, set(g) == set(g_ref)))
                frozen_left = [k for k, p in mod.layers.named_parameters()
                               if not p.requires_grad and not p.is_meta and ".experts." not in k]
                if ep:  # this rank's experts only, the others never on this rank
                    held = {mod.layers[b].experts.w1_packed.shape[0] for b in sm.ep}
                    out.append((f"shard: each rank holds only its own experts ({tag})",
                                0 if held == {sm.ep[next(iter(sm.ep))].n_local} else 1, None))
                out.append((f"shard: no frozen block tensor left outside the shards ({tag})", len(frozen_left), None))
        q.put((rank, out, None))
    except Exception:
        q.put((rank, out, traceback.format_exc()))


def test_shard():
    world = 3
    q = mp.get_context("spawn").SimpleQueue()
    mp.spawn(worker_shard, args=(world, 29710, q), nprocs=world)
    res = [q.get() for _ in range(world)]
    for rank, out, err in sorted(res, key=lambda r: r[0]):
        if err:
            check(f"shard: rank {rank} ran", False, err)
            continue
        for name, a, b in out:
            if rank:
                continue
            if name.startswith("shard: expert_combine bf16"):
                rel = abs(a - b) / max(abs(b), 1e-9)
                check(name, rel < 5e-3, f"{a:.6f} vs {b:.6f} (rel {rel:.1e})")
            elif name.startswith("shard: loss"):
                rel = abs(a - b) / max(abs(b), 1e-9)
                check(name, rel < 1e-4, f"{a:.6f} vs {b:.6f} (rel {rel:.1e})")
            elif "error / norm" in name:
                check(name, a <= max(1.5 * b, 1e-3), f"worst tensor {a:.2e}; plain model, loss scaled "
                                                       f"before vs after the backward: {b:.2e}")
            elif "grads" in name:
                check(name, a < 5e-2 and b, f"max rel err {a:.2e}")
            else:
                check(name, a == 0, f"{a} left")


def _bf16_ulps(a, b):
    """(elements that differ, max distance in bf16 steps) between two bf16 tensors."""
    ia = a.contiguous().view(torch.int16).int()
    ib = b.contiguous().view(torch.int16).int()
    ia = torch.where(ia < 0, -32768 - ia, ia)  # sign-magnitude -> ordered integers
    ib = torch.where(ib < 0, -32768 - ib, ib)
    d = (ia - ib).abs()
    return int((d > 0).sum()), int(d.max()) if d.numel() else 0


# --------------------------------------------------------------------------- experts (grouped compute, one process)
def test_experts():
    from micro_engram.nemochonk.experts import dequant_mxfp4_fast, expert_mlp
    from micro_engram.nemochonk.model import RoutedExperts, clamped_relu2
    from micro_engram.nemochonk.quant import dequant_mxfp4, mxfp4_linear, quant_mxfp4

    g = torch.Generator().manual_seed(4)
    w = torch.randn(6, 96, 64, generator=g) * 0.3
    w[0, 0, :32] = 0  # an all-zero block
    packed, scale = quant_mxfp4(w)
    check("experts: fast dequant == dequant_mxfp4, bit for bit (bf16)",
          torch.equal(dequant_mxfp4_fast(packed, scale), dequant_mxfp4(packed, scale)))
    E, L, H = 7, 64, 96
    w1p, w1s = quant_mxfp4(torch.randn(E, H, L, generator=g) * L ** -0.5)
    w2p, w2s = quant_mxfp4(torch.randn(E, L, H, generator=g) * H ** -0.5)
    x = torch.randn(50, L, generator=g).bfloat16()
    eid = torch.randint(0, E - 1, (50,), generator=g)  # expert E-1 gets no rows
    ref = torch.stack([mxfp4_linear(clamped_relu2(mxfp4_linear(x[i:i + 1], w1p[e], w1s[e]), 16.0), w2p[e], w2s[e])[0]
                       for i, e in enumerate(eid.tolist())])
    for chunk in (1, 3, 8):
        y = expert_mlp(x, eid, (w1p, w1s, w2p, w2s), 16.0, chunk)
        check(f"experts: grouped forward == per-row reference (chunk {chunk})", max_rel(y, ref) < 1e-2,
              f"max rel {max_rel(y, ref):.1e}")
    xr = x.clone().requires_grad_(True)
    gy = torch.randn(50, L, generator=g).bfloat16()
    yr = torch.stack([mxfp4_linear(clamped_relu2(mxfp4_linear(xr[i:i + 1], w1p[e], w1s[e]), 16.0), w2p[e], w2s[e])[0]
                      for i, e in enumerate(eid.tolist())])
    (gref,) = torch.autograd.grad(yr, xr, gy)
    gx, _ = expert_mlp(x, eid, (w1p, w1s, w2p, w2s), 16.0, 3, grad_y=gy)
    check("experts: grouped backward (recomputed per chunk) == autograd of the reference", max_rel(gx, gref) < 2e-2,
          f"max rel {max_rel(gx, gref):.1e}")
    # a hot expert (most rows on one expert) split into tiles of 4 rows: same result, bounded memory
    hot = torch.where(torch.rand(50, generator=g) < 0.7, torch.zeros(50, dtype=torch.long), eid)
    ref_h = torch.stack([mxfp4_linear(clamped_relu2(mxfp4_linear(x[i:i + 1], w1p[e], w1s[e]), 16.0), w2p[e], w2s[e])[0]
                         for i, e in enumerate(hot.tolist())])
    y_h = expert_mlp(x, hot, (w1p, w1s, w2p, w2s), 16.0, 3, tile_rows=4)
    check(f"experts: hot expert ({int((hot == 0).sum())} of 50 rows) split into 4-row tiles == reference",
          max_rel(y_h, ref_h) < 1e-2, f"max rel {max_rel(y_h, ref_h):.1e}")
    xh = x.clone().requires_grad_(True)
    yh = torch.stack([mxfp4_linear(clamped_relu2(mxfp4_linear(xh[i:i + 1], w1p[e], w1s[e]), 16.0), w2p[e], w2s[e])[0]
                      for i, e in enumerate(hot.tolist())])
    (gref_h,) = torch.autograd.grad(yh, xh, gy)
    g_h, _ = expert_mlp(x, hot, (w1p, w1s, w2p, w2s), 16.0, 3, grad_y=gy, tile_rows=4)
    check("experts: hot expert backward in 4-row tiles == reference", max_rel(g_h, gref_h) < 2e-2,
          f"max rel {max_rel(g_h, gref_h):.1e}")
    from micro_engram.nemochonk.experts import _tile_groups
    caps = [cap for _, cap, *_ in _tile_groups(torch.bincount(hot, minlength=E).tolist(), 3, 4, "cpu")]
    check("experts: no group pads beyond tile_rows", max(caps) <= 4, f"caps {caps}")
    # the fused kernel's backward formula (kernels.reference_backward) == autograd of the eager function
    from micro_engram.nemochonk.kernels import reference_backward
    xc = (torch.randn(4000, generator=g) * 30).bfloat16()   # well past the clamp both ways
    xc[:5] = torch.tensor([0.0, -0.0, 1e-30, -1e-30, 16.0])
    gc = torch.randn(4000, generator=g).bfloat16()
    xa = xc.clone().requires_grad_(True)
    (ga,) = torch.autograd.grad(clamped_relu2(xa, 16.0), xa, gc)
    gk = reference_backward(xc, gc, 16.0)
    diff, ulp = _bf16_ulps(ga, gk)
    # 1 - tanh^2 cancels where tanh saturates (|x| >> clamp): fused multiply-add or not moves the last bit
    check("kernels: the fused backward's formula == autograd of eager clamped_relu2 (bf16, CPU; <= 1 ulp, rare)",
          ulp <= 1 and diff <= 4, f"{diff} of 4000 differ, max {ulp} bf16 ulp")
    _ = RoutedExperts



# --------------------------------------------------------------------------- expert LoRA (3 ranks, expert parallel)
def worker_expert_lora(rank, world, port, q):
    out = []
    try:
        _init(rank, world, port)
        from micro_engram.nemochonk.shard import ShardedNemoChonk, reference_loss_sum

        tokens, pos, labels = rank_batch(rank)
        count = torch.tensor(float((labels != -100).sum()))
        dist.all_reduce(count)
        ref = tiny_model(experts=True)
        ref.train()
        loss_ref = reference_loss_sum(ref, tokens, pos, labels)
        (loss_ref / count).backward()
        g_ref = _lora_grads((n, p) for n, p in ref.named_parameters() if p.requires_grad)
        for t in g_ref.values():
            dist.all_reduce(t)
        sm = ShardedNemoChonk.from_module(tiny_model(experts=True), rank, world, torch.device("cpu"),
                                          chunk_tokens=16, expert_chunk=3)
        sm.module.train()
        total, _ = sm.loss_sum(tokens, pos, labels)
        (total / count).backward()
        sm.end_step()
        out.append(("expert LoRA: sharded loss == plain model", abs(float(total) - float(loss_ref)) / float(loss_ref), 1e-4))
        rep = _lora_grads(sm.lora_named_parameters())
        for t in rep.values():
            dist.all_reduce(t)
        worst = max(float((rep[k] - g_ref[k]).norm() / g_ref[k].norm().clamp_min(1e-12)) for k in rep)
        out.append(("expert LoRA: trunk adapters' grads == plain model (error / norm)", worst, 5e-2))
        loc = _lora_grads(sm.local_lora_named_parameters())
        worst_e, nz = 0.0, 0
        for k, gl in loc.items():
            ctx = sm.ep[int(k.split(".")[1])]
            want = g_ref[k][ctx.lo:ctx.lo + ctx.n_local]
            nz += int(want.abs().sum() > 0)
            worst_e = max(worst_e, float((gl - want).norm() / want.norm().clamp_min(1e-12)) if want.abs().sum() > 0
                          else float(gl.abs().max()))
        out.append(("expert LoRA: each GPU's experts' grads == the plain model's rows (error / norm)", worst_e, 5e-2))
        out.append(("expert LoRA: expert adapters get gradients", 0.0 if nz == len(loc) else 1.0, 0.5))
        full = sm.full_expert_lora()
        same = all(torch.equal(full[k], dict(ref.named_parameters())[k].detach()) for k in full)
        out.append(("expert LoRA: gathered expert adapters == the model's", 0.0 if same else 1.0, 0.5))
        q.put((rank, out, None))
    except Exception:
        q.put((rank, out, traceback.format_exc()))


def test_expert_lora():
    res = _spawn(worker_expert_lora, 3, 29780)
    for rank, out, err in res:
        if err:
            check(f"expert LoRA: rank {rank} ran", False, err)
            continue
        if rank:
            continue
        for name, v, tol in out:
            check(name, v <= tol, f"{v:.2e} (tol {tol:.0e})")



# --------------------------------------------------------------------------- merge-aware experts
def _dense_ste_forward(ex, x, ids, weights):
    """The definition, brute force: W = W0 + s B A dense in fp32, y = x MXFP4(W)^T, the rounding's gradient = 1."""
    from micro_engram.nemochonk.model import clamped_relu2
    from micro_engram.nemochonk.quant import dequant_mxfp4, requant_mxfp4

    def weight(packed, scale, A, B):
        W = dequant_mxfp4(packed, scale, torch.float32) + (B @ A) * ex.lora_scale
        q = dequant_mxfp4(requant_mxfp4(W.detach(), scale), scale, torch.float32)
        return (W + (q - W).detach()).to(x.dtype)

    out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32)
    for e in ids.unique().tolist():
        tok, j = (ids == e).nonzero(as_tuple=True)
        h = clamped_relu2(x[tok] @ weight(ex.w1_packed[e], ex.w1_scale[e], ex.lora_A1[e], ex.lora_B1[e]).t(), ex.clamp)
        y = h @ weight(ex.w2_packed[e], ex.w2_scale[e], ex.lora_A2[e], ex.lora_B2[e]).t()
        out = out.index_add(0, tok, y.float() * weights[tok, j][:, None])
    return out.to(x.dtype)


def worker_merge_aware(rank, world, port, q):
    out = []
    try:
        _init(rank, world, port)
        from micro_engram.nemochonk.model import RoutedExperts
        from micro_engram.nemochonk.quant import requant_mxfp4
        from micro_engram.nemochonk.shard import ShardedNemoChonk, reference_loss_sum

        tokens, pos, labels = rank_batch(rank)
        count = torch.tensor(float((labels != -100).sum()))
        dist.all_reduce(count)
        ref = tiny_model(experts=True)
        ref.train()
        plain = RoutedExperts.forward
        RoutedExperts.forward = _dense_ste_forward
        loss_ref = reference_loss_sum(ref, tokens, pos, labels)
        (loss_ref / count).backward()
        RoutedExperts.forward = plain
        g_ref = _lora_grads((n, p) for n, p in ref.named_parameters() if p.requires_grad)
        for t in g_ref.values():
            dist.all_reduce(t)
        sm = ShardedNemoChonk.from_module(tiny_model(experts=True), rank, world, torch.device("cpu"),
                                          chunk_tokens=16, expert_chunk=3)
        sm.module.train()
        frac = float(sm.enable_merge_aware())
        out.append(("merge-aware: the LoRA moves part of the expert values", 0.0 if 0.02 < frac < 0.98 else 1.0, 0.5))
        bad = 0
        for b, ctx in sm.ep.items():
            ex, r = sm.module.layers[b].experts, ref.layers[b].experts
            for w, A, B in (("w1", r.lora_A1, r.lora_B1), ("w2", r.lora_A2, r.lora_B2)):
                sc = getattr(r, w + "_scale")
                from micro_engram.nemochonk.quant import dequant_mxfp4
                want = requant_mxfp4(dequant_mxfp4(getattr(r, w + "_packed"), sc, torch.float32)
                                     + torch.bmm(B.detach(), A.detach()) * r.lora_scale, sc)
                bad += int((want[ctx.lo:ctx.lo + ctx.n_local] != getattr(ex, w + "_packed")).sum())
        out.append(("merge-aware: packed experts == MXFP4(W + s B A), byte for byte", float(bad), 0.5))
        total, _ = sm.loss_sum(tokens, pos, labels)
        (total / count).backward()
        sm.end_step()
        out.append(("merge-aware: loss == brute-force fake quantization", abs(float(total) - float(loss_ref)) / float(loss_ref), 1e-4))
        rep = _lora_grads(sm.lora_named_parameters())
        for t in rep.values():
            dist.all_reduce(t)
        worst = max(float((rep[k] - g_ref[k]).norm() / g_ref[k].norm().clamp_min(1e-12)) for k in rep)
        out.append(("merge-aware: trunk grads == brute force (error / norm)", worst, 5e-2))
        worst_e = 0.0
        for k, gl in _lora_grads(sm.local_lora_named_parameters()).items():
            ctx = sm.ep[int(k.split(".")[1])]
            want = g_ref[k][ctx.lo:ctx.lo + ctx.n_local]
            worst_e = max(worst_e, float((gl - want).norm() / want.norm().clamp_min(1e-12)))
        out.append(("merge-aware: expert grads == brute-force straight-through (error / norm)", worst_e, 5e-2))
        with torch.no_grad():  # LoRA back to zero: the released experts come back (from the CPU copy)
            for n, p in sm.local_lora_named_parameters():
                if "lora_B" in n:
                    p.zero_()
        out.append(("merge-aware: LoRA at zero -> the released values", float(sm.requant_experts()), 1e-12))
        q.put((rank, out, None))
    except Exception:
        q.put((rank, out, traceback.format_exc()))


def test_merge_aware():
    from micro_engram.nemochonk.quant import add_and_requant_mxfp4, dequant_mxfp4, quant_mxfp4, requant_mxfp4

    g = torch.Generator().manual_seed(0)
    packed, scale = quant_mxfp4(torch.randn(6, 64, 96, generator=g))
    old = dequant_mxfp4(packed, scale, torch.float32)
    bad = n_bad = 0
    for k, d in enumerate((torch.randn(old.shape, generator=g) * 0.02, torch.randn(old.shape, generator=g),
                           torch.randint(-24, 25, old.shape, generator=g) / 32, torch.zeros(old.shape))):  # / 32: many exact ties
        want = requant_mxfp4(old + d, scale)
        got, n = add_and_requant_mxfp4(packed, scale, d)
        bad += int((dequant_mxfp4(got, scale, torch.float32) != dequant_mxfp4(want, scale, torch.float32)).sum())
        n_bad += int(n) != int((dequant_mxfp4(want, scale, torch.float32) != old).sum())
    check("merge-aware: fast rounding == requant_mxfp4 (small, large, tied, zero updates)", bad == 0 and n_bad == 0,
          f"{bad} values, {n_bad} counts differ")
    for rank, out, err in _spawn(worker_merge_aware, 3, 29790):
        if err:
            check(f"merge-aware: rank {rank} ran", False, err)
            continue
        for name, v, tol in out if rank == 0 else []:
            check(name, v <= tol, f"{v:.2e} (tol {tol:.0e})")


def worker_merge_aware_train(rank, world, port, root, release, q):
    try:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world),
                          LOCAL_RANK=str(rank), MICRO_ENGRAM_CPU="1")
        torch.set_num_threads(1)
        from micro_engram.nemochonk.train import Trainer, load_config

        res = {}
        for name, runs in (("plain", [dict(max_steps=3), dict(max_steps=5, expert_merge_aware=True)]),
                           ("cut", [dict(max_steps=4, expert_merge_aware=True), dict(expert_merge_aware=True)]),
                           ("one", [dict(expert_merge_aware=True)])):
            for over in runs:
                t = Trainer(load_config(train_cfg(root, release, os.path.join(root, name), **over)))
                t.build()
                t.train()
            res[name] = {n: p.detach().numpy().copy() for n, p in t.model.lora_named_parameters()}
            res[name].update({n: v.numpy().copy() for n, v in t.model.full_expert_lora().items()})
        res["experts"] = {(b, ctx.lo, w): getattr(t.model.module.layers[b].experts, w + "_packed").numpy().copy()
                          for b, ctx in t.model.ep.items() for w in ("w1", "w2")}
        q.put((rank, res, None))
    except Exception:
        q.put((rank, None, traceback.format_exc()))


def worker_lr_resume(rank, world, port, root, release, q):
    try:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world),
                          LOCAL_RANK=str(rank), MICRO_ENGRAM_CPU="1")
        torch.set_num_threads(1)
        from micro_engram.nemochonk.train import Trainer, load_config

        out = os.path.join(root, "lr")
        # epoch 1 on 24 chats (3 steps), one step into epoch 2, then a dataset of 16 chats (2 steps per epoch)
        for over in (dict(max_steps=4), dict(max_steps=8, datasets=[{"path": os.path.join(root, "short.jsonl"),
                                                                     "type": "chat_template"}])):
            c = train_cfg(root, release, out, qlora_port_lr_epoch_decay=0.5, **over)
            if rank == 0 and "datasets" in over:
                with open(os.path.join(root, "chats.jsonl")) as f, open(os.path.join(root, "short.jsonl"), "w") as g:
                    g.writelines(f.readlines()[:16])
            dist.barrier() if dist.is_initialized() else None
            t = Trainer(load_config(c))
            t.build()
            t.train()
        n = [t.plan.steps_per_epoch(e) for e in range(4)]
        q.put((rank, (n, [json.loads(x) for x in open(os.path.join(out, "train_log.jsonl"))] if rank == 0 else None), None))
    except Exception:
        q.put((rank, None, traceback.format_exc()))


def test_lr_resume():
    with tempfile.TemporaryDirectory() as root:
        release = os.path.join(root, "release")
        make_tiny_release(release)
        q = mp.get_context("spawn").SimpleQueue()
        ctx = mp.spawn(worker_lr_resume, args=(2, 29797, root, release, q), nprocs=2, join=False)
        res = sorted([q.get() for _ in range(2)], key=lambda r: r[0])
        ctx.join()
        for rank, _, err in res:
            if err:
                check(f"lr resume: rank {rank} ran", False, err)
                return
        n, logs = res[0][1]
        # epoch (0-based) of the step just done, from the loop's own count
        want = [3e-3 * 0.5 ** (math.ceil(x["epoch"] - 1e-3) - 1) for x in logs]
        got = [x["learning_rate"] for x in logs]
        check("lr resume: trainer on a dataset that got shorter: the LR drops exactly when the epoch changes",
              n[0] == 2 and len(logs) == 8 and all(abs(a - b) < 1e-9 for a, b in zip(got, want)),
              f"{n} steps/epoch; epochs {[x['epoch'] for x in logs]}, LR {got}")


def test_merge_aware_train():
    import subprocess

    from micro_engram.nemochonk.checkpoint import load_checkpoint
    from test_merge_lora import STUB

    with tempfile.TemporaryDirectory() as root:
        release = os.path.join(root, "release")
        make_tiny_release(release)
        q = mp.get_context("spawn").SimpleQueue()
        ctx = mp.spawn(worker_merge_aware_train, args=(2, 29795, root, release, q), nprocs=2, join=False)
        res = sorted([q.get() for _ in range(2)], key=lambda r: r[0])
        ctx.join()
        for rank, _, err in res:
            if err:
                check(f"merge-aware train: rank {rank} ran", False, err)
        if any(err for _, _, err in res):
            return
        r0 = res[0][1]
        check("merge-aware train: stop at 4 + resume == 8 steps in one go",
              all((r0["cut"][k] == r0["one"][k]).all() for k in r0["one"]))
        logs = [json.loads(x) for x in open(os.path.join(root, "one", "train_log.jsonl"))]
        check("merge-aware train: loss goes down; updates below the grid step add up until values move",
              logs[-1]["loss"] < logs[0]["loss"] - 1.0 and logs[0]["expert_changed_pct"] == 0 < logs[-1]["expert_changed_pct"],
              f"loss {logs[0]['loss']:.3f} -> {logs[-1]['loss']:.3f}; changed {[x['expert_changed_pct'] for x in logs]} %")
        logs = [json.loads(x) for x in open(os.path.join(root, "plain", "train_log.jsonl"))]
        check("merge-aware train: can be switched on when resuming an ordinary run",
              [("expert_changed_pct" in x) for x in logs] == [False] * 3 + [True] * 2)
        stub = os.path.join(root, "stub")
        os.makedirs(stub)
        for f, s in (("logbar.py", STUB), ("peft.py", ""), ("huggingface_hub.py", "def snapshot_download(**k): raise RuntimeError\n")):
            open(os.path.join(stub, f), "w").write(s)
        env = dict(os.environ, PYTHONPATH=stub + os.pathsep + os.environ.get("PYTHONPATH", ""))

        def merge(*opts):
            return subprocess.run([sys.executable, os.path.join(HERE, "merge_lora.py"), release, os.path.join(root, "one"),
                                   os.path.join(root, "merged"), *opts], env=env, capture_output=True, text=True, timeout=600)

        r = merge("--expert-rounding", "none")
        check("merge-aware: merge_lora.py refuses --expert-rounding none", r.returncode != 0 and "expert_merge_aware" in r.stdout + r.stderr)
        r = merge()
        if r.returncode:
            check("merge-aware: merge_lora.py ran", False, (r.stdout + r.stderr)[-800:])
            return
        m = NemoChonk(NemoChonkConfig.from_dir(os.path.join(root, "merged")))
        load_checkpoint(m, os.path.join(root, "merged"))
        diff = total = 0
        for _, r, _ in res:
            for (b, lo, w), v in r["experts"].items():
                v = torch.from_numpy(v)
                diff += int((getattr(m.layers[b].experts, w + "_packed")[lo:lo + v.shape[0]] != v).sum())
                total += v.numel()
        check("merge-aware: merge_lora.py's experts == the experts in the trainer's memory, byte for byte", diff == 0,
              f"{diff} of {total} bytes differ")


# --------------------------------------------------------------------------- load
def worker_load(rank, world, port, path, q):
    try:
        _init(rank, world, port)
        from micro_engram.nemochonk import checkpoint as C
        from micro_engram.nemochonk.shard import ShardedNemoChonk, materialize_lora

        dev = torch.device("cpu")
        cut = ShardedNemoChonk.from_module(tiny_model(), rank, world, dev)
        cfg = NemoChonkConfig.from_dir(path)
        with torch.device("meta"):
            meta = NemoChonk(cfg)
            add_lora(meta, r=4, alpha=8)
        materialize_lora(meta, seed=0)
        reads = []
        orig = C.iter_checkpoint

        def counting(*a, **k):
            for name, pname, slot, load in orig(*a, **k):
                def wrapped(load=load, name=name):
                    reads.append(name)
                    return load()
                yield name, pname, slot, wrapped

        import micro_engram.nemochonk.shard as S
        S.iter_checkpoint = counting
        loaded = ShardedNemoChonk.from_checkpoint(meta, path, rank, world, dev)
        S.iter_checkpoint = orig
        same = all(torch.equal(a.local, b.local) for a, b in zip(cut.shards, loaded.shards))
        vocab = torch.equal(cut.embed.weight, loaded.embed.weight) and torch.equal(cut.head.weight, loaded.head.weight)
        small = torch.equal(cut.module.norm.weight, loaded.module.norm.weight)
        n_exp = sum(1 for r in reads if ".experts." in r)
        own = sum(sh.overlaps(name, e) for sh in loaded.shards for name, (_, shape, _) in sh.entries.items()
                  if name.startswith("experts.") for e in range(shape[0]))
        own += sum(ctx.n_local * 4 for ctx in loaded.ep.values())  # expert parallel: its experts x 4 tensors
        from micro_engram.nemochonk.shard import EXPERT_LEAVES
        same = same and all(torch.equal(getattr(cut.module.layers[b].experts, leaf),
                                        getattr(loaded.module.layers[b].experts, leaf))
                            for b in loaded.ep for leaf in EXPERT_LEAVES)
        q.put((rank, (same, vocab, small, n_exp, own), None))
    except Exception:
        q.put((rank, None, traceback.format_exc()))


def test_load():
    from micro_engram.nemochonk.checkpoint import save_checkpoint

    world = 3
    with tempfile.TemporaryDirectory() as d:
        m = tiny_model()
        for n, p in m.named_parameters():  # a checkpoint holds no LoRA
            if n.endswith("lora_B"):
                p.data.zero_()
        save_checkpoint(m, d, tiny_params())
        total_exp = sum(1 for n in json.load(open(os.path.join(d, "consolidated.safetensors.index.json")))["weight_map"]
                        if ".experts." in n)
        q = mp.get_context("spawn").SimpleQueue()
        mp.spawn(worker_load, args=(world, 29720, d, q), nprocs=world)
        res = sorted([q.get() for _ in range(world)], key=lambda r: r[0])
    reads = 0
    for rank, r, err in res:
        if err:
            check(f"load: rank {rank} ran", False, err)
            continue
        same, vocab, small, n_exp, own = r
        reads += n_exp
        check(f"load: rank {rank} shards + its experts from the checkpoint == cut from the module", same and vocab and small,
              f"blocks {same}, vocab {vocab}, norm {small}")
        check(f"load: rank {rank} reads only the expert tensors it holds", n_exp == own,
              f"{n_exp} read, {own} held")
    check("load: the ranks together read each expert tensor about once", reads <= total_exp + 4 * world,
          f"{reads} reads of {total_exp} tensors")


# --------------------------------------------------------------------------- data
TEKKEN = os.environ.get("NEMOCHONK_TEKKEN", os.path.join(os.path.dirname(HERE.split("/.claude/")[0] + "/"), "tekken.json"))
if not os.path.isfile(TEKKEN):
    TEKKEN = os.path.join(HERE, "tekken.json")

CHAT = [{"role": "system", "content": "You are Clay, a mudwing."},
        {"role": "assistant", "content": "Clay waves a big claw."},
        {"role": "user", "content": "Hello Clay!"},
        {"role": "assistant", "content": "Hi! Want some cows?"},
        {"role": "user", "content": "No thanks."}]


def test_data():
    from micro_engram.nemochonk.data import Tekken, tokenize_rows
    from micro_engram.train.config import DatasetConfig

    if not os.path.isfile(TEKKEN):
        check("data: tekken.json found (set NEMOCHONK_TEKKEN)", False, TEKKEN)
        return
    tok = Tekken(TEKKEN)
    out, stats = tokenize_rows(tok, [{"messages": CHAT}], DatasetConfig(path="-", type="chat_template"), 4096)
    ids, mask = out[0]
    trained = tok.raw.decode([int(i) for i, m in zip(ids, mask) if m], special_token_policy="keep")
    check("data: chat trains the assistant turns + </s> only (trailing user turn dropped)",
          trained == "Clay waves a big claw.</s>Hi! Want some cows?</s>", repr(trained))
    full = tok.raw.decode([int(i) for i in ids], special_token_policy="keep")
    check("data: chat starts with <s>, settings before the first user turn",
          full.startswith("<s>[SYSTEM_PROMPT]") and "[MODEL_SETTINGS]" in full and full.endswith("cows?</s>"), full)
    tok_low = Tekken(TEKKEN, reasoning_effort="low")
    ids_low, _ = tok_low.encode_messages(CHAT[:4])
    check("data: reasoning_effort goes into [MODEL_SETTINGS]",
          '"reasoning_effort": "low"' in tok_low.raw.decode(ids_low, special_token_policy="keep"))
    bad = [{"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                         {"role": "system", "content": "late system"}, {"role": "user", "content": "c"},
                         {"role": "assistant", "content": "d"}]}]
    out_b, st = tokenize_rows(tok, bad, DatasetConfig(path="-", type="chat_template"), 4096)
    check("data: a conversation mistral-common refuses is skipped and counted", not out_b and st["bad"] == 1, str(st))
    ds = DatasetConfig(path="-", type="chat_template")
    want = "[THINK]She is hungry.[/THINK]Cows!</s>"
    for label, reply in (("reasoning_content", {"content": "Cows!", "reasoning_content": "She is hungry."}),
                         ("reasoning", {"content": "Cows!", "reasoning": "She is hungry."}),
                         ("inline <think>", {"content": "<think>\nShe is hungry.\n</think>\n\nCows!"})):
        row = {"messages": [{"role": "user", "content": "Food?"}, {"role": "assistant", **reply}]}
        (ids_t, mask_t), = tokenize_rows(tok, [row], ds, 4096)[0]
        got = tok.raw.decode([int(i) for i, m in zip(ids_t, mask_t) if m], special_token_policy="keep")
        check(f"data: CoT from {label} -> trained [THINK]...[/THINK] + reply", got == want, repr(got))
    sg = {"conversations": [{"from": "human", "value": "Food?"},
                            {"from": "gpt", "value": "Cows!", "reasoning_content": "She is hungry."}]}
    (ids_s, mask_s), = tokenize_rows(tok, [sg], ds, 4096)[0]
    got = tok.raw.decode([int(i) for i, m in zip(ids_s, mask_s) if m], special_token_policy="keep")
    check("data: CoT kept in ShareGPT rows (from/value)", got == want, repr(got))
    text = "word " * 300
    out_c, _ = tokenize_rows(tok, [{"text": text}], DatasetConfig(path="-", type="completion"), 64)
    lens = [len(i) for i, _ in out_c]
    flat = [t for i, _ in out_c for t in i]
    check("data: completion = <s> text </s> in sequence_len chunks",
          flat[0] == tok.bos_id and flat[-1] == tok.eos_id and max(lens) == 64 and
          flat == tok.encode(text, bos=True, eos=True), f"chunks {lens}")


# --------------------------------------------------------------------------- train
def make_tiny_release(folder):
    """Tiny checkpoint with the real tekken vocabulary (262144 rows of dim 128)."""
    from micro_engram.nemochonk.checkpoint import save_checkpoint
    import shutil

    params = tiny_params(vocab_size=262144)
    m = init_random(NemoChonk(NemoChonkConfig.from_params(params)), seed=3)
    save_checkpoint(m, folder, params)
    shutil.copy(TEKKEN, os.path.join(folder, "tekken.json"))


def train_cfg(root, release, out, **over):
    data = os.path.join(root, "chats.jsonl")
    if not os.path.isfile(data):
        with open(data, "w") as f:
            for k in range(24):
                msgs = [{"role": "user", "content": f"Say the dragon rhyme number {k % 3}."},
                        {"role": "assistant", "content": "Mud and sky and sea and sand, night and rain and ice, one land."}]
                f.write(json.dumps({"messages": msgs}) + "\n")
    cfg = dict(base_model=release, datasets=[{"path": data, "type": "chat_template"}], sequence_len=96,
               output_dir=out, micro_batch_size=1, gradient_accumulation_steps=2, max_steps=8,
               learning_rate=3e-3, lr_scheduler="constant", lora_r=4, lora_alpha=8, loss_chunk_tokens=64,
               logging_steps=1, seed=5, dataset_prepared_path=os.path.join(root, "prep"))
    cfg.update(over)
    return cfg


def worker_train(rank, world, port, root, release, q):
    import faulthandler
    import signal
    faulthandler.register(signal.SIGUSR1, all_threads=False)
    try:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world),
                          LOCAL_RANK=str(rank), MICRO_ENGRAM_CPU="1")
        torch.set_num_threads(1)
        import logging
        logging.basicConfig(level=logging.ERROR)
        from micro_engram.nemochonk.train import Trainer, load_config

        res = {}
        # a: 8 steps in one go (checkpoint at 4)
        t = Trainer(load_config(train_cfg(root, release, os.path.join(root, "a"), save_steps=4, profile_step=2,
                                          ddp_timeout=600, save_total_limit=1, keep_every_epochs=1.0)))
        t.build()
        t.train()
        res["a_log"] = [json.loads(x)["loss"] for x in open(os.path.join(root, "a", "train_log.jsonl"))] if rank == 0 else None
        res["a"] = {n: p.detach().numpy().copy() for n, p in t.model.lora_named_parameters()}
        res["a"].update({n: v.numpy().copy() for n, v in t.model.full_expert_lora().items()})  # collective
        # b: stop at 4, then a new trainer resumes to 8 (bf16 expert Adam state: its stochastic rounding
        # must replay exactly) -- compared with c: the same 8 steps in one go
        t = Trainer(load_config(train_cfg(root, release, os.path.join(root, "b"), max_steps=4, expert_adam_bf16=True)))
        t.build()
        t.train()
        t = Trainer(load_config(train_cfg(root, release, os.path.join(root, "b"), expert_adam_bf16=True)))
        t.build()
        t.train()
        res["b"] = {n: p.detach().numpy().copy() for n, p in t.model.lora_named_parameters()}
        res["b"].update({n: v.numpy().copy() for n, v in t.model.full_expert_lora().items()})  # collective
        t = Trainer(load_config(train_cfg(root, release, os.path.join(root, "c"), expert_adam_bf16=True)))
        t.build()
        t.train()
        res["c_log"] = [json.loads(x)["loss"] for x in open(os.path.join(root, "c", "train_log.jsonl"))] if rank == 0 else None
        res["c"] = {n: p.detach().numpy().copy() for n, p in t.model.lora_named_parameters()}
        res["c"].update({n: v.numpy().copy() for n, v in t.model.full_expert_lora().items()})
        q.put((rank, res, None))
    except Exception:
        q.put((rank, None, traceback.format_exc()))


def test_train():
    if not os.path.isfile(TEKKEN):
        check("train: tekken.json found (set NEMOCHONK_TEKKEN)", False, TEKKEN)
        return
    world = 2
    with tempfile.TemporaryDirectory() as root:
        release = os.path.join(root, "release")
        make_tiny_release(release)
        q = mp.get_context("spawn").SimpleQueue()
        ctx = mp.spawn(worker_train, args=(world, 29730, root, release, q), nprocs=world, join=False)
        res = sorted([q.get() for _ in range(world)], key=lambda r: r[0])  # read before join: big results fill the pipe
        ctx.join()
        for rank, r, err in res:
            if err:
                check(f"train: rank {rank} ran", False, err)
        if any(err for _, _, err in res):
            return
        r0, r1 = res[0][1], res[1][1]
        for r in (r0, r1):
            for k in ("a", "b", "c"):
                r[k] = {n: torch.from_numpy(v) for n, v in r[k].items()}
        log = r0["a_log"]
        check("train: loss goes down on a repeated chat (>= 2 nats in 8 steps)", log[-1] < log[0] - 2.0,
              " -> ".join(f"{x:.3f}" for x in log))
        same_ranks = all(torch.equal(r0["a"][k], r1["a"][k]) for k in r0["a"])
        check("train: LoRA identical on every rank after training", same_ranks)
        moved = sum(1 for k, v in r0["a"].items() if k.endswith(("lora_B", "lora_B1", "lora_B2")) and v.abs().max() > 0)
        n_b = sum(1 for k in r0["a"] if k.endswith(("lora_B", "lora_B1", "lora_B2")))
        check("train: every lora_B moved (trunk and experts)", moved == n_b and n_b > 56, f"{moved} of {n_b} moved")
        worst = max(max_rel(r0["b"][k], r0["c"][k]) for k in r0["c"])
        check("train: stop at step 4 + resume == 8 steps in one go (bf16 expert Adam, stochastic rounding)",
              worst == 0, f"max rel diff {worst:.1e}")
        la, lc = r0["a_log"], r0["c_log"]
        worst_l = max(abs(x - y) / x for x, y in zip(la, lc))
        check("train: bf16 expert Adam state: the same loss curve as fp32 (8 steps, within 1%)", worst_l < 0.01,
              f"worst step {worst_l:.2%}; fp32 {la[-1]:.4f} vs bf16 {lc[-1]:.4f} at step 8")
        last = json.loads(open(os.path.join(root, "a", "train_log.jsonl")).readlines()[-1])
        check("train: the log reports the expert load imbalance", "ep_rows_max_over_mean" in last,
              str(last.get("ep_rows_max_over_mean")))
        prof = sorted(os.listdir(os.path.join(root, "a", "profile")))
        check("train: profile_step writes rank 0's kernel table only (no multi-GB timeline by default)",
              prof == ["rank0_step2.txt"], str(prof))
        ckpts = sorted(os.listdir(os.path.join(root, "a")))
        check("train: save_total_limit 1 leaves the last checkpoint + the final adapter",
              [c for c in ckpts if c.startswith("checkpoint-")] == ["checkpoint-8"] and
              {"adapter_model.safetensors", "adapter_config.json"} <= set(ckpts), str(ckpts))
        from safetensors.torch import load_file as _lf
        kept_dir = os.path.join(root, "a", "kept")
        kept = sorted(os.listdir(kept_dir))
        files = [sorted(os.listdir(os.path.join(kept_dir, k))) for k in kept]
        final = _lf(os.path.join(root, "a", "adapter_model.safetensors"))
        k6 = _lf(os.path.join(kept_dir, kept[-1], "adapter_model.safetensors")) if kept else {}
        check("train: keep_every_epochs keeps adapter-only copies that outlive the rotation",
              kept == ["epoch-1.00-step-3", "epoch-2.00-step-6"] and
              all(f == ["adapter_config.json", "adapter_model.safetensors"] for f in files) and
              set(k6) == set(final) and any(not torch.equal(k6[n], final[n]) for n in final), f"{kept} {files}")
        from micro_engram.nemochonk.train import milestone
        for n_ep in (1475, 1650, 1647, 7):
            got = [(i, round(m, 6)) for i in range(1, 2 * n_ep + 1)
                   if (m := milestone(0.2, (i - 1) / n_ep, i / n_ep)) is not None]
            check(f"train: 20% marks over 2 epochs of {n_ep} steps", [m for _, m in got] ==
                  [round(0.2 * k, 6) for k in range(1, 11)] and got[4][0] == n_ep and got[9][0] == 2 * n_ep,
                  f"steps {[i for i, _ in got]}")

        # merge: the merged base == base + adapter
        from merge_nemochonk_lora import merge
        from micro_engram.nemochonk.checkpoint import load_checkpoint
        from micro_engram.nemochonk.train import load_adapter_into

        merged_dir = os.path.join(root, "merged")
        lora_model = merge(release, os.path.join(root, "a"), merged_dir)
        merged = NemoChonk(NemoChonkConfig.from_dir(merged_dir))
        load_checkpoint(merged, merged_dir)
        base = NemoChonk(NemoChonkConfig.from_dir(release))
        load_checkpoint(base, release)
        mods = dict(lora_model.named_modules())
        targets = {n for n, m in mods.items() if getattr(m, "lora_A", None) is not None}
        bad_t, bad_o, changed, exp_checked = [], [], 0, 0
        for n, p in merged.named_parameters():
            mod = n.rsplit(".", 1)[0]
            if mod in targets and n.endswith(".weight"):
                want = mods[mod].merged_weight()
                changed += not torch.equal(want, dict(base.named_parameters())[n])
                if not torch.equal(p, want):
                    bad_t.append(n)
            elif ".experts.w" in n and n.endswith("_packed") and lora_model.layers[int(n.split(".")[1])].experts.has_lora():
                from micro_engram.nemochonk.checkpoint import merged_experts
                ex = lora_model.layers[int(n.split(".")[1])].experts
                if not torch.equal(p, merged_experts(ex, n.rsplit(".", 1)[1].split("_")[0])):
                    bad_t.append(n)
                exp_checked += 1
            elif not torch.equal(p, dict(base.named_parameters())[n]):
                bad_o.append(n)
        check("merge: every adapted weight == bf16(W + scale * B @ A)", not bad_t and changed == len(targets),
              f"{len(targets)} targets, {changed} changed, wrong: {bad_t[:3]}")
        check("merge: every other tensor == the base's", not bad_o, f"differ: {bad_o[:3]}")
        check("merge: routed experts with LoRA == MXFP4(W + scale B A) on their block scales (nearest)",
              exp_checked > 0 and not [n for n in bad_t if ".experts." in n], f"{exp_checked} expert stacks checked")
        # the owner's usual command: merge_lora.py detects the NemoChonk adapter
        import subprocess

        from safetensors.torch import load_file
        from test_merge_lora import STUB

        stub = os.path.join(root, "stub")
        os.makedirs(stub)
        open(os.path.join(stub, "logbar.py"), "w").write(STUB)
        open(os.path.join(stub, "peft.py"), "w").write("")
        open(os.path.join(stub, "huggingface_hub.py"), "w").write("def snapshot_download(**k): raise RuntimeError\n")
        env = dict(os.environ, PYTHONPATH=stub + os.pathsep + os.environ.get("PYTHONPATH", ""))

        def tensors(folder):
            out = {}
            for f in sorted(os.listdir(folder)):
                if f.endswith(".safetensors"):
                    out.update(load_file(os.path.join(folder, f)))
            return out

        direct = tensors(merged_dir)
        for sc in ("1", "2"):
            out_dir = os.path.join(root, f"merge_lora_x{sc}")
            r = subprocess.run([sys.executable, os.path.join(HERE, "merge_lora.py"), release, os.path.join(root, "a"),
                                out_dir] + (["--scale", sc] if sc != "1" else []),
                               env=env, capture_output=True, text=True, timeout=600)
            if r.returncode:
                check(f"merge_lora.py x{sc} ran", False, (r.stdout + r.stderr)[-800:])
                continue
            got = tensors(out_dir)
            if sc == "1":
                same = set(got) == set(direct) and all(torch.equal(got[k], direct[k]) for k in direct)
                check("merge_lora.py: a NemoChonk adapter is detected and merged == merge_nemochonk_lora",
                      same, f"{len(got)} tensors")
            else:
                base_t = tensors(release)
                k = next(n for n in direct if n.endswith("attention.wq.weight") and not torch.equal(direct[n], base_t[n]))
                d1 = direct[k].float() - base_t[k].float()
                d2 = got[k].float() - base_t[k].float()
                ratio = float((d2 * d1).sum() / (d1 * d1).sum())
                check("merge_lora.py --scale 2 doubles the LoRA update", abs(ratio - 2) < 0.05, f"{ratio:.3f} ({k})")
        check("merge: tekken.json copied", os.path.isfile(os.path.join(merged_dir, "tekken.json")))
        _ = load_adapter_into


# --------------------------------------------------------------------------- gpu (one GPU, e.g. the 3060)
def worker_gpu(rank, world, port, root, release, q):
    out = []
    try:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK="0", WORLD_SIZE="1", LOCAL_RANK="0")
        os.environ.pop("MICRO_ENGRAM_CPU", None)
        import logging
        logging.basicConfig(level=logging.ERROR)
        import micro_engram.train.offload as O
        from micro_engram.nemochonk.gdp import _fla_chunk
        from micro_engram.nemochonk.shard import ShardedNemoChonk, reference_loss_sum
        from micro_engram.nemochonk.train import Trainer, load_config, setup_dist

        setup_dist()
        dev = torch.device("cuda", 0)
        out.append(("gpu: fla is installed (GDP chunked kernel)", bool(_fla_chunk()), ""))
        O.MIN_BYTES = 0  # the tiny rows are far below 1 MB: offload them anyway
        tokens, pos, labels = (t.to(dev) for t in rank_batch(0))
        ref = tiny_model().to(dev)
        ref.train()
        loss_ref = reference_loss_sum(ref, tokens, pos, labels)
        loss_ref.backward()
        g_ref = _lora_grads((n, p) for n, p in ref.named_parameters() if p.requires_grad)
        sm = ShardedNemoChonk.from_module(tiny_model(), 0, 1, dev, offload=O.ActivationOffload(dev))
        sm.module.train()
        total, _ = sm.loss_sum(tokens, pos, labels)
        total.backward()
        pinned = sm.offload.pinned_bytes()
        sm.end_step()
        g = _lora_grads(sm.lora_named_parameters())
        rel = abs(float(total) - float(loss_ref)) / float(loss_ref)
        out.append(("gpu: sharded loss == plain model", rel < 1e-3, f"rel {rel:.1e}"))
        worst = max(float((g[k] - g_ref[k]).norm() / g_ref[k].norm().clamp_min(1e-12)) for k in g_ref)
        out.append(("gpu: sharded LoRA grads == plain model (error / norm)", worst < 5e-2, f"worst {worst:.2e}"))
        out.append(("gpu: block inputs went through pinned CPU memory", pinned > 0, f"{pinned} bytes"))
        from micro_engram.nemochonk.kernels import fused_available
        from micro_engram.nemochonk.model import clamped_relu2, clamped_relu2_eager
        xg = (torch.randn(1 << 20, device=dev) * 30).bfloat16()
        gg = torch.randn(1 << 20, device=dev).bfloat16()
        out.append(("gpu: fused clamped ReLU^2 kernel available (Triton)", fused_available(xg), ""))
        yf, ye = clamped_relu2(xg, 16.0), clamped_relu2_eager(xg, 16.0)
        n, u = _bf16_ulps(yf, ye)
        out.append(("gpu: fused clamped ReLU^2 forward == eager, bit for bit", n == 0, f"{n} differ, max {u} ulp"))
        xa, xb = xg.clone().requires_grad_(True), xg.clone().requires_grad_(True)
        (da,) = torch.autograd.grad(clamped_relu2(xa, 16.0), xa, gg)
        (db,) = torch.autograd.grad(clamped_relu2_eager(xb, 16.0), xb, gg)
        n, u = _bf16_ulps(da, db)
        out.append(("gpu: fused clamped ReLU^2 backward == eager (<= 1 bf16 ulp, < 0.1% of elements)",
                    u <= 1 and n < (1 << 20) // 1000, f"{n} of {1 << 20} differ, max {u} ulp"))
        t = Trainer(load_config(train_cfg(root, release, os.path.join(root, "gpu"), gradient_accumulation_steps=1)))
        t.build()
        t.train()
        log = [json.loads(x) for x in open(os.path.join(root, "gpu", "train_log.jsonl"))]
        out.append(("gpu: training run, loss goes down", log[-1]["loss"] < log[0]["loss"] - 2.0,
                    " -> ".join(f"{x['loss']:.3f}" for x in log) + f"; peak {log[-1].get('mem_peak_alloc_gib')} GiB"))
        q.put((0, out, None))
    except Exception:
        q.put((0, out, traceback.format_exc()))


def test_gpu():
    if not torch.cuda.is_available():
        check("gpu: CUDA available", False, "no GPU")
        return
    with tempfile.TemporaryDirectory() as root:
        release = os.path.join(root, "release")
        make_tiny_release(release)
        q = mp.get_context("spawn").SimpleQueue()
        mp.spawn(worker_gpu, args=(1, 29740, root, release, q), nprocs=1)
        _, out, err = q.get()
    for name, ok, detail in out:
        check(name, ok, detail)
    if err:
        check("gpu: ran", False, err)


# --------------------------------------------------------------------------- config (the owner's Axolotl-style YAML)
def test_config():
    import logging

    import yaml
    from micro_engram.nemochonk.data import Tekken, tokenize_all
    from micro_engram.nemochonk.model import Linear
    from micro_engram.nemochonk.train import epoch_decay_lambda, load_config

    raw = yaml.safe_load(open(os.path.join(HERE, "configs", "nemochonk_animus_axolotl_style.yaml")))
    with tempfile.TemporaryDirectory() as d:
        data = os.path.join(d, "combined.jsonl")
        with open(data, "w") as f:  # role + value, reasoning_content, ShareGPT role names, as the mappings say
            for k in range(80):
                f.write(json.dumps({"conversations": [
                    {"role": "system", "value": "You are Clay."},
                    {"role": "human", "value": f"Hungry {k}?"},
                    {"role": "gpt", "value": "Always!", "reasoning_content": "He is a mudwing."}]}) + "\n")
        raw["datasets"][0]["path"] = data
        raw.update(output_dir=os.path.join(d, "out"), dataset_prepared_path=None, dataset_num_proc=2,
                   base_model=os.path.dirname(TEKKEN))
        records = []
        handler = logging.Handler()
        handler.emit = records.append
        logging.getLogger("micro_engram.nemochonk").addHandler(handler)
        cfg = load_config(raw)
        logging.getLogger("micro_engram.nemochonk").removeHandler(handler)
        warned = " ".join(r.getMessage() for r in records)
        check("config: the owner's Axolotl-style YAML loads; Axolotl-only keys in one warning",
              "fsdp_config" in warned and "load_in_4bit" in warned and cfg.lora_r == 128 and cfg.peft_use_rslora,
              warned[:160])
        for key, val in (("lora_target_modules", "x"), ("qlora_port_train_embeddings", True), ("optimizer", "sgd"),
                         ("train_on_inputs", True), ("no_such_key", 1)):
            try:
                load_config({**raw, key: val})
                check(f"config: {key}: {val!r} is refused", False, "accepted")
            except Exception as e:  # noqa: BLE001
                check(f"config: {key}: {val!r} is refused", True, str(e)[:90])
        lin = Linear(16, 16)
        lin.add_lora(128, 128, rslora=True)
        check("config: peft_use_rslora scales alpha / sqrt(r)", abs(lin.lora_scale - 128 / 128 ** 0.5) < 1e-9,
              f"{lin.lora_scale:.3f}")
        from micro_engram.train.data import EpochOfStep

        class Plan:
            def __init__(self, n):
                self.n = n

            def steps_per_epoch(self, epoch=0):
                return self.n

        f = epoch_decay_lambda(2, EpochOfStep(Plan(10)), 0.5)
        check("config: qlora_port_lr_epoch_decay: warmup, then x0.5 per epoch",
              [round(f(s), 3) for s in (0, 1, 2, 9, 10, 25)] == [0.333, 0.667, 1.0, 1.0, 0.5, 0.25])
        # the owner's case: 1648 steps in epoch 1, then a cleaned dataset with 1036 per epoch
        ends = []
        for at in ((1653, 1, 5), (1648, 0, 1648), (1660, 1, 12)):
            e = EpochOfStep(Plan(1036))
            e.resume(*at)
            ends.append((e(at[0]), e(2072), e(2683), e(2684), e(3719), e(3720), e.next_drop(at[0])))
        check("config: LR decay after resuming on a shorter dataset drops at the real epochs (2684, 3720)",
              all(x == (1, 1, 1, 2, 2, 3, 2684) for x in ends), str(ends))
        if os.path.isfile(TEKKEN):
            tok = Tekken(TEKKEN, cfg.reasoning_effort)
            s2 = tokenize_all(cfg, tok)
            s1 = tokenize_all(cfg.model_copy(update={"dataset_num_proc": 1}), tok)
            check("config: dataset_num_proc 2 == 1 process (same samples)", len(s1) == 80 and
                  (s1.tokens == s2.tokens).all() and (s1.trained == s2.trained).all(), f"{len(s1)} samples")
            ids, mask = s1.get(0)
            got = tok.raw.decode([int(i) for i, m in zip(ids, mask) if m], special_token_policy="keep")
            check("config: the mappings reach the trained text (value, reasoning_content, gpt -> assistant)",
                  got == "[THINK]He is a mudwing.[/THINK]Always!</s>", repr(got))


# --------------------------------------------------------------------------- exchange (3 ranks: pairwise / allgather == nccl)
def worker_exchange(rank, world, port, q):
    try:
        _init(rank, world, port)
        from micro_engram.nemochonk.experts import EPContext, Route

        g = torch.Generator().manual_seed(10 + rank)
        send = torch.randint(0, 6, (world,), generator=g)
        send[(rank + 1) % world] = 0  # empty pairs too
        rows = int(send.sum())
        x = torch.randn(rows, 5, generator=g).bfloat16()
        meta = torch.randn(rows, 3, generator=g)
        res = {}
        for mode in ("nccl", "pairwise", "allgather"):
            ep = EPContext(rank, world, 12, 16.0, exchange=mode)
            r = Route(send, ep)
            got = r.go(x)
            back = r.back(got * 2)
            res[mode] = (got.float().numpy(), r.go(meta).numpy(), back.float().numpy())
        ok = all((a == b).all() for m in ("pairwise", "allgather") for a, b in zip(res[m], res["nccl"]))
        q.put((rank, ok and (res["nccl"][2] == 2 * x.float().numpy()).all(), None))
    except Exception:
        q.put((rank, False, traceback.format_exc()))


def test_exchange():
    res = _spawn(worker_exchange, 3, 29770)
    for rank, ok, err in res:
        check(f"exchange: rank {rank}: pairwise and allgather == nccl all_to_all (uneven, empty pairs, there and back)",
              ok and not err, err or "")



# --------------------------------------------------------------------------- zero (sharded AdamW state)
def _zero_case(seed=0):
    g = torch.Generator().manual_seed(seed)
    shapes = [(4, 7), (5,), (3, 3), (11, 2)]  # 61 elements: does not split evenly over 2 or 3 ranks
    init = [torch.randn(s, generator=g) for s in shapes]
    grads = [[[torch.randn(s, generator=g) for s in shapes] for _ in range(3)] for _ in range(4)]  # step, rank, tensor
    return shapes, init, grads


def _zero_ref(steps, wd=0.1, clip=0.5):
    shapes, init, grads = _zero_case()
    ps = [torch.nn.Parameter(t.clone()) for t in init]
    opt = torch.optim.AdamW(ps, lr=0.05, betas=(0.9, 0.99), eps=1e-8, weight_decay=wd)
    norms = []
    for st in range(steps):
        for i, p in enumerate(ps):
            p.grad = sum(grads[st][r][i] for r in range(3))  # 3 data-parallel ranks, summed
        norms.append(float(torch.nn.utils.clip_grad_norm_(ps, clip)))
        opt.step()
    return [p.detach() for p in ps], norms


def worker_zero(rank, world, port, q, ckpt):
    try:
        _init(rank, world, port)
        from micro_engram.nemochonk.zero import ShardedAdamW

        shapes, init, grads = _zero_case()

        def make(start):
            ps = [torch.nn.Parameter(t.clone()) for t in start]
            z = ShardedAdamW([(f"p{i}", p) for i, p in enumerate(ps)], rank, world, lr=0.05, betas=(0.9, 0.99),
                             eps=1e-8, weight_decay=0.1, device=torch.device("cpu"))
            return ps, z

        def run(ps, z, steps):
            norms = []
            for st in steps:
                z.zero_grad()
                # this rank's share of the 3 reference ranks' gradients, accumulated like autograd does
                for r in range(3):
                    if r % world == rank:
                        for i, p in enumerate(ps):
                            p.grad.add_(grads[st][r][i])  # in place, as AccumulateGrad
                norms.append(float(z.step(0.5)))
            return norms

        out = {}
        if ckpt is None:  # 4 steps in one go, and the state after 2 steps
            ps, z = make(init)
            n = run(ps, z, [0, 1])
            sd = z.state_dict()
            mid = [p.detach().clone() for p in ps]
            n += run(ps, z, [2, 3])
            out = {"params": [p.detach().numpy().copy() for p in ps], "norms": n, "bytes": z.state_bytes(),
                   "sd": {k: (v.numpy() if torch.is_tensor(v) else v) for k, v in sd.items()},
                   "mid": [t.numpy() for t in mid]}
        else:  # resume the 2-step state on another number of ranks
            start = [torch.from_numpy(t) for t in ckpt["mid"]]
            ps, z = make(start)
            z.load_state_dict({k: (torch.from_numpy(v) if hasattr(v, "dtype") else v) for k, v in ckpt["sd"].items()})
            run(ps, z, [2, 3])
            out = {"params": [p.detach().numpy().copy() for p in ps]}
        q.put((rank, out, None))
    except Exception:
        q.put((rank, None, traceback.format_exc()))


def _spawn(fn, world, port, *args):
    q = mp.get_context("spawn").SimpleQueue()
    ctx = mp.spawn(fn, args=(world, port, q) + args, nprocs=world, join=False)
    res = sorted([q.get() for _ in range(world)], key=lambda r: r[0])
    ctx.join()
    return res


def test_zero():
    ref, ref_norms = _zero_ref(4)
    res = _spawn(worker_zero, 3, 29750, None)
    for rank, r, err in res:
        if err:
            check(f"zero: rank {rank} ran", False, err)
            return
    r0 = res[0][1]
    worst = max(max_rel(torch.from_numpy(a), b) for a, b in zip(r0["params"], ref))
    check("zero: sharded AdamW == torch AdamW on the summed gradient (clip 0.5, weight decay 0.1, 4 steps)",
          worst < 1e-6, f"max rel {worst:.1e}")
    check("zero: global grad norm == clip_grad_norm_'s", max(abs(a - b) / b for a, b in zip(r0["norms"], ref_norms)) < 1e-5,
          f"{[round(x, 4) for x in r0['norms']]} vs {[round(x, 4) for x in ref_norms]}")
    same = all((res[k][1]["params"][i] == r0["params"][i]).all() for k in range(3) for i in range(len(ref)))
    check("zero: every rank holds the same updated adapters", same)
    full = 2 * 61 * 4
    check("zero: each rank keeps 1/3 of the Adam state", r0["bytes"] <= full / 3 + 64, f"{r0['bytes']} of {full} bytes (+step)")
    res2 = _spawn(worker_zero, 2, 29760, {"sd": r0["sd"], "mid": r0["mid"]})
    for rank, r, err in res2:
        if err:
            check(f"zero: resume rank {rank} ran", False, err)
            return
    worst = max(max_rel(torch.from_numpy(a), b) for a, b in zip(res2[0][1]["params"], ref))
    check("zero: state saved on 3 ranks, resumed on 2 == 4 steps in one go", worst < 1e-6, f"max rel {worst:.1e}")
    # bf16-stored moments (expert_adam_bf16): close to fp32 AdamW, and its stochastic rounding keeps v moving
    from micro_engram.nemochonk.zero import AdamWBf16State
    g = torch.Generator().manual_seed(0)
    p0 = torch.randn(64, 32, generator=g)
    a, b = torch.nn.Parameter(p0.clone()), torch.nn.Parameter(p0.clone())
    oa, ob = torch.optim.AdamW([a], lr=1e-3, weight_decay=0.01), AdamWBf16State([b], lr=1e-3, weight_decay=0.01)
    for i in range(300):
        gr = torch.randn(64, 32, generator=g) * (0.1 + 0.9 * (i % 7) / 7)
        a.grad, b.grad = gr.clone(), gr.clone()
        oa.step()
        ob.step()
    ua, ub = a.detach() - p0, b.detach() - p0
    check("zero: AdamW with bf16 moments (stochastic rounding) ~ fp32 AdamW over 300 steps",
          float((ua - ub).norm() / ua.norm()) < 0.03, f"update diff {float((ua - ub).norm() / ua.norm()):.2%}")


# --------------------------------------------------------------------------- eval (merge comparison script)
def worker_eval(rank, world, port, q, root, release):
    try:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world),
                          LOCAL_RANK=str(rank), MICRO_ENGRAM_CPU="1")
        torch.set_num_threads(1)
        import logging
        logging.basicConfig(level=logging.ERROR)
        import yaml
        from micro_engram.nemochonk.train import Trainer, load_config

        cfg = train_cfg(root, release, os.path.join(root, "ev"), max_steps=3, learning_rate=0.05)
        t = Trainer(load_config(cfg))
        t.build()
        t.train()
        dist.barrier()
        cfg_file = os.path.join(root, "cfg.yaml")
        if rank == 0:
            yaml.safe_dump(cfg, open(cfg_file, "w"))
        dist.barrier()
        import eval_nemochonk_merge as E
        res, bins = E.main(["--config", cfg_file, "--adapter", os.path.join(root, "ev"), "--rows", "4", "--seeds", "0"])
        q.put((rank, ([(n, l, c) for n, l, c in res], bins), None))
    except Exception:
        q.put((rank, None, traceback.format_exc()))


def test_eval():
    if not os.path.isfile(TEKKEN):
        check("eval: tekken.json found", False, TEKKEN)
        return
    with tempfile.TemporaryDirectory() as root:
        release = os.path.join(root, "release")
        make_tiny_release(release)
        res = _spawn(worker_eval, 2, 29790, root, release)
        errs = [e for _, _, e in res if e]
        if errs:
            check("eval: ran", False, errs[0])
            return
        (variants, bins) = res[0][1]
        got = {n: l for n, l, _ in variants}
        changed = {n: c for n, _, c in variants}
        check("eval: all variants ran", {"base", "lora", "merged-nearest", "merged-stochastic s0"} <= set(got), str(got))
        # independent reference: the plain model on the same rows
        from merge_nemochonk_lora import merge
        from micro_engram.nemochonk.checkpoint import merged_experts
        from micro_engram.nemochonk.data import Tekken, prepare
        from micro_engram.nemochonk.shard import reference_loss_sum
        from micro_engram.nemochonk.train import load_config
        from micro_engram.train.data import collate

        m = merge(release, os.path.join(root, "ev"), os.path.join(root, "merged"))  # plain model + adapter (unmerged)
        cfg = load_config(train_cfg(root, release, os.path.join(root, "ev")))
        tok = Tekken(release)
        samples = prepare(cfg, tok)
        tot = cnt = 0.0
        rows = []
        for b in bins:
            c = collate(samples, [b], cfg.sequence_len, tok.pad_id)
            rows.append({k: v.reshape(-1) for k, v in c.items()})

        def ref_loss():
            t, n = 0.0, 0
            with torch.no_grad():
                for r in rows:
                    t += float(reference_loss_sum(m, r["input_ids"], r["position_ids"], r["labels"]))
                    n += int((r["labels"] != -100).sum())
            return t / n

        lora_ref = ref_loss()
        rel = abs(got["lora"] - lora_ref) / lora_ref
        check("eval: `lora` == the plain model with the adapter (same rows)", rel < 2e-3, f"{got['lora']:.5f} vs {lora_ref:.5f}")
        for blk in m.layers:  # merged-nearest: experts re-quantized, expert LoRA off, trunk LoRA on
            if blk.spec.ffn == "moe" and blk.experts.has_lora():
                ex = blk.experts
                with torch.no_grad():
                    w1, w2 = merged_experts(ex, "w1"), merged_experts(ex, "w2")
                    ex.w1_packed.copy_(w1)
                    ex.w2_packed.copy_(w2)
                ex.lora_scale = 0.0
        near_ref = ref_loss()
        rel = abs(got["merged-nearest"] - near_ref) / near_ref
        check("eval: `merged-nearest` == the plain model with merged experts", rel < 2e-3,
              f"{got['merged-nearest']:.5f} vs {near_ref:.5f}; {100 * changed['merged-nearest']:.2f}% expert values changed")
        check("eval: base differs from lora (the adapter does something)", abs(got["base"] - got["lora"]) > 1e-3,
              f"base {got['base']:.4f}, lora {got['lora']:.4f}")


def main():
    which = sys.argv[1:] or ["experts", "exchange", "shard", "expert_lora", "merge_aware", "merge_aware_train", "lr_resume", "load", "zero", "data", "config", "train"]
    for w in which:
        globals()[f"test_{w}"]()
    bad = 0
    for name, ok, detail in RESULTS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  ({detail})" if detail else f"[{'PASS' if ok else 'FAIL'}] {name}")
        bad += not ok
    print(f"{len(RESULTS) - bad} passed, {bad} failed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
