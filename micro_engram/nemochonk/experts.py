"""Routed experts for training: grouped compute + expert parallelism (phase 4).

Profile of the first 6x3090 run (2026-12-19, one step = 3 x 8192 tokens): 28% of GPU time in the
all-gathers of whole blocks (the MXFP4 experts are 48 of the 57 GB), ~35% in the per-expert Python
loop (~130k FrozenMXFP4Linear calls per step, over a million small kernels; the CPU was busy the
whole step). Here:

  expert parallelism  every rank keeps experts [r*per, (r+1)*per) of every MoE layer for good (never
                      gathered). A block sends each (token, expert) row to the expert's owner
                      (all_to_all), the owner computes, the rows come back (all_to_all); the backward
                      does the same with the gradients. ~120 MB per MoE block instead of a 1.8 GB gather.
  grouped compute     the owner sorts its rows by expert, cuts them into tiles of at most TILE_ROWS
                      rows (a hot expert gets tens of thousands of rows from 6 GPUs: padding whole
                      experts to the busiest one OOMed, 2026-12-19) and runs `chunk` tiles at a time
                      as two padded bmm's (dequantized together, with a 256-entry byte -> two-values
                      table): tens of kernels per layer instead of thousands.

The backward recomputes per chunk (dequant + first matmul) instead of keeping [rows, 4096]
activations. Routing weights stay outside (the combine is plain autograd), so the gradient that
flows through the router's weights to the residual streams is unchanged.
"""
import torch
import torch.distributed as dist

from .quant import E2M1, e8m0_to_float

_LUT: dict = {}


def _byte_lut(device, dtype):
    """[256, 2]: byte -> (value of the low nibble, value of the high nibble)."""
    key = (torch.device(device), dtype)
    if key not in _LUT:
        t = torch.tensor(E2M1, dtype=torch.float32)
        b = torch.arange(256)
        _LUT[key] = torch.stack((t[b & 15], t[b >> 4]), dim=-1).to(device=device, dtype=dtype)
    return _LUT[key]


def dequant_mxfp4_fast(packed, scale, dtype=torch.bfloat16):
    """Same values as quant.dequant_mxfp4 (E2M1 x power of two is exact in bf16), one lookup per byte."""
    *lead, rows, half = packed.shape
    cols = half * 2
    vals = _byte_lut(packed.device, dtype)[packed.int()]                 # [..., rows, half, 2]
    vals = vals.reshape(*lead, rows, cols // 32, 32)
    s = e8m0_to_float(scale).to(dtype).unsqueeze(-1)                     # powers of two: exact in bf16
    return (vals * s).reshape(*lead, rows, cols)


TILE_ROWS = 2048  # rows of one expert per bmm slot: a hot expert (tens of thousands of rows) is split


def _tiles(counts, tile_rows):
    """(expert, first row, end row) pieces of at most tile_rows rows of the expert-sorted rows,
    longest first (so a group of consecutive tiles pads little)."""
    out, start = [], 0
    for e, c in enumerate(counts):
        for s in range(start, start + c, tile_rows):
            out.append((e, s, min(s + tile_rows, start + c)))
        start += c
    out.sort(key=lambda t: t[1] - t[2])
    return out


def _tile_groups(counts, chunk, tile_rows, device):
    """Per group of up to `chunk` tiles: (expert ids [G], cap, row index [n] into the sorted rows,
    slot [n], position in slot [n]). Memory per group <= chunk x tile_rows rows, whatever the load."""
    import numpy as np

    tiles = _tiles(counts, tile_rows)
    for g in range(0, len(tiles), chunk):
        group = tiles[g:g + chunk]
        cap = max(e - s for _, s, e in group)
        rows = np.concatenate([np.arange(s, e) for _, s, e in group])
        slot = np.concatenate([np.full(e - s, j) for j, (_, s, e) in enumerate(group)])
        within = np.concatenate([np.arange(e - s) for _, s, e in group])
        idx = torch.from_numpy(np.stack([rows, slot, within])).to(device, non_blocking=True)
        experts = torch.tensor([t[0] for t in group], device=device)
        yield experts, cap, idx[0], idx[1], idx[2]


class _SteLora(torch.autograd.Function):
    """Merge-aware experts: y = x W^T with W = MXFP4(W0 + s B A) already in the packed weights. Passing the
    gradient straight through the rounding gives dL/dW = g^T x, so dL/dB = s g^T (x A^T) and
    dL/dA = s (g B)^T x: the ordinary LoRA's gradient, with no dense [H, L] gradient in between.
    y goes through unchanged; x gets nothing here (its gradient is W's matmul's)."""

    @staticmethod
    def forward(ctx, y, x, A, B, scale):
        ctx.save_for_backward(x, A, B)
        ctx.scale = scale
        return y.view_as(y)

    @staticmethod
    def backward(ctx, g):
        x, A, B = ctx.saved_tensors
        A_, B_ = A.to(x.dtype), B.to(x.dtype)
        gB = torch.matmul(g.transpose(-1, -2), torch.matmul(x, A_.transpose(-1, -2))) * ctx.scale
        gA = torch.matmul(torch.matmul(g, B_).transpose(-1, -2), x) * ctx.scale
        return g, None, gA.to(A.dtype), gB.to(B.dtype), None


def _chunk_forward(rows_x, slot, within, cap, W1, W2, clamp, lora=None):
    """lora: (A1 [G, r, L], B1 [G, H, r], A2 [G, r, H], B2 [G, L, r], scale, merge_aware) of the group's
    tiles' experts. merge_aware: W1 / W2 already contain it, it only collects its gradients."""
    from .model import clamped_relu2, lora_delta

    G = W1.shape[0]
    Xp = rows_x.new_zeros(G, cap, rows_x.shape[1])
    Xp[slot, within] = rows_x
    pre = torch.bmm(Xp, W1.transpose(1, 2))
    if lora is not None and lora[5]:
        pre = _SteLora.apply(pre, Xp, lora[0], lora[1], lora[4])
    elif lora is not None:
        pre = pre + lora_delta(Xp, lora[0], lora[1], lora[4])
    h = clamped_relu2(pre, clamp)
    del pre
    y = torch.bmm(h, W2.transpose(1, 2))
    if lora is not None and lora[5]:
        y = _SteLora.apply(y, h, lora[2], lora[3], lora[4])
    elif lora is not None:
        y = y + lora_delta(h, lora[2], lora[3], lora[4])
    return Xp, y


def expert_mlp(x, eid, w, clamp, chunk=8, grad_y=None, tile_rows=TILE_ROWS, lora=None):
    """Rows x [n, L] for local experts eid [n] (0 .. E_local-1), w = (w1_packed, w1_scale, w2_packed,
    w2_scale) of the local experts. Returns y [n, L]; with grad_y, returns (dL/dx [n, L], y [n, L])
    (recomputing each group under autograd: the same ops as the forward). lora: the local experts'
    (lora_A1, lora_B1, lora_A2, lora_B2, scale, merge_aware); with grad_y their gradients are ADDED to their .grad
    (index_add over the tiles' experts: a hot expert's tiles all land on its own row)."""
    w1p, w1s, w2p, w2s = w[:4]
    E = w1p.shape[0]
    n = x.shape[0]
    out = torch.empty_like(x)
    if n == 0:
        return out if grad_y is None else (out, torch.empty_like(x))
    order = torch.argsort(eid, stable=True)
    xs = x[order]
    gs = grad_y[order] if grad_y is not None else None
    counts = torch.bincount(eid, minlength=E).tolist()
    res = torch.empty_like(xs)
    res_y = torch.empty_like(xs) if grad_y is not None else None
    for experts, cap, rows, slot, within in _tile_groups(counts, chunk, tile_rows, x.device):
        W1 = dequant_mxfp4_fast(w1p[experts], w1s[experts], x.dtype)
        W2 = dequant_mxfp4_fast(w2p[experts], w2s[experts], x.dtype)
        lg = None
        if lora is not None:
            lg = [t[experts].detach() for t in lora[:4]]
        if grad_y is None:
            with torch.no_grad():
                _, Y = _chunk_forward(xs[rows], slot, within, cap, W1, W2, clamp,
                                      None if lg is None else (*lg, *lora[4:]))
            res[rows] = Y[slot, within]
        else:
            with torch.enable_grad():
                rx = xs[rows].detach().requires_grad_(True)
                if lg is not None:
                    lg = [t.requires_grad_(True) for t in lg]
                _, Y = _chunk_forward(rx, slot, within, cap, W1, W2, clamp,
                                      None if lg is None else (*lg, *lora[4:]))
                gY = torch.zeros_like(Y)
                gY[slot, within] = gs[rows]
                grads = torch.autograd.grad(Y, [rx] + (lg or []), gY)
            g_rows = grads[0]
            if lg is not None:
                for p, gp in zip(lora[:4], grads[1:]):
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    p.grad.index_add_(0, experts, gp.to(p.grad.dtype))
            res[rows] = g_rows
            res_y[rows] = Y.detach()[slot, within]
        del W1, W2, Y
    out[order] = res
    if grad_y is None:
        return out
    y = torch.empty_like(x)
    y[order] = res_y
    return out, y


class EPContext:
    """This rank's experts of one MoE layer and how to reach the others."""

    def __init__(self, rank, world, n_experts, clamp, chunk=8, combine="fp32", exchange="pairwise"):
        self.rank, self.world, self.clamp, self.chunk = rank, world, clamp, chunk
        if exchange not in EXCHANGES:
            raise ValueError(f"expert_exchange must be one of {EXCHANGES}, not {exchange!r}")
        self.exchange = exchange
        # the owner's partial sums (its experts of a token, weighted) go back in fp32: exactly the plain
        # model's fp32 combine. bf16 halves that exchange but rounds each rank's share once more.
        if combine not in ("fp32", "bf16"):
            raise ValueError(f"expert_combine must be fp32 or bf16, not {combine!r}")
        self.combine_fp32 = combine == "fp32"
        self.per = -(-n_experts // world)
        self.lo = min(rank * self.per, n_experts)
        self.n_local = max(0, min(self.per, n_experts - self.lo))
        self.rows_received = 0  # (token, expert) rows this rank computed: load-imbalance stat

    @property
    def group(self):
        from ..rows import _group
        return _group(self.world)


EXCHANGES = ("pairwise", "allgather", "nccl")


class Route:
    """Who sends how many rows to whom, for one exchange and its way back. counts [w, w]: row i =
    rows rank i sends to each rank (one small all_gather: cheap on every transport)."""

    def __init__(self, send_t, ep):
        self.ep, self.rank, self.world = ep, ep.rank, ep.world
        self.group = ep.group if ep.world > 1 else None
        if self.group is None:
            self.counts = [send_t.tolist()]
        else:
            m = torch.empty(self.world * self.world, dtype=send_t.dtype, device=send_t.device)
            dist.all_gather_into_tensor(m, send_t.contiguous(), group=self.group)
            self.counts = m.view(self.world, self.world).tolist()
        self.send = self.counts[self.rank]
        self.recv = [self.counts[j][self.rank] for j in range(self.world)]

    def go(self, x):
        """This rank's rows (grouped by destination, `send` sizes) -> the rows sent to it, by source."""
        return _exchange(x, self.counts, self.rank, self.group, self.ep.exchange)

    def back(self, x):
        """The way back: rows grouped by source (`recv` sizes) -> returned to their senders."""
        t = [list(r) for r in zip(*self.counts)]
        return _exchange(x, t, self.rank, self.group, self.ep.exchange)


def _exchange(x, counts, rank, group, mode):
    """all_to_all of rows: counts[i][j] = rows rank i sends to rank j; x holds this rank's rows in
    destination order. Three ways to do it (the same result), because on the owner's 6x3090 NCCL's
    all_to_all runs at 0.4 GB/s while its ring all_gather runs at 10 GB/s (bench_nccl.py, 2026-12-19):
      nccl       dist.all_to_all_single
      pairwise   world-1 rounds, round s: send to rank+s, receive from rank-s (ring-like traffic)
      allgather  every rank all_gathers its whole (padded) send buffer and keeps its share
                 (~world x the bytes, at ring speed)"""
    if group is None:
        return x
    world = len(counts)
    send = counts[rank]
    recv = [counts[j][rank] for j in range(world)]
    x = x.contiguous()
    tail = tuple(x.shape[1:])
    if mode == "nccl":
        out = x.new_empty((sum(recv),) + tail)
        dist.all_to_all_single(out, x, recv, send, group=group)
        return out
    if mode == "pairwise":
        out = x.new_empty((sum(recv),) + tail)
        xs, outs = list(torch.split(x, send)), list(torch.split(out, recv))
        outs[rank].copy_(xs[rank])
        for s in range(1, world):
            dst, src = (rank + s) % world, (rank - s) % world
            ops = []
            if send[dst]:
                ops.append(dist.P2POp(dist.isend, xs[dst], dst, group))
            if recv[src]:
                ops.append(dist.P2POp(dist.irecv, outs[src], src, group))
            if ops:
                for req in dist.batch_isend_irecv(ops):
                    req.wait()
        return out
    if mode == "allgather":
        totals = [sum(r) for r in counts]
        mx = max(totals)
        if mx == 0:
            return x.new_empty((0,) + tail)
        pad = x.new_zeros((mx,) + tail)
        pad[:x.shape[0]] = x
        full = x.new_empty((world * mx,) + tail)
        dist.all_gather_into_tensor(full, pad, group=group)
        parts = []
        for j in range(world):
            off = j * mx + sum(counts[j][:rank])
            parts.append(full[off:off + counts[j][rank]])
        return torch.cat(parts)
    raise ValueError(f"expert_exchange must be one of {EXCHANGES}, not {mode!r}")


class _ExpertParallel(torch.autograd.Function):
    """out [T, L] = sum_j weights[t, j] * expert_{ids[t, j]}(x[t]), the experts computed by their owners.

    One row per (token, owner rank), not per (token, expert): a token's k experts sit on ~5 of 6
    ranks, so this halves every exchange. The owner applies the routing weights and sums its
    experts in fp32 before sending back (fp32 by default: the plain model's exact combine; bf16 with
    expert_combine: bf16, half the bytes); in the backward it computes the
    gradient of the input rows and of the routing weights (<g, y_e>). Collective: every rank calls
    it at the same point."""

    @staticmethod
    def forward(ctx, x, ids, weights, ep, w):
        T, k = ids.shape
        owner = ids // ep.per                                                   # [T, k]
        key = torch.arange(T, device=x.device)[:, None] * ep.world + owner
        uniq, inv = torch.unique(key.reshape(-1), return_inverse=True)          # (token, owner) pairs
        P = uniq.numel()
        pair_tok, pair_owner = uniq // ep.world, uniq % ep.world
        slot = torch.arange(k, device=x.device).repeat(T)
        meta = torch.full((P, 2 * k), -1.0, dtype=torch.float32, device=x.device)
        meta[inv, slot] = (ids - owner * ep.per).reshape(-1).float()           # local expert id per slot
        meta[inv, k + slot] = weights.reshape(-1).float()                      # its routing weight
        order = torch.argsort(pair_owner, stable=True)
        route = Route(torch.bincount(pair_owner, minlength=ep.world), ep)
        xr = route.go(x[pair_tok[order]])                                       # [R, L]
        mr = route.go(meta[order])                                              # [R, 2k]
        ar, aj = (mr[:, :k] >= 0).nonzero(as_tuple=True)                       # assignments on this rank
        e = mr[ar, aj].long()
        wa = mr[ar, k + aj]
        y = expert_mlp(xr[ar], e, w, ep.clamp, ep.chunk, lora=ctx_lora(w))
        yr = torch.zeros(xr.shape, dtype=torch.float32, device=x.device)
        yr.index_add_(0, ar, y.float() * wa[:, None])
        yb = route.back(yr if ep.combine_fp32 else yr.to(x.dtype))                           # back, in send order
        out = torch.zeros(T, x.shape[1], dtype=torch.float32, device=x.device)
        out.index_add_(0, pair_tok[order], yb.float())
        ep.rows_received += int(ar.numel())
        ctx.ep, ctx.w, ctx.route, ctx.k = ep, w, route, k
        ctx.save_for_backward(xr, ar, aj, e, wa, order, pair_tok, inv, slot)
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        xr, ar, aj, e, wa, order, pair_tok, inv, slot = ctx.saved_tensors
        ep, k = ctx.ep, ctx.k
        route = ctx.route
        gr = route.go(g.to(xr.dtype)[pair_tok[order]])                          # [R, L]
        ga = gr[ar]                                                             # dL/d(out row) per assignment
        gy = (ga.float() * wa[:, None]).to(xr.dtype)                            # dL/dy_e = w_e g
        gx_a, y = expert_mlp(xr[ar], e, ctx.w, ep.clamp, ep.chunk, grad_y=gy, lora=ctx_lora(ctx.w))
        gxr = torch.zeros(xr.shape, dtype=torch.float32, device=xr.device)
        gxr.index_add_(0, ar, gx_a.float())
        gwr = torch.zeros(xr.shape[0], k, dtype=torch.float32, device=xr.device)
        gwr[ar, aj] = (ga.float() * y.float()).sum(-1)                         # dL/dw_e = <g, y_e>
        gxb = route.back(gxr if ep.combine_fp32 else gxr.to(xr.dtype))
        gwb = route.back(gwr)
        T = g.shape[0]
        gx = torch.zeros(T, xr.shape[1], dtype=torch.float32, device=xr.device)
        gx.index_add_(0, pair_tok[order], gxb.float())
        gw_pairs = torch.empty_like(gwb)
        gw_pairs[order] = gwb                                                   # back to pair order
        gw = gw_pairs[inv, slot].reshape(T, k)
        return gx.to(g.dtype), None, gw, None, None


def ctx_lora(w):
    """The local experts' LoRA travels as the 5th item of the weights tuple (None without expert LoRA)."""
    return w[4] if len(w) > 4 else None


def routed_experts_ep(module, x, ids, weights):
    """RoutedExperts.forward with expert parallelism: x [T, L], ids [T, k], weights [T, k] fp32."""
    w = (module.w1_packed, module.w1_scale, module.w2_packed, module.w2_scale, module.lora_tensors())
    return _ExpertParallel.apply(x, ids, weights, module.ep, w)
