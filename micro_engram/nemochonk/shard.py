"""NemoChonk across GPUs for LoRA training: the frozen base sharded by bytes, one block gathered
at a time; LoRA replicated (data parallel).

Why not FSDP2: nothing in the base trains, so there is nothing to reduce-scatter, and a block
mixes bf16, fp32 and packed-MXFP4 uint8 tensors. Here every block's frozen tensors are laid out
as one flat byte buffer (64-byte aligned entries) and each rank keeps 1/world of the bytes
(`BlockShard`). Running a block = all_gather the bytes, view them as the block's tensors, run the
module with them (`torch.func.functional_call`), drop the buffer. The next block's gather is
issued before the current block runs (prefetch), on both the forward and the backward pass.

Per block, the training forward runs WITHOUT autograd and keeps only the block's input
(`_Block`), on the CPU when activation offloading is on (pinned memory, side-stream copy). The
backward gathers the block again, recomputes it with autograd from that input and back-propagates
the incoming gradient: LoRA gradients accumulate into the replicated adapters (all-reduced by the
trainer), the input gradient goes to the block before. One gathered block's graph is alive at a
time. (This is reentrant gradient checkpointing per block, with the weights re-gathered.)

Embedding and output head are row-sharded over the ranks (train.head.VocabShard: all_to_all for
the embedding, chunked vocab-parallel loss); the final readout + norm are tiny and replicated.
Every rank must run the same blocks in the same order (collectives): rows have the same length on
every rank (padded), so they do.
"""
import math

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.func import functional_call

from ..rows import row_range
from ..train.head import VocabShard
from .checkpoint import fit_tensor, iter_checkpoint
from .gdp import doc_starts_from_positions

ALIGN = 64
EXPERT_LEAVES = ("w1_packed", "w1_scale", "w2_packed", "w2_scale")


def _align(n, a=ALIGN):
    return -(-n // a) * a


def _nbytes(shape, dtype):
    return math.prod(shape) * torch.empty((), dtype=dtype).element_size()


class BlockShard:
    """The frozen tensors of one module as a flat byte buffer, 1/world of it on this rank.

    entries: name -> (dtype, shape, byte offset). Rank r owns bytes [r*per, (r+1)*per)."""

    def __init__(self, module, rank, world, device, skip=None):
        self.rank, self.world, self.device = rank, world, device
        self.entries, off = {}, 0
        for name, p in module.named_parameters():
            if p.requires_grad:
                continue  # LoRA: replicated, trained
            if skip is not None and skip(name):
                continue  # routed experts under expert parallelism: kept whole by their owner
            self.entries[name] = (p.dtype, tuple(p.shape), off)
            off += _align(_nbytes(p.shape, p.dtype))
        self.total = off
        self.per = _align(-(-off // world))
        self.lo = rank * self.per
        self.local = torch.zeros(self.per, dtype=torch.uint8, device=device)

    def nbytes(self, name):
        dtype, shape, _ = self.entries[name]
        return _nbytes(shape, dtype)

    @torch.no_grad()
    def write(self, name, t, sub=None):
        """Put this rank's bytes of tensor `name` (or of row `sub` of its first dim) from `t`."""
        dtype, shape, off = self.entries[name]
        n = _nbytes(shape, dtype)
        if sub is not None:
            row = n // shape[0]
            off, n, shape = off + sub * row, row, shape[1:]
        lo, hi = max(off, self.lo), min(off + n, self.lo + self.per)
        if lo >= hi:
            return
        b = t.to(dtype).reshape(shape).contiguous().view(-1).view(torch.uint8)
        self.local[lo - self.lo:hi - self.lo].copy_(b[lo - off:hi - off])

    def overlaps(self, name, sub=None):
        dtype, shape, off = self.entries[name]
        n = _nbytes(shape, dtype)
        if sub is not None:
            n //= shape[0]
            off += sub * n
        return off < self.lo + self.per and self.lo < off + n

    def gather(self, async_op=False):
        """(full byte buffer, work or None)."""
        if self.world == 1:
            return self.local, None
        full = torch.empty(self.per * self.world, dtype=torch.uint8, device=self.device)
        work = dist.all_gather_into_tensor(full, self.local, async_op=async_op)
        return full, work

    def views(self, full):
        out = {}
        for name, (dtype, shape, off) in self.entries.items():
            n = _nbytes(shape, dtype)
            out[name] = full[off:off + n].view(dtype).view(shape)
        return out


class _Prefetch:
    """At most one gathered-ahead block (forward: the next one; backward: the previous one)."""

    def __init__(self, shards):
        self.shards, self.pending = shards, None

    def acquire(self, i, nxt):
        if self.pending is not None and self.pending[0] == i:
            _, full, work = self.pending
            if work is not None:
                work.wait()
        else:
            if self.pending is not None:  # gathered something never used: finish it, drop it
                if self.pending[2] is not None:
                    self.pending[2].wait()
            full, _ = self.shards[i].gather()
        self.pending = None
        if nxt is not None and 0 <= nxt < len(self.shards):
            f, w = self.shards[nxt].gather(async_op=True)
            self.pending = (nxt, f, w)
        return self.shards[i].views(full)


class _Block(torch.autograd.Function):
    @staticmethod
    def forward(ctx, streams, trigger, model, i):
        ctx.rng = model.rng_state()  # before the block: the recompute draws the same dropout masks
        with torch.no_grad():
            out = model.run_block(i, streams, nxt=i + 1)
        ctx.model, ctx.i = model, i
        ctx.saved = model.stash(streams, i)
        return out

    @staticmethod
    def backward(ctx, grad):
        model, i = ctx.model, ctx.i
        x = model.unstash(ctx.saved).detach().requires_grad_(True)
        ctx.saved = None
        with torch.enable_grad(), model.restore_rng(ctx.rng):
            out = model.run_block(i, x, nxt=i - 1)
        torch.autograd.backward(out, grad)
        return x.grad, None, None, None


class ShardedNemoChonk:
    """Training-time NemoChonk: `module` is the model structure (frozen tensors on `meta` once
    sharded, LoRA real and replicated on `device`)."""

    def __init__(self, module, rank, world, device, chunk_tokens=2048, offload=None, prefetch=True,
                 expert_parallel=True, expert_chunk=8, expert_combine="fp32", offload_keep=0,
                 expert_exchange="pairwise"):
        from .experts import EPContext

        self.module, self.cfg = module, module.cfg
        self.rank, self.world, self.device = rank, world, device
        # expert parallelism: every rank keeps its own experts of every MoE layer (never gathered)
        self.ep = {}
        if expert_parallel:
            for b, block in enumerate(module.layers):
                if block.spec.ffn == "moe":
                    self.ep[b] = EPContext(rank, world, self.cfg.n_experts, self.cfg.clamp, expert_chunk,
                                           expert_combine, expert_exchange)
        self.shards = [BlockShard(blk, rank, world, device,
                                  skip=(lambda n: n.startswith("experts.")) if b in self.ep else None)
                       for b, blk in enumerate(module.layers)]
        self.prefetch = _Prefetch(self.shards) if prefetch else None
        self.offload = offload
        self.offload_keep = max(0, int(offload_keep))  # the last N blocks' inputs stay on the GPU
        self.chunk_tokens = chunk_tokens
        self.embed = self.head = None
        self.ctx = None
        self.trigger = torch.ones((), device=device, requires_grad=True)  # makes block 0's backward run
        self.dropout = any(getattr(m, "lora_dropout", 0) for m in module.modules())

    # ---------------------------------------------------------------- building
    def _small(self):
        """Replicated frozen tensors outside the blocks (final readout + norm)."""
        return {"wide_residual_readout.read_logit": self.module.wide_residual_readout,
                "norm.weight": self.module.norm}

    def materialize_small(self):
        for name, mod in self._small().items():
            leaf = name.rsplit(".", 1)[1]
            p = getattr(mod, leaf)
            if p.is_meta:
                setattr(mod, leaf, torch.nn.Parameter(torch.empty(p.shape, dtype=p.dtype, device=self.device),
                                                     requires_grad=False))

    def head_weight_name(self):
        return "tok_embeddings" if self.cfg.tied_embeddings else "output"

    def _vocab(self, local, dtype):
        return VocabShard.from_local(local, self.cfg.vocab_size, self.rank, self.world,
                                     chunk_tokens=self.chunk_tokens, dtype=dtype)

    def _set_vocab(self, embed_local, head_local):
        # the head runs in fp32 (params.json: unemb_logits_in_fp32): bf16 logits would round a
        # logit of ~20 by ~0.08, which moves the softmax by several percent
        self.embed = self._vocab(embed_local, torch.bfloat16)
        self.head = self._vocab(head_local, torch.float32)
        # TF32 for the head's matmuls: its weight and inputs are bf16 values (exact in TF32); was ~5.4 s
        # of a 64 s step in fp32 (profile 2026-12-19)
        self.head.tf32 = True

    @classmethod
    @torch.no_grad()
    def from_module(cls, module, rank, world, device, **kw):
        """From a materialized model (tests): copies this rank's bytes, then moves the frozen
        tensors of the blocks to `meta`."""
        self = cls(module, rank, world, device, **kw)
        for b, block in enumerate(module.layers):
            for name, p in block.named_parameters():
                if not p.requires_grad and name in self.shards[b].entries:
                    self.shards[b].write(name, p.data)
        for b, ctx in self.ep.items():
            ex = module.layers[b].experts
            self._install_experts(b, {leaf: getattr(ex, leaf).data[ctx.lo:ctx.lo + ctx.n_local]
                                      for leaf in EXPERT_LEAVES})
        start, rows = row_range(self.cfg.vocab_size, rank, world)
        self._set_vocab(module.tok_embeddings[start:start + rows].to(device),
                        module.head_weight()[start:start + rows].to(device))
        for name, mod in self._small().items():
            leaf = name.rsplit(".", 1)[1]
            setattr(mod, leaf, torch.nn.Parameter(getattr(mod, leaf).data.to(device), requires_grad=False))
        self._drop_frozen()
        self._lora_to_device()
        return self

    @classmethod
    @torch.no_grad()
    def from_checkpoint(cls, module, path, rank, world, device, **kw):
        """`module` built on `meta` (LoRA added and materialized). Reads only the tensors whose
        bytes this rank holds (plus its vocab rows of the embedding / head)."""
        self = cls(module, rank, world, device, **kw)
        self.materialize_small()
        start, rows = row_range(self.cfg.vocab_size, rank, world)
        vocab_local = {}
        small = self._small()
        seen = [set() for _ in self.shards]
        expert_rows = {}
        for b in self.ep:
            self._install_experts(b, None)

        def block_of(pname):
            if not pname.startswith("layers."):
                return None, pname
            _, b, rest = pname.split(".", 2)
            return int(b), rest

        def wanted(pname, slot):
            b, rest = block_of(pname)
            if b is None:
                return True
            if b in self.ep and rest.startswith("experts."):
                ctx = self.ep[b]
                return slot is not None and ctx.lo <= slot[0] < ctx.lo + ctx.n_local
            if rest not in self.shards[b].entries:
                raise KeyError(f"checkpoint tensor -> {pname} has no parameter")
            return self.shards[b].overlaps(rest, None if slot is None else slot[0])

        for name, pname, slot, load in iter_checkpoint(path, self.cfg, wanted):
            b, rest = block_of(pname)
            if b is None:
                if pname in ("tok_embeddings", "output"):
                    vocab_local[pname] = load()[start:start + rows].to(device=device)
                elif pname in small:
                    mod, leaf = small[pname], pname.rsplit(".", 1)[1]
                    p = getattr(mod, leaf)
                    p.copy_(fit_tensor(name, pname, load(), p.shape).to(p.dtype))
                else:
                    raise KeyError(f"checkpoint tensor {name} -> {pname} has no parameter")
                continue
            t = load()
            sh = self.shards[b]
            if slot is not None and b in self.ep:
                if t.dtype != torch.uint8:
                    raise TypeError(f"{name}: routed experts must be packed MXFP4 (uint8), got {t.dtype}")
                getattr(module.layers[b].experts, rest.removeprefix("experts."))[slot[0] - self.ep[b].lo].copy_(t)
                expert_rows[(b, rest)] = expert_rows.get((b, rest), 0) + 1
                continue
            if slot is not None:
                if t.dtype != torch.uint8:
                    raise TypeError(f"{name}: routed experts must be packed MXFP4 (uint8), got {t.dtype}")
                sh.write(rest, t, sub=slot[0])
                expert_rows[(b, rest)] = expert_rows.get((b, rest), 0) + 1
            else:
                sh.write(rest, fit_tensor(name, pname, t, sh.entries[rest][1]))
                seen[b].add(rest)
        # every tensor this rank owns bytes of must have been written
        missing = []
        for b, sh in enumerate(self.shards):
            for rest in sh.entries:
                if not sh.overlaps(rest):
                    continue
                shape = sh.entries[rest][1]
                if rest.startswith("experts."):
                    want = sum(sh.overlaps(rest, e) for e in range(shape[0]))
                    if expert_rows.get((b, rest), 0) != want:
                        missing.append(f"layers.{b}.{rest} ({expert_rows.get((b, rest), 0)}/{want} experts)")
                elif rest not in seen[b]:
                    missing.append(f"layers.{b}.{rest}")
        for b, ctx in self.ep.items():
            for leaf in EXPERT_LEAVES:
                got = expert_rows.get((b, "experts." + leaf), 0)
                if got != ctx.n_local:
                    missing.append(f"layers.{b}.experts.{leaf} ({got}/{ctx.n_local} of this rank's experts)")
        head = self.head_weight_name()
        for need in {"tok_embeddings", head}:
            if need not in vocab_local:
                missing.append(need)
        if missing:
            raise KeyError(f"rank {rank}: {len(missing)} tensors missing from the checkpoint, e.g. {missing[:5]}")
        self._set_vocab(vocab_local["tok_embeddings"], vocab_local[head])
        self._drop_frozen()
        self._lora_to_device()
        return self

    def _install_experts(self, b, local):
        """This rank's experts of MoE block b as the RoutedExperts module's own parameters (on the
        device, rows lo .. lo + n_local of the full stack); `local` None: zeros, filled by the loader."""
        ex = self.module.layers[b].experts
        for leaf in EXPERT_LEAVES:
            p = getattr(ex, leaf)
            shape = (self.ep[b].n_local,) + tuple(p.shape[1:])
            t = torch.zeros(shape, dtype=p.dtype, device=self.device) if local is None else \
                local[leaf].to(self.device).clone()
            setattr(ex, leaf, torch.nn.Parameter(t, requires_grad=False))
        ex.ep = self.ep[b]
        if ex.has_lora():
            self._install_expert_lora(b, ex, local)

    def _install_expert_lora(self, b, ex, local):
        """This rank's experts' LoRA (rows lo .. lo + n_local), trained here only. From a real module: its
        rows. From `meta`: A drawn per (seed, block, expert) -- the same values whatever the GPU count --
        B zeros."""
        from ..nemochonk.model import EXPERT_LORA

        ctx = self.ep[b]
        lo, n = ctx.lo, ctx.n_local
        full = {leaf: getattr(ex, leaf) for leaf in EXPERT_LORA}
        if not full["lora_A1"].is_meta:
            new = {leaf: full[leaf].data[lo:lo + n].to(self.device).clone() for leaf in EXPERT_LORA}
        else:
            seed = getattr(ex, "lora_seed", 0)
            new = {leaf: torch.zeros((n,) + tuple(full[leaf].shape[1:]), dtype=torch.float32, device=self.device)
                   for leaf in EXPERT_LORA}
            for i in range(n):
                g = torch.Generator().manual_seed(seed * 1_000_003 + b * 1009 + lo + i)
                for leaf in ("lora_A1", "lora_A2"):
                    r, fan_in = full[leaf].shape[1:]
                    a = (torch.rand(r, fan_in, generator=g) * 2 - 1) * fan_in ** -0.5
                    new[leaf][i].copy_(a)
        for leaf, t in new.items():
            setattr(ex, leaf, torch.nn.Parameter(t))

    def expert_bytes(self):
        return sum(getattr(self.module.layers[b].experts, leaf).numel()
                   for b in self.ep for leaf in EXPERT_LEAVES)

    def _drop_frozen(self):
        """Frozen block tensors live in the shards only: the module keeps `meta` placeholders
        (except this rank's routed experts under expert parallelism, which it keeps for good)."""
        for b, block in enumerate(self.module.layers):
            for mod in block.modules():
                if getattr(mod, "ep", None) is not None:
                    continue
                for leaf, p in list(mod._parameters.items()):
                    if p is not None and not p.requires_grad and not p.is_meta:
                        mod._parameters[leaf] = torch.nn.Parameter(
                            torch.empty(p.shape, dtype=p.dtype, device="meta"), requires_grad=False)
        self.module.tok_embeddings = None
        if self.module.output is not None:
            self.module.output = None

    def _lora_to_device(self):
        for p in self.lora_parameters():
            p.data = p.data.to(self.device)

    # ---------------------------------------------------------------- params
    def lora_named_parameters(self):
        """The replicated adapters (every rank runs them: gradients summed over ranks)."""
        return [(n, p) for n, p in self.module.named_parameters() if p.requires_grad and ".experts.lora_" not in n]

    def local_lora_named_parameters(self):
        """This rank's experts' LoRA (expert parallelism: trained by their owner only)."""
        return [(n, p) for n, p in self.module.named_parameters() if p.requires_grad and ".experts.lora_" in n]

    @torch.no_grad()
    def full_expert_lora(self):
        """Every expert's LoRA, gathered from the owners (collective: every rank calls it), on the CPU."""
        out = {}
        for n, p in self.local_lora_named_parameters():
            b = int(n.split(".")[1])
            ctx = self.ep[b]
            pad = p.new_zeros((ctx.per,) + tuple(p.shape[1:]))
            pad[:p.shape[0]] = p
            if self.world > 1:
                full = p.new_empty((ctx.per * self.world,) + tuple(p.shape[1:]))
                dist.all_gather_into_tensor(full, pad)
            else:
                full = pad
            out[n] = full[:self.cfg.n_experts].cpu()
        return out

    @torch.no_grad()
    def load_expert_lora(self, full):
        """This rank's rows of full expert-LoRA tensors (resume)."""
        for n, p in self.local_lora_named_parameters():
            ctx = self.ep[int(n.split(".")[1])]
            p.copy_(full[n][ctx.lo:ctx.lo + ctx.n_local].to(p.dtype))

    # ---------------------------------------------------------------- merge-aware experts
    @torch.no_grad()
    def enable_merge_aware(self):
        """Train the experts as they will be merged: their packed weights on the GPU become MXFP4(W + scale B A)
        (W's block scales, nearest: merge_lora.py's default), rewritten by requant_experts() whenever the LoRA
        changes. W's codes stay in CPU RAM (1/world of the experts per rank: ~45 GB over the ranks for the 95B),
        so the GPU holds one copy and the forward costs nothing extra."""
        self.expert_base = {}
        for b in self.ep:
            ex = self.module.layers[b].experts
            if not ex.has_lora():
                raise ValueError("merge-aware experts need the experts LoRA group")
            self.expert_base[b] = tuple(getattr(ex, n).detach().to("cpu", copy=True) for n in ("w1_packed", "w2_packed"))
            ex.merge_aware = True
        return self.requant_experts()

    @torch.no_grad()
    def requant_experts(self, chunk=4):
        """MXFP4(W + LoRA) into this rank's packed experts. Returns the fraction of this rank's expert values
        that now differ from the released weights (tensor on the device)."""
        from .quant import add_and_requant_mxfp4

        changed, total = torch.zeros((), dtype=torch.int64, device=self.device), 0
        for b, bases in self.expert_base.items():
            ex = self.module.layers[b].experts
            for base, packed, scale, A, B in ((bases[0], ex.w1_packed, ex.w1_scale, ex.lora_A1, ex.lora_B1),
                                              (bases[1], ex.w2_packed, ex.w2_scale, ex.lora_A2, ex.lora_B2)):
                for i in range(0, base.shape[0], chunk):
                    delta = torch.bmm(B[i:i + chunk].float(), A[i:i + chunk].float()) * ex.lora_scale
                    new, n = add_and_requant_mxfp4(base[i:i + chunk].to(self.device), scale[i:i + chunk], delta)
                    packed[i:i + chunk].copy_(new)
                    changed += n
                total += base.numel() * 2
        return changed.float() / max(1, total)

    def lora_parameters(self):
        return [p for _, p in self.lora_named_parameters()]

    def shard_bytes(self):
        return self.expert_bytes() + sum(s.local.numel() for s in self.shards) + sum(
            v.weight.numel() * v.weight.element_size() for v in (self.embed, self.head))

    # ---------------------------------------------------------------- running
    def run_block(self, i, streams, nxt):
        if self.prefetch is not None:
            params = self.prefetch.acquire(i, nxt)
        else:
            full, _ = self.shards[i].gather()
            params = self.shards[i].views(full)
        pos, cu, doc = self.ctx
        return functional_call(self.module.layers[i], params, (streams, pos, cu, doc), strict=False)

    def stash(self, t, i=None):
        keep = i is not None and i >= len(self.shards) - self.offload_keep  # needed first by the backward
        return self.offload.pack(t) if self.offload is not None and not keep else t

    def unstash(self, packed):
        return self.offload.unpack(packed) if self.offload is not None else packed

    def rng_state(self):
        if not (self.dropout and self.module.training):
            return None
        cuda = torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None
        return torch.get_rng_state(), cuda

    def restore_rng(self, state):
        dev = [self.device] if self.device.type == "cuda" else []
        fork = torch.random.fork_rng(devices=dev, enabled=state is not None)
        outer = self

        class _Ctx:
            def __enter__(self):
                fork.__enter__()
                if state is not None:
                    torch.set_rng_state(state[0])
                    if state[1] is not None:
                        torch.cuda.set_rng_state(state[1], outer.device)

            def __exit__(self, *a):
                return fork.__exit__(*a)

        return _Ctx()

    def hidden(self, tokens, pos):
        """tokens, pos [T] -> final normed hidden [T, D]. With autograd on, gradients reach the
        LoRA adapters through `_Block`'s recomputing backward."""
        cu = doc_starts_from_positions(pos)
        doc = torch.cumsum((pos == 0).int(), 0) - 1
        self.ctx = (pos, cu, doc)
        x = self.embed.embed(tokens)
        streams = x.unsqueeze(1).expand(-1, self.cfg.n_streams, -1).contiguous()
        grad = torch.is_grad_enabled()
        for i in range(len(self.shards)):
            if grad:
                streams = _Block.apply(streams, self.trigger, self, i)
            else:
                streams = self.run_block(i, streams, nxt=i + 1)
        m = self.module
        return m.norm(m.wide_residual_readout.read(streams))

    def loss_sum(self, tokens, pos, labels):
        """(sum of this rank's token losses, its trained-token count). Collective."""
        h = self.hidden(tokens, pos)
        return self.head.loss_sum(h, labels)

    def end_step(self):
        self.ctx = None
        if self.offload is not None:
            self.offload.end_step()


def materialize_lora(module, seed: int):
    """LoRA adapters of a `meta`-built model as real fp32 tensors on the CPU, the same on every
    rank (A: kaiming-uniform from `seed`, in name order; B: zeros)."""
    g = torch.Generator().manual_seed(seed)
    for name, mod in module.named_modules():
        if getattr(mod, "lora_A", None) is None:
            continue
        r, n_in = mod.lora_A.shape
        bound = 1 / math.sqrt(n_in)  # kaiming_uniform_(a=sqrt(5)) on [r, in]
        a = (torch.rand(r, n_in, generator=g) * 2 - 1) * bound
        mod.lora_A = torch.nn.Parameter(a)
        mod.lora_B = torch.nn.Parameter(torch.zeros(mod.lora_B.shape))
    for mod in module.modules():  # routed experts' LoRA: drawn per expert when sharded (_install_expert_lora)
        if getattr(mod, "lora_A1", None) is not None:
            mod.lora_seed = seed
    return module


def reference_loss_sum(module, tokens, pos, labels):
    """Unsharded loss (tests): the plain model, full fp32 logits."""
    h = module.hidden(tokens, pos)
    z = F.linear(h.float(), module.head_weight().float())
    valid = labels != -100
    lse = torch.logsumexp(z, -1)
    tgt = z.gather(1, labels.clamp_min(0)[:, None]).squeeze(1)
    return torch.where(valid, lse - tgt, torch.zeros_like(lse)).sum()
