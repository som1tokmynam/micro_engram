"""Vocab-parallel embedding / lm_head for Axolotl FSDP2 (handoff item 4).

Problem: Axolotl's FSDP2 loop wraps the decoder layers, then ``fully_shard(model)``; everything
else (``embed_tokens``, ``lm_head``, the final norm) lands in the ROOT unit, which stays gathered
for the whole forward and backward. For Llama 3.3 70B that is 2 x 128,256 x 8,192 bf16 = 4.2 GB
whole on every GPU at the memory peak.

Here:
1. ``fully_shard`` is wrapped (``install_fully_shard_hook``): right before the root is sharded,
   the untied, frozen ``embed_tokens`` and ``lm_head`` become FSDP units of their own
   (``reshard_after_forward=True``). FSDP2 shards a parameter by rows (``Shard(0)``: rank r holds
   rows [r * ceil(V / world), ...)), which IS the vocab-parallel layout, and the usual loading
   (incl. Axolotl's staged 4-bit distribution) fills them like any other parameter.
   - The embedding unit is gathered only around its own forward (start of the step, when
     activations are small), then freed.
   - The lm_head unit is never called, so never gathered:
2. the CausalLM ``forward`` is wrapped (``patch_causal_lm``): a training forward with labels runs
   the base model to its last hidden state and computes the loss with micro_engram's
   vocab-parallel cross-entropy (``micro_engram.train.head._VocabParallelCE``): chunks of tokens,
   hidden states all-gathered, logits only against this GPU's rows, max / sum-exp / target logit
   combined with small all_reduces, hidden-state gradients reduce-scattered back. Full logits
   and the full head never exist on any GPU. The local row shard is copied to the GPU once
   (frozen; with ``offload_params`` FSDP keeps shards on the CPU).

Same loss as the model's (shifted labels per row, ``-100`` ignored, optional final logit
softcap, ``sum / num_items_in_batch`` or mean). Ranks with different token counts are padded to
the same count (every rank must run the same chunks, or the collectives deadlock). Anything else
(eval, generation, logits requested, tied or trainable lm_head, non-1-D mesh, no FSDP) runs the
model's own forward.
"""
from __future__ import annotations

import logging
import weakref

import torch
import torch.distributed as dist

LOG = logging.getLogger("micro_engram.axolotl_port")
IGNORE = -100

_TARGETS = weakref.WeakSet()  # modules to make FSDP units of their own
_ROLE = weakref.WeakKeyDictionary()  # module -> "embed" | "head"
_STATE = {"hook": False, "logged": False}
CHUNK_TOKENS = 2048  # tokens per rank per loss chunk (tests lower it to exercise several chunks)


# ----------------------------------------------------------------------------- 1. FSDP units
def register_head_units(model):
    """Mark ``model``'s input embedding and output head (when untied) to become FSDP units of
    their own. Call before FSDP wrapping. Returns the marked attribute names."""
    try:
        emb = model.get_input_embeddings()
        head = model.get_output_embeddings()
    except Exception:  # noqa: BLE001
        return []
    if emb is None or head is None or getattr(head, "weight", None) is None:
        return []
    cfg = getattr(model, "config", None)
    cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    # identity + config, not data_ptr(): staged loading leaves non-zero ranks on meta (pointer 0)
    if head.weight is emb.weight or getattr(cfg, "tie_word_embeddings", False):
        LOG.warning("[qlora_port] vocab-parallel head: embeddings are tied, not supported; skipped")
        return []
    _TARGETS.add(emb)
    _TARGETS.add(head)
    _ROLE[emb] = "embed"
    _ROLE[head] = "head"
    return ["embed_tokens", "lm_head"]


def _frozen(module):
    return all(not p.requires_grad for p in module.parameters(recurse=False))


def install_fully_shard_hook():
    """Wrap ``torch.distributed.fsdp.fully_shard`` (idempotent): sharding a module that contains
    registered targets first shards each target as its own unit, with the same mesh /
    mixed-precision / offload settings and ``reshard_after_forward=True``. The embedding may be
    trainable (its unit then also shards its gradient and optimizer state); so may lm_head (its
    gradient comes from the vocab-parallel loss, see _commit_head_grad)."""
    import torch.distributed.fsdp as fsdp_mod

    orig = fsdp_mod.fully_shard
    if getattr(orig, "_me_vocab_parallel", False):
        return False

    def fully_shard(module, *args, **kwargs):
        from torch.distributed.fsdp import FSDPModule

        if isinstance(module, torch.nn.Module) and len(_TARGETS):
            inside = {id(m) for m in module.modules()}
            for t in list(_TARGETS):
                if id(t) in inside and t is not module and not isinstance(t, FSDPModule):
                    orig(t, **{**kwargs, "reshard_after_forward": True})
                    LOG.warning("[qlora_port] vocab-parallel head: %s is an FSDP unit of its own",
                                type(t).__name__)
        return orig(module, *args, **kwargs)

    fully_shard._me_vocab_parallel = True
    fully_shard._me_original = orig
    fsdp_mod.fully_shard = fully_shard
    _STATE["hook"] = True
    return True


# ----------------------------------------------------------------------------- 2. the loss
class _LocalShard:
    """The attributes micro_engram.train.head._VocabParallelCE reads, for an FSDP row shard."""

    def __init__(self, weight, start, V, rank, world, group, softcap, chunk_tokens=2048,
                 chunk_bytes=256 << 20):
        self.weight = weight
        self.V, self.d = V, int(weight.shape[1])
        self.rank, self.world, self.group = rank, world, group
        self.start, self.rows = start, int(weight.shape[0])
        self.per = -(-V // world)
        self.softcap = softcap
        # from `per`, identical on every rank (an uneven last shard must not change the chunks)
        fit = max(64, chunk_bytes // max(1, world * self.per * 4))
        self.chunk = max(1, min(chunk_tokens, fit))


def _applicable(head):
    """(weight, world) when ``head`` is an FSDP unit with a 1-D Shard(0) DTensor weight covering all
    ranks (the vocab-parallel layout), else None. No copies, no collectives."""
    w = getattr(head, "weight", None)
    if w is None or not hasattr(w, "to_local") or not dist.is_initialized():
        return None
    mesh = getattr(w, "device_mesh", None)
    placements = getattr(w, "placements", ())
    world = dist.get_world_size()
    if (mesh is None or mesh.ndim != 1 or len(placements) != 1 or not placements[0].is_shard(0)
            or mesh.size() != world or mesh.mesh.tolist() != list(range(world))):
        return None
    if w.to_local().shape[0] == 0:
        return None
    return w, world


def _shard_for(head, device, softcap, compute_dtype=None):
    """The vocab-parallel shard of ``head``; None when not applicable. A frozen head's rows are
    copied to the GPU once and cached; a trainable head's rows change every step, so they are
    copied (in ``compute_dtype``) on every call."""
    from micro_engram.rows import _group

    a = _applicable(head)
    if a is None:
        return None
    w, world = a
    trainable = w.requires_grad
    cached = getattr(head, "_me_vp_shard", None)
    if cached is not None and not trainable and cached.weight.device == device:
        cached.softcap = softcap
        return cached
    local = w.to_local().detach()
    dtype = compute_dtype if (trainable and compute_dtype is not None) else local.dtype
    weight = local.to(device=device, dtype=dtype, copy=True)
    if cached is not None:
        cached.weight, cached.softcap = weight, softcap
        return cached
    rank = dist.get_rank()
    V = int(w.shape[0])
    per = -(-V // world)
    start = min(rank * per, V)
    shard = _LocalShard(weight, start, V, rank, world, _group(world), softcap, chunk_tokens=CHUNK_TOKENS)
    head._me_vp_shard = shard
    return shard


def _commit_head_grad(head, shard):
    """Hook body: add the accumulated row gradient (``shard.dW``, complete over every GPU's tokens)
    to the head's sharded weight gradient, divided by world size like FSDP's averaged gradients
    of every other parameter. On the shard's own device (the CPU under offload_params)."""
    from torch.distributed.tensor import DTensor

    p = head.weight
    # On the parameter's own device: the CPU under offload_params. Built like FSDP2 builds its
    # gradients (DTensor(local, spec)): DTensor.from_local would move a CPU tensor to the mesh's
    # device type (CUDA), and a .grad must be on the parameter's device.
    g = shard.dW.div_(shard.world).to(device=p.device, dtype=p.dtype)
    shard.dW = None
    spec = getattr(p, "_spec", None)
    if spec is not None:
        dt = DTensor(g, spec, requires_grad=False)
    else:
        dt = DTensor.from_local(g, p.device_mesh, p.placements, run_check=False, shape=p.shape, stride=p.stride())
    if p.grad is None:
        p.grad = dt
    else:
        p.grad.add_(dt)


def vocab_parallel_loss_sum(head, hidden, labels, softcap=None):
    """(sum of this GPU's token losses, its trained-token count) with labels shifted inside each
    row, or None when the vocab-parallel path doesn't apply. Collective: every rank must call it.
    A trainable head also gets its gradient (see _commit_head_grad)."""
    from micro_engram.train.head import _VocabParallelCE

    shard = _shard_for(head, hidden.device, softcap, compute_dtype=hidden.dtype)
    if shard is None:
        return None
    B, S, H = hidden.shape
    shifted = torch.full_like(labels, IGNORE)
    shifted[:, :-1] = labels[:, 1:]
    h = hidden.reshape(B * S, H)
    t = shifted.reshape(B * S).to(hidden.device)
    n = torch.tensor([h.shape[0]], device=hidden.device)
    dist.all_reduce(n, op=dist.ReduceOp.MAX, group=shard.group)
    pad = int(n.item()) - h.shape[0]
    if pad:  # same number of tokens (so chunks and collectives) on every rank
        h = torch.cat([h, h.new_zeros(pad, H)])
        t = torch.cat([t, t.new_full((pad,), IGNORE)])
    trainable = head.weight.requires_grad
    if trainable:
        if not h.requires_grad:
            raise RuntimeError("vocab-parallel loss: a trainable lm_head needs hidden states that require grad")
        shard.dW = torch.zeros(shard.rows, shard.d, dtype=torch.float32, device=hidden.device)
    total = _VocabParallelCE.apply(h, t, shard)
    if trainable:
        # fires once the CE backward has produced h's gradient, i.e. after dW is complete
        h.register_hook(lambda grad: _commit_head_grad(head, shard))
    if not _STATE["logged"]:
        _STATE["logged"] = True
        LOG.warning("[qlora_port] vocab-parallel loss active: %d of %d vocab rows on this GPU, chunks of %d "
                    "tokens%s", shard.rows, shard.V, shard.chunk, " (lm_head trainable)" if trainable else "")
    return total, (t != IGNORE).sum()


_MODEL_KEYS = ("input_ids", "attention_mask", "position_ids", "past_key_values", "inputs_embeds",
               "use_cache", "cache_position")


def patch_causal_lm(model):
    """Wrap the forward of ``model``'s CausalLM class (the module owning the output head) so a
    training forward with labels uses the vocab-parallel loss (idempotent). Returns the class
    name or None."""
    target = None
    for mod in model.modules():
        if getattr(mod, "get_output_embeddings", None) is not None and hasattr(mod, "base_model_prefix"):
            try:
                if mod.get_output_embeddings() is not None:
                    target = mod
                    break
            except Exception:  # noqa: BLE001
                continue
    if target is None:
        return None
    cls = type(target)
    if getattr(cls.forward, "_me_vocab_parallel", False):
        return cls.__name__
    orig = cls.forward

    def forward(self, *args, **kwargs):
        labels = kwargs.get("labels")
        head = self.get_output_embeddings()
        if (args or labels is None or not self.training or kwargs.get("logits_to_keep")
                or kwargs.get("past_key_values") is not None or kwargs.get("output_attentions")
                or kwargs.get("output_hidden_states") or head is None
                or _applicable(head) is None):
            return orig(self, *args, **kwargs)
        from transformers.modeling_outputs import CausalLMOutputWithPast

        base = getattr(self, self.base_model_prefix)
        rest = {k: v for k, v in kwargs.items()
                if k not in _MODEL_KEYS + ("labels", "num_items_in_batch", "return_dict", "logits_to_keep")}
        model_kw = {k: kwargs[k] for k in _MODEL_KEYS if k in kwargs}
        out = base(**model_kw, return_dict=True, **rest)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        cfg = getattr(self.config, "get_text_config", lambda: self.config)()
        softcap = getattr(cfg, "final_logit_softcapping", None)
        res = vocab_parallel_loss_sum(head, hidden, labels.to(hidden.device), softcap)
        total, count = res
        num_items = kwargs.get("num_items_in_batch")
        loss = total / torch.as_tensor(num_items, device=total.device) if num_items is not None else total / count
        return CausalLMOutputWithPast(loss=loss, logits=None, past_key_values=None)

    forward._me_vocab_parallel = True
    forward._me_original = orig
    cls.forward = forward
    return cls.__name__
