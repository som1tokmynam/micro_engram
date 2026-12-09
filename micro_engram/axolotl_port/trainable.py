"""Train selected BASE parameters next to the LoRA: Ricursive's ``value_res_lambda`` (80 scalars, the
blend of the frozen token embeddings into every layer's values) and/or the input embeddings.

- ``unfreeze_base_params``: after PEFT froze the base (``post_lora_load``), before FSDP wrapping.
  ``value_res_lambda`` takes the LoRA weights' dtype: FSDP2 refuses a unit whose trainable
  parameters mix dtypes, and the decoder layer holding it also holds LoRA. The embedding weight
  goes to fp32 (embedding-sized updates vanish in bf16); with ``qlora_port_vocab_parallel_head``
  it is an FSDP unit of its own, so each GPU keeps 1/world of the fp32 table, gradient and Adam
  state.
- PEFT's adapter checkpoint only holds adapter weights, so ``BaseParamsCallback`` saves each rank's
  local shard of these parameters into every checkpoint folder (and the output folder at the end),
  and loads them back when training resumes. The optimizer state is Axolotl's (normal checkpoint).
- ``apply_base_params(saved_folder, merged_model_folder)`` writes the trained values into a merged
  model's safetensors (``python -m micro_engram.axolotl_port.trainable <saved> <merged>``).

Learning rates: the embeddings and lm_head use Axolotl's ``embedding_lr`` (its group takes every
parameter named ``embed_tokens`` or ``lm_head``); ``value_res_lambda`` an ``lr_groups`` entry (``modules: [value_res_lambda]``). Weight decay
on value_res_lambda would pull every blend toward 50/50: keep ``weight_decay: 0``.
"""
from __future__ import annotations

import json
import logging
import os

import torch
import torch.distributed as dist

LOG = logging.getLogger("micro_engram.axolotl_port")
FILE = "micro_engram_base_params"
_PREFIXES = ("base_model.model.", "_checkpoint_wrapped_module.", "_fsdp_wrapped_module.", "_orig_mod.")


def clean_name(name):
    """The parameter's name in the base checkpoint (no PEFT / FSDP / checkpoint wrapper parts)."""
    for p in _PREFIXES:
        name = name.replace(p, "")
    return name


def _lora_dtype(model):
    for n, p in model.named_parameters():
        if "lora_" in n and p.requires_grad and p.is_floating_point():
            return p.dtype
    return torch.float32


def unfreeze_base_params(model, value_res=True, embeddings=True, lm_head=False):
    """Make the chosen base parameters trainable (see module doc). Returns their clean names."""
    names = []
    lora_dtype = _lora_dtype(model)
    if value_res:
        for n, p in model.named_parameters():
            if n.endswith("value_res_lambda"):
                p.data = p.data.to(lora_dtype)
                p.requires_grad_(True)
                names.append(clean_name(n))
    if embeddings:
        emb = model.get_input_embeddings()
        w = getattr(emb, "weight", None)
        if w is not None:
            w.data = w.data.float()
            w.requires_grad_(True)
            for n, p in model.named_parameters():
                if p is w:
                    names.append(clean_name(n))
    if lm_head:
        # with the vocab-parallel head its gradient comes from the vocab-parallel loss; without it
        # the model's own loss trains it through autograd (root FSDP unit)
        head = model.get_output_embeddings()
        w = getattr(head, "weight", None)
        if w is not None:
            w.data = w.data.float()
            w.requires_grad_(True)
            for n, p in model.named_parameters():
                if p is w:
                    names.append(clean_name(n))
    model._me_trainable_base = set(names)
    return names


def _targets(model):
    keep = getattr(model, "_me_trainable_base", None)
    if keep is None:
        inner = getattr(getattr(model, "base_model", None), "model", None)
        keep = getattr(inner, "_me_trainable_base", set())
    out = {}
    for n, p in model.named_parameters():
        c = clean_name(n)
        if c in keep:
            out[c] = p
    return out


def _local(p):
    return p.to_local() if hasattr(p, "to_local") else p


def _rank_world():
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def save_base_params(model, folder):
    """Each rank writes its local shards (+ where they start) to <folder>/<FILE>.rank<r>.*; no
    collective, so it also works with params offloaded to the CPU."""
    from safetensors.torch import save_file

    rank, world = _rank_world()
    params = _targets(model)
    if not params:
        return 0
    os.makedirs(folder, exist_ok=True)
    tensors, meta = {}, {}
    for name, p in params.items():
        t = _local(p).detach()
        rows = int(p.shape[0]) if p.dim() else 1
        per = -(-rows // world)
        meta[name] = {"start": min(rank * per, rows), "global_shape": list(p.shape)}
        if t.numel():
            tensors[name] = t.float().contiguous().cpu()
    save_file(tensors, os.path.join(folder, f"{FILE}.rank{rank}.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(folder, f"{FILE}.rank{rank}.json"), "w") as f:
        json.dump({"world": world, "params": meta}, f)
    return len(params)


def read_full(folder):
    """{clean name: full fp32 tensor} assembled from every rank's file in <folder>."""
    from safetensors.torch import load_file

    files = sorted(f for f in os.listdir(folder) if f.startswith(FILE + ".rank") and f.endswith(".json"))
    if not files:
        return {}
    full = {}
    for jf in files:
        with open(os.path.join(folder, jf)) as f:
            info = json.load(f)
        tens = load_file(os.path.join(folder, jf[:-5] + ".safetensors"))
        for name, m in info["params"].items():
            if name not in full:
                full[name] = torch.zeros(m["global_shape"], dtype=torch.float32)
            if name in tens:
                t = tens[name]
                if full[name].dim() == 0:
                    full[name].copy_(t.reshape(()))
                else:
                    full[name][m["start"]:m["start"] + t.shape[0]] = t
    return full


def load_base_params(model, folder):
    """Copy the saved values into this rank's shards (sharded or not). Returns how many."""
    full = read_full(folder)
    if not full:
        return 0
    rank, world = _rank_world()
    n = 0
    with torch.no_grad():
        for name, p in _targets(model).items():
            if name not in full:
                continue
            loc = _local(p)
            src = full[name]
            if hasattr(p, "to_local") and p.dim():
                per = -(-int(p.shape[0]) // world)
                start = min(rank * per, int(p.shape[0]))
                src = src[start:start + loc.shape[0]]
            loc.copy_(src.to(device=loc.device, dtype=loc.dtype).reshape(loc.shape))
            n += 1
    return n


def apply_base_params(saved_folder, merged_folder):
    """Write the trained values into a merged model's safetensors (rewrites only the shards that
    hold them, keeping each tensor's dtype). Returns the names written."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    full = read_full(saved_folder)
    if not full:
        raise SystemExit(f"no {FILE}.rank*.json in {saved_folder}")
    idx_path = os.path.join(merged_folder, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path) as f:
            weight_map = json.load(f)["weight_map"]
    else:
        weight_map = {k: "model.safetensors" for k in full}
    by_file = {}
    for name in full:
        if name not in weight_map:
            raise SystemExit(f"{name} not found in {merged_folder}")
        by_file.setdefault(weight_map[name], []).append(name)
    written = []
    for fname, names in by_file.items():
        path = os.path.join(merged_folder, fname)
        with safe_open(path, "pt") as s:
            meta = s.metadata() or {"format": "pt"}
            tensors = {k: s.get_tensor(k) for k in s.keys()}
        for name in names:
            old = tensors[name]
            tensors[name] = full[name].to(old.dtype).reshape(old.shape)
            written.append(name)
        save_file(tensors, path + ".tmp", metadata=meta)
        os.replace(path + ".tmp", path)
    return written


def callback(model_getter, callback_base):
    """TrainerCallback: save the trained base params with every checkpoint and at the end; load
    them back when training resumes from a checkpoint."""

    class BaseParamsCallback(callback_base):
        def on_train_begin(self, args, state, control, **kw):
            if state.global_step > 0:
                folder = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
                n = load_base_params(model_getter(), folder) if os.path.isdir(folder) else 0
                LOG.warning("[qlora_port] trainable base params: %s from %s",
                            f"{n} restored" if n else "NOTHING restored (no saved values)", folder)

        def on_save(self, args, state, control, **kw):
            save_base_params(model_getter(), os.path.join(args.output_dir, f"checkpoint-{state.global_step}"))

        def on_train_end(self, args, state, control, **kw):
            n = save_base_params(model_getter(), args.output_dir)
            if n and _rank_world()[0] == 0:
                LOG.warning("[qlora_port] trainable base params saved to %s; after merging the LoRA run: "
                            "python -m micro_engram.axolotl_port.trainable %s <merged model folder>",
                            args.output_dir, args.output_dir)

    return BaseParamsCallback()


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        raise SystemExit("usage: python -m micro_engram.axolotl_port.trainable <saved folder> <merged model folder>")
    done = apply_base_params(sys.argv[1], sys.argv[2])
    print(f"wrote {len(done)} tensors: {', '.join(done[:5])}{' ...' if len(done) > 5 else ''}")
