"""LoRA for micro_engram.train: a real adapter next to the engram (no PEFT, no placeholder).

Each targeted projection of the decoder layers (q/k/v/o/gate/up/down by default; Gemma 4's global
layers with K = V have no v_proj) is replaced by LoRALinear: the frozen base projection (NF4 or
bf16, untouched) plus lora_A [r, in] (Kaiming-uniform, like PEFT) and lora_B [out, r] (zeros), fp32
master weights. Each projection's A / B pair is an FSDP2 unit of its own inside its decoder layer
(one dtype per unit: fp32 here, bf16 / NF4 for the layer); compute runs in bf16 through the
mixed-precision policy, like the rest of the layer.

    y = base(x) + scale * B(A(dropout(x)))        scale = alpha / r, or alpha / sqrt(r) with rsLoRA

`trainable = False` keeps the adapter's effect but computes it without autograd (no gradient, no
reduce-scatter for it): the engram-only phases of train_phases. The parameters' requires_grad never
changes (FSDP2 fixes it when it wraps), so freezing is this flag, not requires_grad.

save_adapter writes a PEFT-format adapter (adapter_model.safetensors + adapter_config.json, keys
base_model.model.<module>.lora_A.weight / lora_B.weight): merge_lora.py and PEFT read it as they
read Axolotl's.
"""
import json
import math
import os
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"


class LoRAAdapter(nn.Module):
    """lora_A / lora_B of one projection. Its own FSDP unit (model.shard_model): FSDP2 (torch < 2.9)
    wants one dtype per unit, and these are fp32 next to a bf16 / NF4 base."""

    def __init__(self, in_features, out_features, r, device):
        super().__init__()
        self.lora_A = nn.Parameter(torch.empty(r, in_features, dtype=torch.float32, device=device))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r, dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))  # PEFT's default init

    def forward(self, h, scale):
        return F.linear(F.linear(h, self.lora_A.to(h.dtype)), self.lora_B.to(h.dtype)) * scale


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Module, r: int, alpha: float, dropout: float = 0.0, rslora: bool = False):
        super().__init__()
        self.base = base
        self.in_features, self.out_features = base.in_features, base.out_features
        self.r = r
        self.scale = alpha / math.sqrt(r) if rslora else alpha / r
        self.dropout = dropout
        dev = next((t.device for t in base.parameters() if not t.is_meta), torch.device("cpu"))
        self.adapter = LoRAAdapter(self.in_features, self.out_features, r, dev)
        self.trainable = True

    @property
    def lora_A(self):
        return self.adapter.lora_A

    @property
    def lora_B(self):
        return self.adapter.lora_B

    def forward(self, x):
        y = self.base(x)
        if self.trainable:
            return y + self._delta(x)
        with torch.no_grad():
            d = self._delta(x)
        return y + d

    def _delta(self, x):
        h = F.dropout(x, self.dropout, self.training) if self.dropout else x
        return self.adapter(h, self.scale)

    def extra_repr(self):
        return f"r={self.r}, scale={self.scale:.4g}"


def _matches(name, targets, prefix=""):
    """targets: a list of module names (q_proj...) or one regex, matched against the module's name in
    the whole model (Axolotl's style: model.language_model.layers.N...) or relative to the text model."""
    if isinstance(targets, str):
        return re.fullmatch(targets, prefix + name) is not None or re.fullmatch(targets, name) is not None
    return name.rsplit(".", 1)[-1] in targets


def inject_lora(text, cfg, prefix=""):
    """Wrap the targeted linears of text.layers in LoRALinear. Returns {name relative to text: wrapper}.
    Engram modules (.micro_engram.) are never wrapped."""
    targets = cfg.lora_target_modules or list(DEFAULT_TARGETS)
    found = []
    for name, mod in text.named_modules():
        if ".micro_engram" in name or not name.startswith("layers."):
            continue
        if not hasattr(mod, "in_features") or isinstance(mod, LoRALinear) or not _matches(name, targets, prefix):
            continue
        found.append(name)
    if not found:
        raise ValueError(f"lora_target_modules {targets!r} matched no linear layer of the decoder layers")
    out = {}
    for name in found:
        parent_name, child = name.rsplit(".", 1)
        parent = text.get_submodule(parent_name)
        w = LoRALinear(getattr(parent, child), cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout or 0.0,
                       bool(cfg.peft_use_rslora))
        setattr(parent, child, w)
        out[name] = w
    return out


def set_trainable(wrappers, on):
    for w in wrappers.values():
        w.trainable = on


def lora_params(wrappers):
    """[(name relative to text, parameter)] in a fixed order (A then B per module)."""
    return [(f"{n}.{k}", getattr(w, k)) for n, w in wrappers.items() for k in ("lora_A", "lora_B")]


def _full(t):
    """The whole tensor of an FSDP2 shard (collective). With offload_params the shard is on the CPU
    while NCCL only moves GPU tensors: it goes through the GPU."""
    if not hasattr(t, "full_tensor"):
        return t
    loc = t.to_local()
    if loc.device.type != t.device_mesh.device_type:
        from torch.distributed.tensor import DTensor

        t = DTensor.from_local(loc.to(t.device_mesh.device_type), t.device_mesh, t.placements, run_check=False,
                               shape=t.shape, stride=t.stride())
    return t.full_tensor()


def clip_sharded_(params, max_norm, device):
    """clip_grad_norm_ for FSDP2-sharded parameters (dim-0 shards, each value on one GPU): the norm from
    the local shards' squares summed over GPUs (only that number moves, on `device`), so it also works
    when offload_params keeps the shards on the CPU. Returns the total norm."""
    import torch.distributed as dist

    grads = [p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad for p in params if p.grad is not None]
    n2 = torch.zeros((), dtype=torch.float32, device=device)
    for g in grads:
        n2 += g.float().pow(2).sum().to(device)
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(n2)
    norm = float(n2.sqrt())
    if max_norm and norm > max_norm:
        coef = max_norm / (norm + 1e-6)
        for g in grads:
            g.mul_(coef)
    return norm


def save_adapter(wrappers, folder, text_prefix, cfg, rank):
    """PEFT-format adapter in `folder`. Collective (every rank gathers each sharded tensor once);
    rank 0 writes. One tensor at a time on the GPU, so the peak stays one LoRA matrix."""
    from safetensors.torch import save_file

    sd = {}
    for name, p in lora_params(wrappers):
        full = _full(p.detach()).to("cpu", torch.float32)
        if rank == 0:
            mod, which = name.rsplit(".", 1)
            sd[f"base_model.model.{text_prefix}{mod}.{which}.weight"] = full.contiguous()
        del full
    if rank != 0:
        return
    os.makedirs(folder, exist_ok=True)
    save_file(sd, os.path.join(folder, ADAPTER_WEIGHTS), metadata={"format": "pt"})
    targets = cfg.lora_target_modules or list(DEFAULT_TARGETS)
    conf = {
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": cfg.base_model,
        "r": cfg.lora_r, "lora_alpha": cfg.lora_alpha, "lora_dropout": cfg.lora_dropout or 0.0,
        "use_rslora": bool(cfg.peft_use_rslora), "bias": "none", "fan_in_fan_out": False,
        "target_modules": targets, "inference_mode": True, "init_lora_weights": True,
        "trained_by": "micro_engram.train",
    }
    with open(os.path.join(folder, ADAPTER_CONFIG), "w") as f:
        json.dump(conf, f, indent=2)
