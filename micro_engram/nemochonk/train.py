"""LoRA training of NemoChonk (Mistral 5 preview) on a frozen base, data parallel over GPUs.

    torchrun --nproc-per-node 6 -m micro_engram.nemochonk.train configs/nemochonk_lora.yaml

What runs where (see shard.py): the frozen base is byte-sharded over the GPUs and gathered one
block at a time; LoRA adapters (fp32) and AdamW are replicated, their gradients all-reduced.
Every GPU trains its own packed rows (documents never see each other). The loss is the
vocab-parallel chunked cross entropy (fp32 head, no full logits). Loss terms are summed and
divided by the trained tokens of the whole optimizer step (all micro-batches, all GPUs).

Checkpoints: output_dir/checkpoint-N/ (adapter + optimizer + scheduler + trainer_state.json,
written last); the final adapter in output_dir/. Merge it into the base with
merge_lora.py (detects the NemoChonk adapter; Mistral folder out, for llama.cpp's converter).
"""
import json
import logging
import math
import os
import shutil
import time
from typing import Dict, List, Literal, Optional

import torch
import torch.distributed as dist
import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from ..train.config import DatasetConfig
from ..keep import fsync_tree, keep_checkpoint, milestone
from ..train.data import EpochOfStep, EpochPlan, collate
from .lora import ADAPTER_CONFIG, ADAPTER_FILE, GROUPS, load_adapter_into  # noqa: F401

LOG = logging.getLogger("micro_engram.nemochonk")
STATE_FILE = "trainer_state.json"
OPTIM_FILE = "optimizer.pt"


class NemoChonkTrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_model: str                                   # the release folder (params.json, tekken.json, consolidated*)
    # --- LoRA (owner 2026-12-18: every group on to start; drop groups one at a time if it does not fit)
    lora_groups: List[str] = list(GROUPS)
    lora_r: int = 16
    lora_alpha: float = 32
    lora_dropout: float = 0.0
    peft_use_rslora: bool = False                     # scale alpha / sqrt(r) instead of alpha / r (PEFT's use_rslora)
    expert_lora_r: Optional[int] = None               # "experts" group: rank of each routed expert's LoRA (default lora_r)
    expert_lora_alpha: Optional[float] = None         # its alpha (default lora_alpha); same rsLoRA rule
    expert_adam_bf16: bool = False                    # expert adapters' Adam moments stored bf16 (stochastic rounding): -1.5 GB/GPU at r=16
    # Train the experts as they will be MERGED into MXFP4: the forward runs on MXFP4(W + LoRA), gradients pass straight
    # through the rounding (Axolotl's nvfp4_merge_aware, for this format). Merge with merge_lora.py's default rounding;
    # the adapter is then NOT for llama.cpp's --lora or Q8_0 experts. ~45 GB of CPU RAM over the ranks.
    expert_merge_aware: bool = False
    # --- data
    datasets: List[DatasetConfig]
    sequence_len: int = 4096
    dataset_prepared_path: Optional[str] = None
    dataset_num_proc: Optional[int] = None            # tokenizing processes (rank 0 only, once: then cached)
    axolotl_prepared_dataset: Optional[str] = None    # train on an `axolotl preprocess` output as-is (its tokens + labels)
    reasoning_effort: Optional[Literal["low", "high", "max"]] = None  # chat [MODEL_SETTINGS]; None: tekken's default (high)
    shuffle_each_epoch: bool = True
    # --- training
    output_dir: str
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    num_epochs: float = 1
    max_steps: Optional[int] = None
    learning_rate: float = 1e-4
    lr_scheduler: Literal["constant", "constant_with_warmup", "cosine", "linear"] = "cosine"
    qlora_port_lr_epoch_decay: Optional[float] = None  # set: warmup, then LR x factor ** epoch (replaces lr_scheduler)
    cosine_min_lr_ratio: float = 0.0
    warmup_ratio: Optional[float] = None
    warmup_steps: Optional[int] = None
    weight_decay: float = 0.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    seed: int = 42
    activation_offloading: bool = False               # block inputs to pinned CPU memory (~18 KB/token/block); off like Axolotl
    prefetch_blocks: bool = True                      # gather the next block while this one runs
    expert_parallel: bool = True                      # each GPU keeps 1/world of the routed experts (tokens all_to_all)
    expert_chunk: int = 8                             # expert tiles computed together (padded bmm) per kernel group
    expert_combine: Literal["fp32", "bf16"] = "fp32"  # dtype of each GPU's partial expert sums sent back (bf16: half the bytes)
    activation_offload_keep: int = 0                  # with offloading: the last N blocks' inputs stay on the GPU
    # how the expert rows travel. bench_nccl.py on the 6x3090 (64 MB of rows there and back): nccl
    # all_to_all 116 ms, allgather 57 ms, pairwise (shifted send/recv rounds) 10.7 ms -> pairwise
    expert_exchange: Literal["pairwise", "allgather", "nccl"] = "pairwise"
    loss_chunk_tokens: int = 2048
    # --- checkpoints / logging
    save_steps: Optional[int] = None
    save_total_limit: Optional[int] = None            # rolling checkpoint-N kept for resuming (2 is enough)
    keep_every_epochs: Optional[float] = None         # 0.2: at every 20% of an epoch, also keep the adapter for good
                                                      # in output_dir/kept/ (no optimizer state; never rotated)
    auto_resume_from_checkpoints: bool = True
    resume_from_checkpoint: Optional[str] = None
    logging_steps: int = 1
    profile_step: Optional[int] = None                # torch.profiler on this step (rank 0) -> output_dir/profile/*.txt
    profile_trace: bool = False                       # also the chrome-trace timeline (.json, several GB for a long step)
    ddp_timeout: int = 7200                           # s a collective may wait (rank 0 writing a save / profile)
    wandb_project: Optional[str] = None
    wandb_name: Optional[str] = None
    wandb_entity: Optional[str] = None
    wandb_mode: Optional[str] = None

    @model_validator(mode="after")
    def _check(self):
        bad = set(self.lora_groups) - set(GROUPS)
        if bad:
            raise ValueError(f"unknown lora_groups {sorted(bad)}; choose from {GROUPS}")
        if not self.lora_groups:
            raise ValueError("lora_groups is empty: nothing to train")
        if self.keep_every_epochs is not None and self.keep_every_epochs <= 0:
            raise ValueError("keep_every_epochs must be > 0 (0.2 = every 20% of an epoch)")
        if "experts" in self.lora_groups and not self.expert_parallel:
            raise ValueError("the experts LoRA group needs expert_parallel: true (each GPU trains its own experts)")
        if self.expert_merge_aware and "experts" not in self.lora_groups:
            raise ValueError("expert_merge_aware needs the experts LoRA group (lora_groups)")
        return self

    def get(self, key, default=None):  # train.data reads a few keys this way
        v = getattr(self, key, default)
        return default if v is None else v


# Keys of the owner's Axolotl configs that mean nothing here (no Axolotl, no FSDP, no NF4): accepted,
# listed in one warning. The frozen base is byte-sharded by this trainer (shard.py), the experts stay
# MXFP4 and the trunk bf16 (no 4-bit requantization), packing / padding / checkpointing always on.
AXOLOTL_IGNORED = {
    "trust_remote_code", "strict", "plugins", "bf16", "fp16", "tf32", "torch_compile", "save_safetensors",
    "eval_strategy", "attn_implementation", "flash_attention", "sdp_attention", "load_in_4bit", "load_in_8bit",
    "bnb_config_kwargs", "adapter", "qlora_sharded_model_loading", "fsdp", "fsdp_version", "fsdp_config",
    "lora_mlp_kernel", "lora_qkv_kernel", "lora_o_kernel", "qlora_port_average_tokens_across_devices",
    "qlora_port_vocab_parallel_head", "tokenizer_type", "tokenizer_config", "special_tokens", "eval_sample_packing",
    "chat_template", "chat_template_jinja", "chat_template_kwargs", "eot_tokens",
}
# Axolotl keys whose only value that makes sense here is the one this trainer always uses
AXOLOTL_FIXED = {"sample_packing": True, "pad_to_sequence_len": True, "train_on_inputs": False,
                 "gradient_checkpointing": True}
# Axolotl keys that would change WHAT trains: refused rather than ignored
AXOLOTL_REFUSED = {
    "lora_target_modules": "use lora_groups (attn, gdp, gdp_gates, shared_experts, dense_mlp, latent)",
    "lora_target_linear": "use lora_groups",
    "unfrozen_parameters": "the base is frozen (only LoRA trains)",
    "qlora_port_train_embeddings": "the embedding is frozen here",
    "qlora_port_train_lm_head": "the output head is frozen here",
    "embedding_lr": "the embedding is frozen here",
}


def load_config(path_or_dict):
    """Config from a YAML path or a dict. Takes the owner's Axolotl-style configs: Axolotl-only keys
    are listed in one warning, keys that would change what trains are errors, anything else unknown
    is an error too."""
    if isinstance(path_or_dict, dict):
        raw = dict(path_or_dict)
    else:
        with open(path_or_dict, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    refused = {k: AXOLOTL_REFUSED[k] for k in raw if k in AXOLOTL_REFUSED and raw[k] not in (None, False)}
    if refused:
        raise ValueError("not supported by micro_engram.nemochonk.train: " +
                         "; ".join(f"{k} ({why})" for k, why in refused.items()))
    for k, want in AXOLOTL_FIXED.items():
        if k in raw and raw.pop(k) != want:
            raise ValueError(f"{k}: only {want} is supported here")
    if raw.get("optimizer") is not None:
        if not str(raw["optimizer"]).startswith("adamw"):
            raise ValueError(f"optimizer {raw['optimizer']}: only AdamW (torch, fused on GPU) is supported")
        raw.pop("optimizer")
    ignored = sorted(k for k in raw if k in AXOLOTL_IGNORED)
    for k in ignored:
        raw.pop(k)
    if ignored and os.environ.get("RANK", "0") == "0":
        LOG.warning(f"[nemochonk] ignoring Axolotl-only keys (no Axolotl / FSDP / 4-bit here: the trainer "
                    f"shards the frozen base itself): {', '.join(ignored)}")
    return NemoChonkTrainConfig(**raw)


def _log0(msg):
    if not dist.is_initialized() or dist.get_rank() == 0:
        LOG.warning(msg)


def setup_dist(timeout_s=None):
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    cuda = torch.cuda.is_available() and os.environ.get("MICRO_ENGRAM_CPU") != "1"
    device = torch.device("cuda", local) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
        import datetime

        if timeout_s:
            kw_t = {"timeout": datetime.timedelta(seconds=timeout_s)}
        else:
            kw_t = {}
        dist.init_process_group("nccl" if cuda else "gloo", rank=rank, world_size=world, **kw_t,
                                **({"device_id": device} if cuda else {}))
    return dist.get_rank(), dist.get_world_size(), device


def lr_lambda(name, warmup, total, min_ratio):
    def f(step):
        if name == "constant":
            return 1.0
        if step < warmup:
            return (step + 1) / (warmup + 1)
        if name == "constant_with_warmup":
            return 1.0
        p = min(1.0, (step - warmup) / max(1, total - warmup))
        if name == "linear":
            return max(min_ratio, 1.0 - p * (1.0 - min_ratio))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))
    return f


def epoch_decay_lambda(warmup, epoch_of, factor):
    """Linear warmup, then factor ** epoch (the Axolotl port's qlora_port_lr_epoch_decay); epoch_of: EpochOfStep."""
    def f(step):
        if warmup and step < warmup:
            return (step + 1) / (warmup + 1)
        return factor ** epoch_of(step)
    return f


def build_model(cfg, rank, world, device, offload=None):
    """The sharded model with fresh LoRA adapters (same values on every rank)."""
    from .config import NemoChonkConfig
    from .lora import add_lora
    from .model import NemoChonk
    from .shard import ShardedNemoChonk, materialize_lora

    mcfg = NemoChonkConfig.from_dir(cfg.base_model)
    with torch.device("meta"):
        module = NemoChonk(mcfg)
        add_lora(module, cfg.lora_groups, r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout,
                 rslora=cfg.peft_use_rslora, expert_r=cfg.expert_lora_r, expert_alpha=cfg.expert_lora_alpha)
    materialize_lora(module, cfg.seed)
    return ShardedNemoChonk.from_checkpoint(module, cfg.base_model, rank, world, device,
                                            chunk_tokens=cfg.loss_chunk_tokens, offload=offload,
                                            prefetch=cfg.prefetch_blocks, expert_parallel=cfg.expert_parallel,
                                            expert_chunk=cfg.expert_chunk, expert_combine=cfg.expert_combine,
                                            offload_keep=cfg.activation_offload_keep,
                                            expert_exchange=cfg.expert_exchange)


def adapter_config(cfg):
    return {"format": "micro_engram.nemochonk.lora", "base_model": os.path.abspath(cfg.base_model),
            "lora_groups": list(cfg.lora_groups), "r": cfg.lora_r, "alpha": cfg.lora_alpha,
            "rslora": cfg.peft_use_rslora, "dropout": cfg.lora_dropout,
            "expert_r": (cfg.expert_lora_r or cfg.lora_r) if "experts" in cfg.lora_groups else None,
            "expert_alpha": (cfg.expert_lora_alpha if cfg.expert_lora_alpha is not None else cfg.lora_alpha)
            if "experts" in cfg.lora_groups else None,
            "expert_merge_aware": cfg.expert_merge_aware}


def save_adapter(model, cfg, folder, experts=None):
    """Rank 0 writes the replicated adapters + `experts` (every expert's LoRA, from full_expert_lora())."""
    from safetensors.torch import save_file

    os.makedirs(folder, exist_ok=True)
    sd = {n: p.detach().float().cpu().contiguous() for n, p in model.lora_named_parameters()}
    sd.update({n: t.float().contiguous() for n, t in (experts or {}).items()})
    path = os.path.join(folder, ADAPTER_FILE)
    if os.path.exists(path):  # a kept/ copy may be a hard link to it: write a new file, not into that one
        os.remove(path)
    save_file(sd, path)
    with open(os.path.join(folder, ADAPTER_CONFIG), "w") as f:
        json.dump(adapter_config(cfg), f, indent=2)


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rank, self.world, self.device = setup_dist(cfg.ddp_timeout)
        self.global_step = self.epoch = self.step_in_epoch = 0
        self.wandb = None
        self.pbar = None

    # ------------------------------------------------------------------ setup
    def build(self):
        from ..train.offload import ActivationOffload
        from .data import Tekken, prepare

        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        self.tok = Tekken(cfg.base_model, cfg.reasoning_effort)
        self.samples = prepare(cfg, self.tok, self.rank, barrier=dist.barrier)
        self.plan = EpochPlan(self.samples, cfg, self.world)
        self.pad_id = self.tok.pad_id
        t0 = time.time()
        offload = ActivationOffload(self.device) if cfg.activation_offloading and self.device.type == "cuda" else None
        self.model = build_model(cfg, self.rank, self.world, self.device, offload)
        self.model.module.train()
        self.params = self.model.lora_parameters()
        from .zero import ShardedAdamW

        # LoRA replicated (every rank runs every adapter), its AdamW state sharded (ZeRO-1)
        self.zero = ShardedAdamW(self.model.lora_named_parameters(), self.rank, self.world, lr=cfg.learning_rate,
                                 betas=(cfg.adam_beta1, cfg.adam_beta2), eps=cfg.adam_epsilon,
                                 weight_decay=cfg.weight_decay, device=self.device,
                                 local_named_params=self.model.local_lora_named_parameters(),
                                 local_bf16_state=cfg.expert_adam_bf16)
        self.opt = self.zero.opt
        self.total_steps = self._count_steps()
        warm = cfg.warmup_steps if cfg.warmup_steps is not None else (
            math.ceil(cfg.warmup_ratio * self.total_steps) if cfg.warmup_ratio else 0)
        if cfg.qlora_port_lr_epoch_decay is not None:
            per_epoch = max(1, self.plan.steps_per_epoch(0))
            self.epoch_of = EpochOfStep(self.plan)
            f = epoch_decay_lambda(warm, self.epoch_of, cfg.qlora_port_lr_epoch_decay)
            _log0(f"[nemochonk] LR: warmup {warm} steps, then x{cfg.qlora_port_lr_epoch_decay} per epoch "
                  f"({per_epoch} steps each); lr_scheduler ignored")
        else:
            f = lr_lambda(cfg.lr_scheduler, warm, self.total_steps, cfg.cosine_min_lr_ratio)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, f)
        n_lora = sum(p.numel() for p in self.params)
        opt_gib = 2 * self.zero.per * 4 / 2**30
        _log0(f"[nemochonk] loaded in {time.time() - t0:.0f} s; base on this GPU: "
              f"{self.model.shard_bytes() / 2**30:.2f} GiB (1/{self.world} of the blocks + its vocab rows); "
              f"LoRA r={cfg.lora_r}{' (rsLoRA)' if cfg.peft_use_rslora else ''} on {', '.join(cfg.lora_groups)}: "
              f"{n_lora / 1e6:.1f}M params (replicated, {2 * n_lora * 4 / 2**30:.2f} GiB with grads), "
              f"AdamW state sharded: {opt_gib:.2f} GiB on this GPU")
        n_exp = sum(p.numel() for _, p in self.model.local_lora_named_parameters())
        if n_exp:
            ex = next(self.model.module.layers[b].experts for b in self.model.ep)
            _log0(f"[nemochonk] expert LoRA r={ex.lora_r} (scale {ex.lora_scale:.4g}) on every routed expert's "
                  f"w1/w2: {n_exp / 1e6:.1f}M params on this GPU (its own experts only), "
                  f"{4 * n_exp * 4 / 2**30:.2f} GiB with grads + AdamW")
        n_blocks = len(self.model.shards)
        per_block = cfg.micro_batch_size * cfg.sequence_len * self.model.cfg.n_streams * self.model.cfg.dim * 2 / 2**30
        if cfg.activation_offloading:
            kept = min(cfg.activation_offload_keep, n_blocks)
            _log0(f"[nemochonk] activation offloading: ON, {n_blocks - kept} of {n_blocks} block inputs to pinned "
                  f"CPU RAM ({(n_blocks - kept) * per_block:.2f} GiB per GPU), {kept} kept on the GPU "
                  f"(activation_offload_keep)")
        else:
            _log0(f"[nemochonk] activation offloading: OFF (Axolotl's default): {n_blocks} block inputs stay on the "
                  f"GPU ({n_blocks * per_block:.2f} GiB per micro-batch); if it OOMs: activation_offloading: true, "
                  f"activation_offload_keep: N keeps the last N on the GPU")
        _log0(f"[nemochonk] {len(self.samples):,} samples, {len(self.plan.bins(0)):,} rows of {cfg.sequence_len} "
              f"tokens, {self.plan.per_step} rows per step, {self.total_steps} steps; warmup {warm}")
        if self.device.type == "cuda":
            _log0(f"[nemochonk] after setup: {torch.cuda.memory_allocated(self.device) / 2**30:.2f} GiB allocated")

    def _count_steps(self):
        cfg = self.cfg
        if cfg.max_steps:
            return int(cfg.max_steps)
        full, frac = int(math.floor(cfg.num_epochs)), cfg.num_epochs - math.floor(cfg.num_epochs)
        n = sum(self.plan.steps_per_epoch(e) for e in range(full))
        if frac > 0:
            n += int(self.plan.steps_per_epoch(full) * frac)
        if n <= 0:
            raise ValueError(f"no optimizer steps: {len(self.samples):,} samples pack into "
                             f"{len(self.plan.bins(0)):,} rows, fewer than one step needs ({self.plan.per_step})")
        return n

    # ------------------------------------------------------------------ one step
    def _micro_batch(self, bins):
        b = collate(self.samples, bins, self.cfg.sequence_len, self.pad_id)
        # several rows -> one long row: every row starts a document (position 0), labels never cross
        return {k: v.reshape(-1).to(self.device, non_blocking=True) for k, v in b.items()}

    def train_step(self, micro):
        batches = [self._micro_batch(b) for b in micro]
        count = torch.stack([(b["labels"] != -100).sum() for b in batches]).sum().float()
        dist.all_reduce(count)
        count = count.clamp_min(1)
        loss = torch.zeros((), device=self.device)
        for b in batches:
            total, _ = self.model.loss_sum(b["input_ids"], b["position_ids"], b["labels"])
            (total / count).backward()
            self.model.end_step()
            loss += total.detach()
        dist.all_reduce(loss)
        lr = self.opt.param_groups[0]["lr"]
        norm = self.zero.step(self.cfg.max_grad_norm)  # reduce-scatter, clip, AdamW on this rank's slice, all-gather
        self.zero.zero_grad()
        extra = self._requant_experts(self.model.requant_experts) if self.cfg.expert_merge_aware else {}
        self.sched.step()
        mean = float(loss / count)
        return {"loss": mean, "ppl": math.exp(min(mean, 50.0)), "grad_norm": float(norm),
                "learning_rate": lr, "tokens": int(count), **extra}

    def _requant_experts(self, fn):
        """fn = requant_experts / enable_merge_aware; logs the share of expert values the LoRA really moves."""
        t0 = time.time()
        frac = fn()
        dist.all_reduce(frac)  # every rank holds ~the same number of experts
        return {"expert_changed_pct": round(100 * float(frac) / self.world, 4),
                "expert_requant_s": round(time.time() - t0, 2)}

    # ------------------------------------------------------------------ loop
    def train(self):
        cfg = self.cfg
        self._maybe_resume()
        if cfg.expert_merge_aware:
            r = self._requant_experts(self.model.enable_merge_aware)
            _log0(f"[nemochonk] merge-aware experts: the forward runs on MXFP4(W + LoRA); {r['expert_changed_pct']}% of the "
                  f"expert values differ from the release now ({r['expert_requant_s']} s per rewrite, once per step)")
        if self.rank == 0:
            os.makedirs(cfg.output_dir, exist_ok=True)
            self._init_wandb()
            try:
                from tqdm import tqdm
                self.pbar = tqdm(total=self.total_steps, initial=self.global_step, dynamic_ncols=True, unit="step")
            except ImportError:
                self.pbar = None
        t_last, toks = time.time(), 0
        saved = None
        while self.global_step < self.total_steps:
            n_ep = self.plan.steps_per_epoch(self.epoch)
            if self.step_in_epoch >= n_ep:
                self.epoch, self.step_in_epoch = self.epoch + 1, 0
                continue
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            micro = self.plan.micro_batches(self.epoch, self.step_in_epoch, self.rank)
            if cfg.profile_step and self.global_step + 1 == cfg.profile_step:
                logs = self._profiled_step(micro)
            else:
                logs = self.train_step(micro)
            self.global_step += 1
            self.step_in_epoch += 1
            toks += logs.pop("tokens")
            if self.pbar is not None:
                self.pbar.update(1)
                self.pbar.set_postfix_str(f"loss {logs['loss']:.4f}")
            if self.global_step % cfg.logging_steps == 0 or self.global_step == self.total_steps:
                dt = time.time() - t_last
                logs.update(self._memory())
                logs.update(self._ep_load())
                logs.update({"epoch": round(self.epoch + self.step_in_epoch / max(1, n_ep), 4),
                             "step": self.global_step, "s_per_step": round(dt / cfg.logging_steps, 2),
                             "trained_tokens_per_s": round(toks / max(dt, 1e-9), 1)})
                self._log(logs)
                t_last, toks = time.time(), 0
            now = self.epoch + self.step_in_epoch / max(1, n_ep)
            mark = milestone(cfg.keep_every_epochs, now - 1 / max(1, n_ep), now)
            if mark is not None or (cfg.save_steps and self.global_step % cfg.save_steps == 0):
                self.save_checkpoint(keep=mark)
                saved = self.global_step
        if self.pbar is not None:
            self.pbar.close()
        if saved != self.global_step:
            self.save_checkpoint()
        experts = self.model.full_expert_lora()  # collective
        if self.rank == 0:
            save_adapter(self.model, cfg, cfg.output_dir, experts)
            _log0(f"[nemochonk] done: adapter in {cfg.output_dir}; merge it with "
                  f"python merge_lora.py {cfg.base_model} {cfg.output_dir} <out dir>")
            if self.wandb:
                self.wandb.finish()
        dist.barrier()

    def _profiled_step(self, micro):
        from torch.profiler import ProfilerActivity, profile

        # Rank 0 only: a step records millions of events (the per-expert loop), held in RAM by every
        # profiling process; 6 of them pushed the server into swap (2026-12-19). The others just train.
        if self.rank != 0:
            return self.train_step(micro)
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if self.device.type == "cuda" else [])
        with profile(activities=acts, record_shapes=False) as prof:
            logs = self.train_step(micro)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        folder = os.path.join(self.cfg.output_dir, "profile")
        os.makedirs(folder, exist_ok=True)
        base = os.path.join(folder, f"rank0_step{self.global_step + 1}")
        t0 = time.time()
        try:
            key = "cuda_time_total" if self.device.type == "cuda" else "cpu_time_total"
            with open(base + ".txt", "w") as f:
                f.write(prof.key_averages().table(sort_by=key, row_limit=60))
            if self.cfg.profile_trace:  # the timeline: several GB for a step this long
                prof.export_chrome_trace(base + ".json")
            LOG.warning(f"[nemochonk] profile written in {time.time() - t0:.0f} s: {base}.txt (top kernels)"
                        + (f", {base}.json (timeline)" if self.cfg.profile_trace else ""))
        except Exception as e:  # noqa: BLE001
            LOG.warning(f"[nemochonk] writing the profile failed (training continues): {e}")
        del prof
        return logs

    def _ep_load(self):
        """Expert rows each GPU computed since the last log, max / mean over GPUs (1.0 = balanced;
        the others wait at the all_to_all for the busiest)."""
        ep = self.model.ep
        if not ep:
            return {}
        n = torch.tensor([float(sum(c.rows_received for c in ep.values()))], device=self.device)
        for c in ep.values():
            c.rows_received = 0
        alln = [torch.zeros_like(n) for _ in range(self.world)]
        dist.all_gather(alln, n)
        alln = torch.cat(alln)
        return {"ep_rows_max_over_mean": round(float(alln.max() / alln.mean().clamp_min(1)), 3)}

    def _memory(self):
        if self.device.type != "cuda":
            return {}
        m = torch.tensor([torch.cuda.max_memory_allocated(self.device), torch.cuda.max_memory_reserved(self.device)],
                         dtype=torch.float64, device=self.device) / 2**30
        allm = [torch.zeros_like(m) for _ in range(self.world)]
        dist.all_gather(allm, m)
        allm = torch.stack(allm)
        out = {"mem_peak_alloc_gib": round(float(allm[:, 0].max()), 2),
               "mem_peak_reserved_gib": round(float(allm[:, 1].max()), 2)}
        off = self.model.offload
        if off is not None:
            out["pinned_cpu_gib"] = round(off.pinned_bytes() / 2**30, 2)
        return out

    def _log(self, logs):
        if self.rank != 0:
            return
        line = json.dumps({k: (float(f"{v:.6g}") if isinstance(v, float) else v) for k, v in logs.items()})  # 6 significant digits: small LRs stay readable
        (self.pbar.write if self.pbar is not None else print)(line)
        with open(os.path.join(self.cfg.output_dir, "train_log.jsonl"), "a") as f:
            f.write(line + "\n")
        if self.wandb:
            self.wandb.log({k: v for k, v in logs.items() if isinstance(v, (int, float))}, step=self.global_step)

    def _init_wandb(self):
        cfg = self.cfg
        if not cfg.wandb_project or cfg.wandb_mode == "disabled":
            return
        import wandb

        self.wandb = wandb
        wandb.init(project=cfg.wandb_project, name=cfg.wandb_name, entity=cfg.wandb_entity, mode=cfg.wandb_mode,
                   config=cfg.model_dump(), resume="allow")

    # ------------------------------------------------------------------ checkpoints
    def save_checkpoint(self, keep=None):
        """checkpoint-N (resumable, rotated); `keep` = an epoch mark: also its adapter in kept/ for good."""
        cfg = self.cfg
        folder = os.path.join(cfg.output_dir, f"checkpoint-{self.global_step}")
        opt_state = self.zero.state_dict()  # collective: gathers the optimizer slices
        experts = self.model.full_expert_lora()  # collective: every expert's LoRA from its owner
        local = self.zero.local_state_dict()
        if local is not None:  # this rank's experts' Adam state: one file per rank
            os.makedirs(folder, exist_ok=True)
            torch.save({**local, "world": self.world, "rank": self.rank},
                       os.path.join(folder, f"optimizer_experts.rank{self.rank}.pt"))
        if self.rank == 0:  # adapters are replicated, the full optimizer state is gathered: rank 0 writes
            save_adapter(self.model, cfg, folder, experts)
            torch.save({"optimizer": opt_state, "scheduler": self.sched.state_dict(),
                        "rng": torch.get_rng_state()}, os.path.join(folder, OPTIM_FILE))
        dist.barrier()
        if self.rank == 0:
            fsync_tree(folder)  # on disk before trainer_state.json marks the checkpoint complete
            with open(os.path.join(folder, STATE_FILE), "w") as f:
                json.dump({"global_step": self.global_step, "epoch": self.epoch, "step_in_epoch": self.step_in_epoch,
                           "total_steps": self.total_steps, "trainer": "micro_engram.nemochonk.train"}, f, indent=2)
            fsync_tree(folder)
            if keep is not None:
                d = keep_checkpoint(folder, cfg.output_dir, keep, self.global_step)
                _log0(f"[nemochonk] kept for good (adapter only): {d}")
            self._rotate()  # only now: the new checkpoint is safely on disk, even through a power loss
        dist.barrier()
        _log0(f"[nemochonk] saved {folder}")

    def _rotate(self):
        limit = self.cfg.save_total_limit
        if not limit:
            return
        for _, c in _checkpoints(self.cfg.output_dir)[:-limit]:
            shutil.rmtree(c, ignore_errors=True)

    def _maybe_resume(self):
        cfg = self.cfg
        ckpt = cfg.resume_from_checkpoint
        if ckpt is None and cfg.auto_resume_from_checkpoints and os.path.isdir(cfg.output_dir):
            done = _checkpoints(cfg.output_dir)
            ckpt = done[-1][1] if done else None
        if not ckpt:
            return
        with open(os.path.join(ckpt, STATE_FILE)) as f:
            st = json.load(f)
        if st.get("trainer") != "micro_engram.nemochonk.train":
            raise ValueError(f"{ckpt} was not written by micro_engram.nemochonk.train")
        from safetensors.torch import load_file

        sd = load_file(os.path.join(ckpt, ADAPTER_FILE))
        rep = dict(self.model.lora_named_parameters())
        loc = {n for n, _ in self.model.local_lora_named_parameters()}
        exp_names = {n for n in sd if ".experts.lora_" in n}
        if set(sd) - exp_names != set(rep) or exp_names != {n for n in loc}:
            raise ValueError(f"{ckpt}: the adapter's tensors do not match this run's LoRA targets "
                             "(lora_groups / lora_r / expert_lora_r changed?)")
        with torch.no_grad():
            for n, p in rep.items():
                p.copy_(sd[n].to(p.dtype))
        self.model.load_expert_lora(sd)
        if loc:
            f = os.path.join(ckpt, f"optimizer_experts.rank{self.rank}.pt")
            if not os.path.isfile(f):
                raise FileNotFoundError(f"{f}: this rank's expert optimizer state is missing")
            lst = torch.load(f, map_location="cpu", weights_only=False)
            if lst.get("world") != self.world:
                raise ValueError(f"{ckpt} was saved on {lst.get('world')} GPUs: expert optimizer state is per GPU, "
                                 f"resume on the same number ({self.world} now)")
            self.zero.load_local_state_dict(lst)
        blob = torch.load(os.path.join(ckpt, OPTIM_FILE), map_location="cpu", weights_only=False)
        self.zero.load_state_dict(blob["optimizer"])
        self.sched.load_state_dict(blob["scheduler"])
        self.global_step, self.epoch, self.step_in_epoch = st["global_step"], st["epoch"], st["step_in_epoch"]
        if self.cfg.qlora_port_lr_epoch_decay is not None:  # epochs counted from here (the dataset may have changed)
            self.epoch_of.resume(self.global_step, self.epoch, self.step_in_epoch)
        for g in self.opt.param_groups:  # the YAML's LR wins (so it can change on resume)
            g["initial_lr"] = self.cfg.learning_rate
        self.sched.base_lrs = [self.cfg.learning_rate]
        for g, f in zip(self.opt.param_groups, self.sched.lr_lambdas):
            g["lr"] = self.cfg.learning_rate * f(self.sched.last_epoch)
        _log0(f"[nemochonk] resumed from {ckpt}: step {self.global_step}, epoch {self.epoch}")
        if self.cfg.qlora_port_lr_epoch_decay is not None:
            _log0(f"[nemochonk] LR now {self.opt.param_groups[0]['lr']:.3g} (epoch {self.epoch_of(self.global_step) + 1}); "
                  f"next drop at step {self.epoch_of.next_drop(self.global_step)}")


def _checkpoints(output_dir):
    import glob
    import re

    return sorted((int(m.group(1)), c) for c in glob.glob(os.path.join(output_dir, "checkpoint-*"))
                  if (m := re.search(r"checkpoint-(\d+)$", c)) and os.path.isfile(os.path.join(c, STATE_FILE)))


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="LoRA training of NemoChonk (torchrun -m micro_engram.nemochonk.train cfg.yaml)")
    ap.add_argument("config")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    if os.environ.get("RANK", "0") != "0":
        logging.getLogger("micro_engram").setLevel(logging.ERROR)
    cfg = load_config(args.config)
    t = Trainer(cfg)
    try:
        t.build()
        t.train()
    except BaseException:
        # exit hard: destroy_process_group() would wait for ranks stuck in a collective
        import sys
        import traceback

        rank = os.environ.get("RANK", "?")
        print(f"\n[nemochonk] rank {rank} FAILED:", file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.stderr.flush()
        if torch.cuda.is_available():
            dev = torch.cuda.current_device()
            print(f"[nemochonk] rank {rank}: {torch.cuda.memory_allocated(dev) / 2**30:.2f} GiB allocated, "
                  f"{torch.cuda.memory_reserved(dev) / 2**30:.2f} GiB reserved", file=sys.stderr, flush=True)
        os._exit(1)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
