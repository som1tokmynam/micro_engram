"""micro_engram.train: the training loop (pure PyTorch + FSDP2, no HF Trainer/Accelerate).

What runs where, per GPU:
  base model      frozen; FSDP2 per decoder layer (bf16, or NF4 with bitsandbytes), optional
                  CPU offload of its parameters
  embedding/head  vocab rows split over the GPUs (head.VocabShard), outside FSDP
  engram tables   row-sharded (rows.RowTables): own optimizer and clipping, as before
  engram dense    key/value/gate/scales replicated on every GPU, outside FSDP; gradients
                  all-reduced; AdamW (LazyAdamW non-lazy, stochastic rounding for bf16)
  LoRA (optional) fp32 adapter in the decoder layers, sharded with them by FSDP2; AdamW
                  (lora_lr). train_phases decides when the adapter and the engram train.
"""
import json
import logging
import math
import os
import shutil
import time
from contextlib import contextmanager

import torch
import torch.distributed as dist

from ..keep import RESUME_ONLY, fsync_tree, keep_checkpoint, milestone
from ..rows import ROWS_DIR, ROWS_OPTIM_DIR, RowTables, dist_rank_world
from ..runconfig import (CONFIG_NAME, _params, _safe_fingerprint, build_config, build_slot, check_canon,
                         engram_requests, epoch_step_scheduler, write_config)
from ..stats import module_stats
from . import lora as L
from . import model as M
from .data import EpochOfStep, EpochPlan, collate, prepare
from .offload import ActivationOffload

LOG = logging.getLogger("micro_engram.train")
STATE_FILE = "trainer_state.json"     # written last: marks a checkpoint complete
DENSE_FILE = "micro_engram_dense_optim.pt"
LORA_DCP = "lora_dcp"                 # the adapter + its optimizer state, sharded (resume only)
RNG_FILE = "rng_state.rank{}.pt"      # each GPU's CPU + CUDA generators (stochastic rounding, dropout)
NEW_ROWS_FILE = "micro_engram_new_rows.safetensors"  # trained new-token rows (ids, rows): merge_lora.py patches them in
BASE_PARAMS = "micro_engram_base_params.rank{}"      # the trained table, per GPU (+ .json): merge_lora.py replaces it
VOCAB_OPTIM = "vocab_optim.rank{}.pt"                # its optimizer state (resume only)


def _log0(msg):
    if dist_rank_world()[0] == 0:
        LOG.warning(msg)


def setup_dist():
    rank, world = dist_rank_world()
    local = int(os.environ.get("LOCAL_RANK", 0))
    cuda = torch.cuda.is_available() and os.environ.get("MICRO_ENGRAM_CPU") != "1"
    if cuda:
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = torch.device("cpu")
    if not dist.is_initialized():
        dist.init_process_group("nccl" if cuda else "gloo", rank=rank, world_size=world,
                                **({"device_id": device} if cuda else {}))
    return rank, world, local, device


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rank, self.world, self.local, self.device = setup_dist()
        self.ctx = {"ids": None, "pos": None}
        self.part_start = {}          # part ("lora" / "engram") -> the global step it first trained at
        self.global_step, self.epoch, self.step_in_epoch = 0, 0, 0
        self.wandb = None
        if cfg.tf32 and self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    # ------------------------------------------------------------------ setup
    def build(self):
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        from transformers import AutoTokenizer

        tok_path = cfg.tokenizer_config or cfg.base_model
        self.tokenizer = AutoTokenizer.from_pretrained(tok_path)
        self.samples = prepare(cfg, self.tokenizer, tok_path, rank=self.rank, barrier=dist.barrier)
        self.plan = EpochPlan(self.samples, cfg, self.world)
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        M.apply_kernel_patches(cfg, self.device.type == "cuda")
        model, meta = M.load_base(cfg, self.rank, self.local, self.device)
        self.model = model
        self.text_name, self.text = M.text_model(model)
        M.hybrid_attention(self.text, cfg)
        text_cfg = self.text.config

        self.vocab = M.take_vocab(model, self.text, self.rank, self.world, self.device,
                                  broadcast=bool(cfg.fsdp_config.cpu_ram_efficient_loading and not cfg.load_in_4bit),
                                  chunk_tokens=cfg.loss_chunk_tokens)

        self._setup_new_tokens(tok_path)
        if cfg.embedding_lr:  # the whole tied table trains: this GPU's rows become a parameter
            self.vocab.weight = torch.nn.Parameter(self.vocab.weight, requires_grad=True)
            self.vocab.weight._sparse_rows = True  # input-side gradients as touched rows (p.sparse_grad)
            _log0(f"[micro_engram] embedding / tied head: every row trains ({self.vocab.rows:,} of {self.vocab.V:,} on "
                  f"this GPU), bf16 + stochastic rounding, row-wise Adam, lr {cfg.embedding_lr}")

        # engrams
        canon = None
        if cfg.micro_engram_canon_path:
            canon = check_canon(torch.load(cfg.micro_engram_canon_path, map_location="cpu"), text_cfg.vocab_size)
            _log0(f"[micro_engram] token merging ON: {canon.numel():,} ids -> {int(torch.unique(canon).numel()):,} "
                  f"classes ({cfg.micro_engram_canon_path})")
        self.slots = []
        for spec, init_from, frozen in engram_requests(cfg):
            spec["canon_path"] = cfg.micro_engram_canon_path
            self.slots.append(build_slot(spec, init_from, frozen, model, text_cfg, canon, dtype=cfg.micro_engram_dtype,
                                         sharding="rows", get_ids=lambda: (self.ctx["ids"], self.ctx["pos"])))
        for s in self.slots:
            if s.frozen:
                for p in _params(s.engram):
                    p.requires_grad_(False)
        if not cfg.micro_engram_train_scales:
            # scalar_sqrt's norm scales set how sharp the gate can get; frozen = kept where they are
            # (1.0 for a new engram, the trained value with init_from)
            n = 0
            for s in self.slots:
                for name in getattr(s.engram, "DELTA_SCALES", ()):
                    p = getattr(s.engram, name, None)
                    if isinstance(p, torch.nn.Parameter) and p.requires_grad:
                        p.requires_grad_(False)
                        n += 1
            _log0(f"[micro_engram] micro_engram_train_scales: false: {n} gate norm scales frozen"
                  + ("" if n else " (none: no scalar_sqrt gate in this run)"))
        self._place_engrams(meta)
        self.dense = [p for s in self.slots for p in s.engram.parameters() if p.requires_grad]
        trained_layers = [s.layer for s in self.slots if not s.frozen]
        self.first_trained = min(trained_layers) if trained_layers else None
        if self.first_trained is None:
            raise ValueError("every engram is frozen: nothing to train")
        self.base_conf = {
            "model_dim": text_cfg.hidden_size, "vocab_size": text_cfg.vocab_size,
            "canon_path": cfg.micro_engram_canon_path, "base_model": cfg.base_model,
            "base_fingerprint": _safe_fingerprint(cfg.base_model) if self.rank == 0 else None,
        }

        self.has_init = any(init_from for _, init_from, _ in engram_requests(cfg))
        self.engram_train_params = list(self.dense) + [p for s in self.slots if not s.frozen
                                                       for p in s.engram.row_shards if p.requires_grad]
        self.text_prefix = f"{self.text_name}." if self.text_name else ""
        self.lora = L.inject_lora(self.text, cfg, self.text_prefix) if cfg.adapter else {}

        # with an adapter every layer may need a gradient: checkpoint them all (the no-grad prefix
        # still applies in the phases where only the engram trains)
        no_grad_upto = self.first_trained if cfg.no_grad_prefix and not self.lora else None
        M.checkpointing(model, self.text, cfg, no_grad_upto)
        model.train()

        from torch.distributed.device_mesh import init_device_mesh

        mesh = init_device_mesh(self.device.type, (self.world,))
        efficient = meta or (cfg.fsdp_config.cpu_ram_efficient_loading and not cfg.load_in_4bit)
        full = None
        if efficient and self.rank == 0:  # rank 0's weights, plain tensors, before sharding
            full = {k: v for k, v in self.text.state_dict().items() if ".micro_engram." not in k}
        M.shard_model(self.text, cfg, mesh, [p for s in self.slots for p in s.engram.parameters()])
        if efficient:
            self._load_from_rank0(full)
            del full

        # optimizers
        from ..optim import LazyAdamW

        a = cfg
        # key/value/gates/scales update every step on every token; the tables only when their
        # n-gram shows up. micro_engram_dense_lr gives the dense part its own LR (same schedule)
        self.dense_lr = a.micro_engram_dense_lr if a.micro_engram_dense_lr is not None else a.learning_rate
        self.dense_opt = LazyAdamW([{"params": self.dense, "lazy": False}], lr=self.dense_lr,
                                   betas=(a.adam_beta1, a.adam_beta2), eps=a.adam_epsilon,
                                   weight_decay=a.weight_decay,
                                   stochastic_rounding=a.micro_engram_stochastic_rounding is not False)
        opt = cfg.micro_engram_optimizer
        self.rows = RowTables([(f"{s.where}.micro_engram.", s.engram) for s in self.slots],
                              lr=a.learning_rate, betas=(a.adam_beta1, a.adam_beta2), eps=a.adam_epsilon,
                              weight_decay=a.weight_decay, lazy=opt in ("lazy_adam", "rowwise_adam"),
                              rowwise=opt == "rowwise_adam",
                              stochastic_rounding=a.micro_engram_stochastic_rounding is not False,
                              sparse_grads=bool(cfg.sparse_row_grads and opt in ("lazy_adam", "rowwise_adam")))
        if cfg.optimizer and not str(cfg.optimizer).startswith("adamw"):
            _log0(f"[micro_engram] optimizer: {cfg.optimizer} is not used; key/value/scales use AdamW")
        self.lora_named = L.lora_params(self.lora)  # after sharding: the DTensor parameters
        self.lora_params = [p for _, p in self.lora_named]
        self.vocab_opt = None
        if cfg.embedding_lr:
            from ..optim import LazyAdamW as _LA

            # lazy: rows with an all-zero gradient (the new rows, left to their own part) are not touched
            self.vocab_opt = _LA([{"params": [self.vocab.weight], "lazy": True, "rowwise": True}], lr=a.embedding_lr,
                                 betas=(a.adam_beta1, a.adam_beta2), eps=a.adam_epsilon, weight_decay=0.0,
                                 stochastic_rounding=True)
        self.tok_opt = None
        if self.tok_rows is not None:
            self.tok_opt = torch.optim.AdamW([self.tok_rows], lr=a.tokens_lr, betas=(a.adam_beta1, a.adam_beta2),
                                             eps=a.adam_epsilon, weight_decay=0.0)
        self.lora_opt = None
        if self.lora_params:
            # lr_groups: adapters whose full module name contains one of a group's `modules` -> its LR
            groups, rest = {}, []
            for n, p in self.lora_named:
                full = self.text_prefix + n
                g = next((g for g in (a.lr_groups or []) if any(m in full for m in g.modules)), None)
                (groups.setdefault(g.name, (g, []))[1] if g else rest).append(p)
            pg = [{"params": rest, "lr": a.lora_lr, "base_lr": a.lora_lr, "name": "lora"}] if rest else []
            for g, ps in groups.values():
                pg.append({"params": ps, "lr": g.lr, "base_lr": g.lr, "name": g.name})
            # fused needs the parameters on the GPU (offload_params keeps FSDP's shards on the CPU)
            on_gpu = all(p.device.type == "cuda" for p in self.lora_params)
            self.lora_opt = torch.optim.AdamW(pg, lr=a.lora_lr, betas=(a.adam_beta1, a.adam_beta2),
                                              eps=a.adam_epsilon, weight_decay=a.weight_decay, fused=on_gpu)
            if a.lr_groups:
                _log0("[micro_engram] LoRA LR groups: " + ", ".join(
                    f"{g['name']} {g['base_lr']} ({sum(_local_numel(p) for p in g['params']) / 1e6:.1f}M on this GPU, "
                    f"{sum(p.numel() for p in g['params']) / 1e6:.1f}M in all)"
                    for g in pg))

        self.total_steps = self._count_steps()
        self.scheduler = self._scheduler()
        self.offload = ActivationOffload(self.device) if cfg.activation_offloading else None
        self._report()

    def _setup_new_tokens(self, tok_path):
        """tokens_lr: the new-token rows (tribe_tokens.json) as one fp32 parameter, the same on every
        GPU (a few MB); the GPU owning a row in the VocabShard gets its head gradient there."""
        self.tok_rows = None
        cfg = self.cfg
        if not cfg.tokens_lr:
            return
        path = cfg.new_tokens or os.path.join(tok_path, "tribe_tokens.json")
        with open(path, encoding="utf-8") as f:
            ids = sorted({int(e["id"]) for e in json.load(f)["tokens"]})
        v = self.vocab
        self.tok_ids = torch.tensor(ids, dtype=torch.long, device=self.device)
        self.tok_map = torch.full((v.V,), -1, dtype=torch.long, device=self.device)
        self.tok_map[self.tok_ids] = torch.arange(len(ids), device=self.device)
        self.tok_rows = torch.nn.Parameter(v.raw_rows(self.tok_ids).float())
        mine = (self.tok_ids >= v.start) & (self.tok_ids < v.start + v.rows)
        self.tok_own_pos = mine.nonzero().squeeze(1)              # which of the new rows this GPU owns
        self.tok_own_loc = self.tok_ids[self.tok_own_pos] - v.start  # their rows in its shard
        _log0(f"[micro_engram] new-token rows: {len(ids)} from {path} (ids {ids[0]}..{ids[-1]}), fp32, "
              f"lr {cfg.tokens_lr}: input and output side (tied head)")

    def _tokens_begin(self):
        """Before a step's backward passes: the loss collects the head gradient of this GPU's rows
        (all of them when the table trains, else only the new rows it owns)."""
        if self.emb_training:
            self.vocab.dW = torch.zeros(self.vocab.rows, self.vocab.d, dtype=torch.float32, device=self.device)
            self.vocab.dW_rows = None
        elif self.tokens_training:
            self.vocab.dW = torch.zeros(len(self.tok_own_loc), self.vocab.d, dtype=torch.float32, device=self.device)
            self.vocab.dW_rows = self.tok_own_loc

    def _tokens_grad(self):
        """The new rows' gradient: input side (this GPU's tokens, autograd) + output side (the owner's
        rows over every GPU's tokens, from the loss), summed over GPUs, / world like every part (the
        loss scale is world / tokens)."""
        g = self.tok_rows.grad if self.tok_rows.grad is not None else torch.zeros_like(self.tok_rows)
        g = g.float().clone()
        head = self.vocab.dW if self.vocab.dW_rows is not None else self.vocab.dW[self.tok_own_loc]
        g[self.tok_own_pos] += head
        if self.world > 1:
            dist.all_reduce(g)
        return g / self.world

    def _embeddings_grad(self):
        """This GPU's table gradient: head side (its rows over every GPU's tokens, from the loss) +
        input side (its rows' sparse gradients, already summed over GPUs), / world like every part.
        The new rows are left to the tokens part (their own LR)."""
        w = self.vocab.weight
        G = self.vocab.dW.div_(self.world)
        sg = getattr(w, "sparse_grad", None)
        if sg is not None:
            G.index_add_(0, sg[0], sg[1])
            w.sparse_grad = None
        if self.tok_rows is not None and self.tok_own_loc.numel():
            G[self.tok_own_loc] = 0
        return G

    def _write_new_rows(self):
        """The current fp32 rows into this GPU's bf16 shard (the head's logits and the embedding read it)."""
        if self.tok_own_pos.numel():
            with torch.no_grad():
                self.vocab.weight[self.tok_own_loc] = self.tok_rows[self.tok_own_pos].to(self.vocab.weight.dtype)

    def _place_engrams(self, meta):
        """Engram dense params and buffers onto this GPU, identical on every rank (rank 0's)."""
        for s in self.slots:
            e = s.engram
            if any(t.is_meta for t in list(e.parameters()) + list(e.buffers())):
                e.to_empty(device=self.device)
            else:
                e.to(self.device)
            if self.world > 1:
                for t in list(e.parameters()) + list(e.buffers()):
                    dist.broadcast(t.data, src=0)

    def _load_from_rank0(self, full):
        """cpu_ram_efficient_loading: rank 0 loaded the weights (`full`, taken before sharding),
        the others built the model on meta. Broadcast into the sharded model."""
        from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict

        for mod in self.text.modules():  # materialize meta shards before receiving
            if any(p.is_meta for p in mod.parameters(recurse=False)) or \
                    any(b.is_meta for b in mod.buffers(recurse=False)):
                mod.to_empty(device=self.device, recurse=False)
        set_model_state_dict(self.text, full or {}, options=StateDictOptions(
            full_state_dict=True, broadcast_from_rank0=True, strict=False))
        for name, b in self.text.named_buffers():  # non-persistent buffers (RoPE...) are not in state dicts
            if ".micro_engram." not in name:
                dist.broadcast(b.data, src=0)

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
                             f"{len(self.plan.bins(0)):,} bins, fewer than one step needs ({self.plan.per_step})")
        return n

    def _scheduler(self):
        cfg = self.cfg
        warm = cfg.warmup_steps if cfg.warmup_steps is not None else (
            math.ceil(cfg.warmup_ratio * self.total_steps) if cfg.warmup_ratio else 0)
        if cfg.lr_scheduler == "constant":
            warm = 0
        self.warmup = warm
        self.phased = bool(self.lora or cfg.train_phases or self.tok_rows is not None or cfg.embedding_lr)
        if self.phased:  # per part: warmup from its first step, epoch decay counted from its first epoch
            self.epoch_of = EpochOfStep(self.plan)
            _log0(f"[micro_engram] LR per part: warmup {warm} steps from the part's first step, then "
                  f"x{cfg.micro_engram_lr_epoch_decay or 1} (engram) / "
                  f"x{self._decay('lora')} (lora) at each epoch it trains; phases: "
                  + (", ".join(f"<{p.until_epoch}: {'+'.join(p.train)}" for p in cfg.train_phases)
                     if cfg.train_phases else "everything, the whole run"))
            return None
        if cfg.micro_engram_lr_epoch_decay:
            self.epoch_of = EpochOfStep(self.plan)
            return epoch_step_scheduler(self.dense_opt, self.total_steps, warm, float(cfg.num_epochs),
                                        cfg.micro_engram_lr_epoch_decay, per_epoch=self.plan.steps_per_epoch(0),
                                        epoch_of=self.epoch_of)
        from transformers import get_scheduler

        name, kw = cfg.lr_scheduler, dict(cfg.lr_scheduler_kwargs or {})
        if name == "cosine" and cfg.cosine_min_lr_ratio is not None:
            name, kw = "cosine_with_min_lr", {**kw, "min_lr_rate": cfg.cosine_min_lr_ratio}
        if name == "constant":
            warm = 0
        return get_scheduler(name, self.dense_opt, num_warmup_steps=warm, num_training_steps=self.total_steps,
                             scheduler_specific_kwargs=kw or None)

    def _decay(self, part):
        cfg = self.cfg
        if part == "lora" and cfg.lora_lr_epoch_decay is not None:
            return cfg.lora_lr_epoch_decay
        if part == "tokens" and cfg.tokens_lr_epoch_decay is not None:
            return cfg.tokens_lr_epoch_decay
        if part == "embeddings" and cfg.embedding_lr_epoch_decay is not None:
            return cfg.embedding_lr_epoch_decay
        return cfg.micro_engram_lr_epoch_decay or 1.0

    def _part_factor(self, part, step):
        """LR multiple of `part` at global step `step` (phased runs)."""
        s0 = self.part_start.get(part, step)
        k = step - s0
        if self.warmup and k < self.warmup:
            w = k / self.warmup
        else:
            w = 1.0
        return w * self._decay(part) ** (self.epoch_of(step) - self.epoch_of(s0))

    @contextmanager
    def _engram_flags(self):
        """requires_grad of the trained engrams as at build time: RowTables reads it as "this engram is
        trained" (what to save / load). The phases switch it off only to stop gradients."""
        prev = [p.requires_grad for p in self.engram_train_params]
        for p in self.engram_train_params:
            p.requires_grad_(True)
        try:
            yield
        finally:
            for p, r in zip(self.engram_train_params, prev):
                p.requires_grad_(r)

    def _epoch_pos(self):
        return self.epoch + self.step_in_epoch / max(1, self.plan.steps_per_epoch(self.epoch))

    def _report(self):
        n_dense = sum(p.numel() for p in self.dense)
        n_rows = sum(p.numel() for p in self.rows.params() if p.requires_grad)
        lora_ids = {id(p) for p in self.lora_params}
        n_lora = sum(_local_numel(p) for p in self.lora_params)
        n_lora_all = sum(p.numel() for p in self.lora_params)
        n_base_train = sum(p.numel() for p in self.text.parameters() if p.requires_grad and id(p) not in lora_ids) - n_dense
        n_4bit = sum(1 for m in self.text.modules() if type(m).__name__ == "Linear4bit")
        parts = []
        for s in self.slots:
            parts.append(f"layer {s.layer}{' (frozen)' if s.frozen else ''}: "
                         f"{sum(p.numel() for p in s.engram.row_shards) / 1e6:.1f}M table params on this GPU, "
                         f"{sum(p.numel() for p in s.engram.parameters()) / 1e6:.1f}M dense")
        if self.lora:
            _log0(f"[micro_engram] LoRA: {len(self.lora)} projections, r {self.cfg.lora_r}, alpha {self.cfg.lora_alpha}"
                  f"{' (rsLoRA)' if self.cfg.peft_use_rslora else ''}, {n_lora_all / 1e6:.1f}M params, "
                  f"{n_lora / 1e6:.1f}M on this GPU (fp32, sharded), lr {self.cfg.lora_lr}")
        _log0(f"[micro_engram] trainable: {'LoRA + engram' if self.lora else 'engram only'} ("
              f"{n_rows / 1e6:.1f}M table params on this GPU + "
              f"{n_dense / 1e6:.1f}M dense); base: frozen{', ' + str(n_4bit) + ' NF4 layers' if n_4bit else ''}; "
              + "; ".join(parts))
        if n_base_train:
            raise RuntimeError(f"{n_base_train} base parameters are trainable")
        _log0(f"[micro_engram] {len(self.samples):,} samples, {len(self.plan.bins(0)):,} bins of "
              f"{self.cfg.sequence_len} tokens, {self.plan.per_step} bins per step, {self.total_steps} steps; "
              f"no-grad prefix through layer {self.first_trained if self.cfg.no_grad_prefix else '-'}; "
              f"vocab rows {self.vocab.rows:,} of {self.vocab.V:,} on this GPU (loss chunk {self.vocab.chunk} tokens); "
              f"table gradients: {'sparse (touched rows only)' if self.rows.sparse else 'dense'}")
        if self.device.type == "cuda":
            _log0(f"[micro_engram] after setup: {torch.cuda.memory_allocated(self.device) / 2**30:.2f} GiB allocated "
                  f"on GPU {self.local}")

    # ------------------------------------------------------------------ one step
    def _micro_batch(self, bins):
        b = collate(self.samples, bins, self.cfg.sequence_len, self.pad_id)
        return {k: v.to(self.device, non_blocking=True) for k, v in b.items()}

    def forward_loss(self, batch, scale):
        """Sum of this GPU's token losses for one micro-batch; backward of loss * scale."""
        ids, pos, labels = batch["input_ids"], batch["position_ids"], batch["labels"]
        if ids.shape[0] > 1:
            # One row: transformers' FA2 only uses document-aware (varlen) attention for a batch of
            # one row (_is_packed_sequence: batch_size != 1 -> not packed); with several rows the
            # sliding layers would attend across the documents packed in a row. Every row starts
            # a document (position 0) and labels never cross rows, so this changes nothing else.
            ids, pos, labels = (t.reshape(1, -1) for t in (ids, pos, labels))
        # an engram that has not trained yet is a no-op: skip it (no ids -> its hook returns the layer's output)
        self.ctx["ids"], self.ctx["pos"] = (ids, pos) if self.engram_on else (None, None)
        emb = self.vocab.embed_grad(ids) if self.emb_training else self.vocab.embed(ids)
        if self.tokens_training:
            # Every GPU must run the same backward (FSDP gathers each layer's weights in it): the
            # input always needs a gradient while the rows train, whether or not this GPU's
            # micro-batch holds a new token (a GPU skipping the layers' backward would hang the others)
            if not emb.requires_grad:
                emb = emb.detach().requires_grad_(True)
            # the new tokens' input rows from the fp32 parameter (same values as the shard, with autograd)
            m = self.tok_map[ids]
            sel = m >= 0
            if bool(sel.any()):
                new = self.tok_rows[m.clamp_min(0)].to(emb.dtype)
                if self.vocab.embed_scale is not None:
                    new = new * torch.tensor(self.vocab.embed_scale, dtype=emb.dtype, device=emb.device)
                emb = torch.where(sel.unsqueeze(-1), new, emb)
        kw = {}
        if getattr(self.text, "hidden_size_per_layer_input", 0):
            with torch.no_grad():
                kw["per_layer_inputs"] = self.text.get_per_layer_inputs(ids)
        off = self.offload.context() if self.offload else _null()
        prefix = (self.cfg.no_grad_prefix and self.engram_training and not self.lora_training
                  and not self.tokens_training and not self.emb_training)
        with off, M.grad_from_layer(self.text, self.first_trained, prefix):
            out = self.text(inputs_embeds=emb, position_ids=pos, attention_mask=None, use_cache=False, **kw)
        h = out.last_hidden_state.reshape(-1, out.last_hidden_state.shape[-1])
        total, _ = self.vocab.loss_sum(h, labels.reshape(-1))
        (total * scale).backward()
        if self.offload:
            self.offload.end_step()
        self.ctx["ids"] = self.ctx["pos"] = None
        return total.detach()

    def _set_phase(self):
        """What trains in this step (train_phases), and switch the parts accordingly."""
        active = self.cfg.phase_at(self._epoch_pos()) & self.cfg.parts()
        for part in sorted(active):
            self.part_start.setdefault(part, self.global_step)
        self.lora_training = "lora" in active and bool(self.lora)
        self.tokens_training = "tokens" in active and self.tok_rows is not None
        self.emb_training = "embeddings" in active and self.vocab_opt is not None
        self.engram_training = "engram" in active
        L.set_trainable(self.lora, self.lora_training)
        for p in self.engram_train_params:
            p.requires_grad_(self.engram_training)
        self.engram_on = self.engram_training or "engram" in self.part_start or self.has_init
        return active

    # defaults for code that calls forward_loss without a step (tests)
    lora_training, engram_training, engram_on, tokens_training, emb_training = False, True, True, False, False

    def train_step(self, micro):
        """One optimizer step over the gradient_accumulation_steps micro-batches."""
        active = self._set_phase()
        self._tokens_begin()
        batches = [self._micro_batch(b) for b in micro]
        count = torch.stack([(b["labels"] != -100).sum() for b in batches]).sum().float()
        if self.world > 1:
            dist.all_reduce(count)
        count = count.clamp_min(1)
        # the row tables and the dense all-reduce average over GPUs: x world keeps the
        # gradient that of the per-token mean over the whole step
        scale = self.world / count
        loss = torch.zeros((), device=self.device)
        for b in batches:
            loss += self.forward_loss(b, scale)
        if self.world > 1:
            dist.all_reduce(loss)
        mean = float(loss / count)
        out = {"loss": mean, "ppl": math.exp(min(mean, 50.0)), "tokens": int(count)}
        if self.phased:
            out["phase"] = "+".join(sorted(active))
        if self.engram_training:
            if self.world > 1:
                self._reduce_dense()
            dense_norm = torch.nn.utils.clip_grad_norm_(self.dense, self.cfg.max_grad_norm or float("inf"))
            table_norm = self.rows.clip(self.cfg.max_grad_norm)
            f = self._part_factor("engram", self.global_step) if self.phased else self._lr_factor()
            if self.phased:
                for g in self.dense_opt.param_groups:
                    g["lr"] = self.dense_lr * f
            dense_lr = self.dense_opt.param_groups[0]["lr"]
            lr = self.cfg.learning_rate * f  # the tables: learning_rate, same schedule
            self.dense_opt.step()
            self.rows.step(lr)
            out.update({"grad_norm": float(dense_norm), "table_grad_norm": table_norm, "learning_rate": lr,
                        "dense_lr": dense_lr})
        self.dense_opt.zero_grad(set_to_none=True)
        if self.lora_training:
            if self.world > 1 and dist.get_backend() == "gloo":
                # FSDP2 reduce-scatters with ReduceOp.AVG; gloo sums instead (CPU runs / tests):
                # same gradient as NCCL's average
                for p in self.lora_params:
                    if p.grad is not None:
                        p.grad.div_(self.world)
            norm = L.clip_sharded_(self.lora_params, self.cfg.max_grad_norm, self.device)
            f = self._part_factor("lora", self.global_step)
            lora_lr = self.cfg.lora_lr * f
            for g in self.lora_opt.param_groups:
                g["lr"] = g["base_lr"] * f
            self.lora_opt.step()
            out.update({"lora_grad_norm": float(norm), "lora_lr": lora_lr})
        if self.lora_opt is not None:
            self.lora_opt.zero_grad(set_to_none=True)
        if self.emb_training:
            tok_g = self._tokens_grad() if self.tokens_training else None  # reads the head gradient first
            G = self._embeddings_grad()
            n2 = G.pow(2).sum()
            if self.world > 1:
                dist.all_reduce(n2)
            enorm = float(n2.sqrt())
            mx = self.cfg.max_grad_norm
            if mx and enorm > mx:
                G.mul_(mx / (enorm + 1e-6))
            # fp32 gradient for the bf16 rows: handed over as (rows, values), LazyAdamW's sparse form
            self.vocab.weight.sparse_grad = (torch.arange(G.shape[0], device=G.device), G)
            elr = self.cfg.embedding_lr * self._part_factor("embeddings", self.global_step)
            for gr in self.vocab_opt.param_groups:
                gr["lr"] = elr
            self.vocab_opt.step()
            self.vocab.weight.sparse_grad = None
            del G
            out.update({"embedding_grad_norm": enorm, "embedding_lr": elr})
            if self.tok_rows is not None:
                self._write_new_rows()  # the table step must not move them: their part sets them
        else:
            tok_g = None
        if self.tokens_training:
            self.tok_rows.grad = tok_g if tok_g is not None else self._tokens_grad()
            tnorm = torch.nn.utils.clip_grad_norm_([self.tok_rows], self.cfg.max_grad_norm or float("inf"))
            tlr = self.cfg.tokens_lr * self._part_factor("tokens", self.global_step)
            for gr in self.tok_opt.param_groups:
                gr["lr"] = tlr
            self.tok_opt.step()
            self._write_new_rows()
            out.update({"tokens_grad_norm": float(tnorm), "tokens_lr": tlr})
        self.vocab.dW = self.vocab.dW_rows = None
        if self.tok_rows is not None:
            self.tok_rows.grad = None
        if self.scheduler is not None:
            self.scheduler.step()
        return out

    def _lr_factor(self):
        """Where the schedule is now (warmup, decay, ...), as a multiple of the base LR."""
        return self.scheduler.lr_lambdas[0](self.scheduler.last_epoch)

    def _reduce_dense(self):
        grads = [p.grad for p in self.dense if p.grad is not None]
        if not grads:
            return
        flat = torch.cat([g.reshape(-1).float() for g in grads])
        dist.all_reduce(flat)
        flat /= self.world
        k = 0
        for g in grads:
            n = g.numel()
            g.copy_(flat[k:k + n].view_as(g))
            k += n

    # ------------------------------------------------------------------ loop
    def train(self):
        cfg = self.cfg
        self._maybe_resume()
        if self.rank == 0:
            os.makedirs(cfg.output_dir, exist_ok=True)
            write_config(build_config(self.base_conf, self.slots, lambda s: None), cfg.output_dir)
            self._init_wandb()
        t_last, toks = time.time(), 0
        self.pbar = None
        saved = None
        if self.rank == 0:
            from tqdm import tqdm

            self.pbar = tqdm(total=self.total_steps, initial=self.global_step, dynamic_ncols=True, unit="step",
                             bar_format="{percentage:3.0f}%|{bar}| {n}/{total} [{elapsed}<{remaining}, {rate_inv_fmt}]")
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
                ppl = logs["ppl"]
                stats = (f"loss {logs['loss']:.4f}  ppl {ppl:.0f}" if ppl >= 100 else
                         f"loss {logs['loss']:.4f}  ppl {ppl:.2f}")
                # lr / epoch are in the JSON line above; the bar shrinks to fit, the numbers stay
                self.pbar.bar_format = ("{percentage:3.0f}%|{bar}| {n}/{total} [{elapsed}<{remaining}, "
                                        "{rate_inv_fmt}]  " + stats)
                self.pbar.refresh()
            if self.global_step % cfg.logging_steps == 0 or self.global_step == self.total_steps:
                dt = time.time() - t_last
                logs.update(self._memory())
                logs.update(self._engram_logs())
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
            self.pbar = None
        if saved != self.global_step:
            self.save_checkpoint()
        with self._engram_flags():
            self.rows.save(os.path.join(cfg.output_dir, ROWS_DIR))
        if self.tok_rows is not None and self.rank == 0:
            self._save_new_rows(cfg.output_dir)
        if self.vocab_opt is not None:
            self._save_table(cfg.output_dir)
        if self.lora:
            L.save_adapter(self.lora, cfg.output_dir, self.text_prefix, cfg, self.rank)
            _log0(f"[micro_engram] LoRA adapter (PEFT format): {cfg.output_dir}/{L.ADAPTER_WEIGHTS}; merge it "
                  f"into the base with merge_lora.py, then serve the merged model with this engram")
        if self.rank == 0:
            write_config(build_config(self.base_conf, self.slots, lambda s: ROWS_DIR), cfg.output_dir)
            _log0(f"[micro_engram] done: {cfg.output_dir}/{ROWS_DIR} holds the engram; serve it with "
                  f"--additional-config '{{\"micro_engram\": \"{cfg.output_dir}/{CONFIG_NAME}\"}}'")
            if self.wandb:
                self.wandb.finish()

    def _profiled_step(self, micro):
        """One step under torch.profiler (every rank records; rank 0 writes the files):
        output_dir/profile/rank0_step<N>.json (chrome://tracing or https://ui.perfetto.dev) and a
        table of the top CUDA kernels in profile/rank0_step<N>.txt."""
        from torch.profiler import ProfilerActivity, profile

        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if self.device.type == "cuda" else [])
        with profile(activities=acts, record_shapes=False) as prof:
            logs = self.train_step(micro)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        if self.rank == 0:
            folder = os.path.join(self.cfg.output_dir, "profile")
            os.makedirs(folder, exist_ok=True)
            base = os.path.join(folder, f"rank0_step{self.global_step + 1}")
            try:
                prof.export_chrome_trace(base + ".json")
                key = "cuda_time_total" if self.device.type == "cuda" else "cpu_time_total"
                with open(base + ".txt", "w") as f:
                    f.write(prof.key_averages().table(sort_by=key, row_limit=40))
                LOG.warning(f"[micro_engram] profile written: {base}.txt (top kernels), {base}.json (timeline)")
            except Exception as e:  # noqa: BLE001
                LOG.warning(f"[micro_engram] writing the profile failed (training continues): {e}")
        return logs

    def _memory(self):
        if self.device.type != "cuda":
            return {}
        m = torch.tensor([torch.cuda.max_memory_allocated(self.device), torch.cuda.max_memory_reserved(self.device)],
                         dtype=torch.float64, device=self.device) / 2**30
        allm = [torch.zeros_like(m) for _ in range(self.world)]
        dist.all_gather(allm, m)
        allm = torch.stack(allm)
        return {"mem_peak_alloc_gib": round(float(allm[:, 0].max()), 2),
                "mem_peak_reserved_gib": round(float(allm[:, 1].max()), 2),
                "mem_peak_alloc_per_gpu": [round(float(x), 2) for x in allm[:, 0]]}

    def _engram_logs(self):
        out = {}
        stats_every = self.cfg.micro_engram_stats_steps
        gates = [s.engram.pop_gate_stats() for s in self.slots]
        if self.rank != 0 or not stats_every or self.global_step % stats_every:
            return out
        for s, gate in zip(self.slots, gates):
            if s.frozen:
                continue
            try:
                st = module_stats(s.engram)
                if gate is not None:
                    st["engram/gate_mean"], st["engram/gate_saturated"] = gate
            except Exception as e:  # noqa: BLE001  -- stats must not stop a run
                LOG.warning(f"[micro_engram] stats failed: {e}")
                continue
            if len(self.slots) > 1:
                st = {k.replace("engram/", f"engram_L{s.layer}/", 1): v for k, v in st.items()}
            out.update(st)
        return out

    def _log(self, logs):
        if self.rank != 0:
            return
        line = json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in logs.items()})
        if getattr(self, "pbar", None) is not None:
            self.pbar.write(line)  # above the progress bar
        else:
            print(line, flush=True)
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
        """checkpoint-N (resumable, rotated); `keep` = an epoch mark: also its engram in kept/ for good."""
        cfg = self.cfg
        folder = os.path.join(cfg.output_dir, f"checkpoint-{self.global_step}")
        with self._engram_flags():
            self.rows.save(os.path.join(folder, ROWS_DIR), os.path.join(folder, ROWS_OPTIM_DIR))
        if self.lora:
            L.save_adapter(self.lora, folder, self.text_prefix, cfg, self.rank)
            self._lora_dcp("save", os.path.join(folder, LORA_DCP))
        os.makedirs(folder, exist_ok=True)
        if self.tok_rows is not None and self.rank == 0:
            self._save_new_rows(folder)
        if self.vocab_opt is not None:
            self._save_table(folder)
            torch.save(self.vocab_opt.state_dict(), os.path.join(folder, VOCAB_OPTIM.format(self.rank)))
        torch.save({"cpu": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None},
                   os.path.join(folder, RNG_FILE.format(self.rank)))
        dist.barrier()  # every rank's files are on disk before rank 0 marks the checkpoint complete
        if self.rank == 0:
            torch.save({"dense_optimizer": self.dense_opt.state_dict(),
                        "tokens_optimizer": self.tok_opt.state_dict() if self.tok_opt is not None else None,
                        "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
                        "rng": torch.get_rng_state()}, os.path.join(folder, DENSE_FILE))
            write_config(build_config(self.base_conf, self.slots, lambda s: ROWS_DIR), folder)
            write_config(build_config(self.base_conf, self.slots,
                                      lambda s: f"checkpoint-{self.global_step}/{ROWS_DIR}"), cfg.output_dir)
            with open(os.path.join(folder, STATE_FILE), "w") as f:
                json.dump({"global_step": self.global_step, "epoch": self.epoch, "step_in_epoch": self.step_in_epoch,
                           "total_steps": self.total_steps, "trainer": "micro_engram.train",
                           "part_start": self.part_start, "lora": bool(self.lora)}, f, indent=2)
            fsync_tree(folder)  # on disk before an older checkpoint is deleted (power loss)
            if keep is not None:
                d = keep_checkpoint(folder, cfg.output_dir, keep, self.global_step,
                                    RESUME_ONLY + (ROWS_OPTIM_DIR, DENSE_FILE, LORA_DCP)
                                    + tuple(RNG_FILE.format(r) for r in range(self.world))
                                    + tuple(VOCAB_OPTIM.format(r) for r in range(self.world)))
                _log0(f"[micro_engram] kept for good (no optimizer state): {d}")
            self._rotate()
        dist.barrier()
        _log0(f"[micro_engram] saved {folder}")

    def _rotate(self):
        limit = self.cfg.save_total_limit
        if not limit:
            return
        import glob
        import re

        done = sorted((int(m.group(1)), c) for c in glob.glob(os.path.join(self.cfg.output_dir, "checkpoint-*"))
                      if (m := re.search(r"checkpoint-(\d+)$", c)) and os.path.isfile(os.path.join(c, STATE_FILE)))
        for _, c in done[:-limit]:
            shutil.rmtree(c, ignore_errors=True)

    def _maybe_resume(self):
        from ..weights import latest_checkpoint

        cfg = self.cfg
        ckpt = cfg.resume_from_checkpoint
        if ckpt is None and cfg.auto_resume_from_checkpoints and os.path.isdir(cfg.output_dir):
            ckpt = latest_checkpoint(cfg.output_dir)
        if not ckpt:
            return
        with open(os.path.join(ckpt, STATE_FILE)) as f:
            st = json.load(f)
        if st.get("trainer") != "micro_engram.train":
            raise ValueError(f"{ckpt} was written by another trainer (Axolotl?): start from it with "
                             f"micro_engram_init_from instead of resuming")
        if bool(st.get("lora")) != bool(self.lora):
            raise ValueError(f"{ckpt} was trained {'with' if st.get('lora') else 'without'} a LoRA adapter, this "
                             f"run {'has' if self.lora else 'has no'} adapter: resume with the same setup")
        with self._engram_flags():
            n, opt = self.rows.load(os.path.join(ckpt, ROWS_DIR), os.path.join(ckpt, ROWS_OPTIM_DIR))
        self._load_dense(os.path.join(ckpt, ROWS_DIR))
        blob = torch.load(os.path.join(ckpt, DENSE_FILE), map_location="cpu", weights_only=False)
        self.dense_opt.load_state_dict(blob["dense_optimizer"])
        if self.lora:
            self._lora_dcp("load", os.path.join(ckpt, LORA_DCP))
        if self.vocab_opt is not None:
            if not os.path.isfile(os.path.join(ckpt, BASE_PARAMS.format(self.rank) + ".json")):
                raise ValueError(f"{ckpt} has no trained table: it was trained without embedding_lr")
            self._load_table(ckpt)
            vo = os.path.join(ckpt, VOCAB_OPTIM.format(self.rank))
            if os.path.isfile(vo):
                self.vocab_opt.load_state_dict(torch.load(vo, map_location=self.device, weights_only=False))
        if self.tok_rows is not None:
            if not os.path.isfile(os.path.join(ckpt, NEW_ROWS_FILE)):
                raise ValueError(f"{ckpt} has no {NEW_ROWS_FILE}: it was trained without tokens_lr")
            self._load_new_rows(ckpt)
            if blob.get("tokens_optimizer"):
                self.tok_opt.load_state_dict(blob["tokens_optimizer"])
        self.part_start = {k: int(v) for k, v in (st.get("part_start") or {}).items()}
        rng = os.path.join(ckpt, RNG_FILE.format(self.rank))
        if os.path.isfile(rng):  # the bf16 stochastic rounding draws from these: same noise as without the stop
            r = torch.load(rng, map_location="cpu", weights_only=False)
            torch.set_rng_state(r["cpu"])
            if r.get("cuda") is not None and self.device.type == "cuda":
                torch.cuda.set_rng_state(r["cuda"], self.device)
        self.global_step, self.epoch, self.step_in_epoch = st["global_step"], st["epoch"], st["step_in_epoch"]
        if cfg.micro_engram_lr_epoch_decay or self.phased:  # epochs count from here (the dataset may have changed)
            self.epoch_of.resume(self.global_step, self.epoch, self.step_in_epoch)
        if self.scheduler is not None:
            self.scheduler.load_state_dict(blob["scheduler"])
            # the YAML's LRs win over the checkpoint's (so they can be changed when resuming)
            self.scheduler.base_lrs = [self.dense_lr]
            for g in self.dense_opt.param_groups:
                g["initial_lr"] = self.dense_lr
                g["lr"] = self.dense_lr * self._lr_factor()
        if st.get("total_steps") not in (None, self.total_steps):
            _log0(f"[micro_engram] resume: the run now has {self.total_steps} steps (checkpoint said "
                  f"{st['total_steps']}); the LR schedule follows the new count")
        _log0(f"[micro_engram] resumed from {ckpt}: step {self.global_step}, epoch {self.epoch} "
              f"(+{self.step_in_epoch} steps), {n} tables" + ("" if opt else ", NO table optimizer state"))

    def _save_table(self, folder):
        """This GPU's rows of the trained table in merge_lora.py's trained-base-params format (one file
        per GPU, its first row in the .json): the merge replaces the whole tensor (tied head included)."""
        from safetensors.torch import save_file

        os.makedirs(folder, exist_ok=True)
        name = f"{self.text_prefix}embed_tokens.weight"
        base = os.path.join(folder, BASE_PARAMS.format(self.rank))
        save_file({name: self.vocab.weight.detach().contiguous().cpu()}, base + ".safetensors", metadata={"format": "pt"})
        with open(base + ".json", "w") as f:
            json.dump({"world": self.world, "params": {name: {"start": self.vocab.start,
                                                              "global_shape": [self.vocab.V, self.vocab.d]}},
                       "trained_by": "micro_engram.train"}, f)

    def _load_table(self, folder):
        from safetensors.torch import load_file

        base = os.path.join(folder, BASE_PARAMS.format(self.rank))
        with open(base + ".json") as f:
            info = json.load(f)
        if int(info["world"]) != self.world:
            raise ValueError(f"{folder}: the table was saved by {info['world']} GPUs, this run has {self.world}: "
                             "resume with the same GPU count")
        t = next(iter(load_file(base + ".safetensors").values()))
        with torch.no_grad():
            self.vocab.weight.copy_(t.to(self.vocab.weight.device, self.vocab.weight.dtype))

    def _save_new_rows(self, folder):
        from safetensors.torch import save_file

        os.makedirs(folder, exist_ok=True)
        save_file({"ids": self.tok_ids.cpu(), "rows": self.tok_rows.detach().float().cpu().contiguous()},
                  os.path.join(folder, NEW_ROWS_FILE),
                  metadata={"tensor": f"{self.text_prefix}embed_tokens.weight", "tied": "true",
                            "trained_by": "micro_engram.train"})

    def _load_new_rows(self, folder):
        from safetensors.torch import load_file

        sd = load_file(os.path.join(folder, NEW_ROWS_FILE))
        if not torch.equal(sd["ids"].to(self.tok_ids.device), self.tok_ids):
            raise ValueError(f"{folder}: the checkpoint's new-token ids differ from this run's tribe_tokens.json")
        with torch.no_grad():
            self.tok_rows.copy_(sd["rows"].to(self.tok_rows.device))
        self._write_new_rows()

    def _lora_dcp(self, how, folder):
        """The adapter's shards + its AdamW state, through torch.distributed.checkpoint (any rank
        layout reads back; collective)."""
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict, set_optimizer_state_dict

        state = {"lora": {n: p for n, p in self.lora_named},
                 "optim": get_optimizer_state_dict(self.text, self.lora_opt)}
        if how == "save":
            dcp.save(state, checkpoint_id=folder)
            return
        dcp.load(state, checkpoint_id=folder)
        set_optimizer_state_dict(self.text, self.lora_opt, state["optim"])

    def _load_dense(self, folder):
        """Key/value/gate/scales of the trained engrams from a micro_engram_rows checkpoint."""
        from ..weights import load_engram_weights

        for s in self.slots:
            if s.frozen:
                continue
            sd = {k: v for k, v in load_engram_weights(folder, layer=s.layer).items() if not k.startswith("tables.")}
            tables_missing = {f"tables.{k}.weight" for k in range(len(s.engram.row_shards))}
            res = s.engram.load_state_dict(sd, strict=False)
            bad = [k for k in res.missing_keys if k not in tables_missing and k != "mults"] + list(res.unexpected_keys)
            if bad:
                raise ValueError(f"[micro_engram] resume: engram at layer {s.layer} does not match {folder}: {bad[:10]}")


def _local_numel(p):
    """Elements this GPU holds (a sharded DTensor's numel() is the whole tensor's)."""
    return p.to_local().numel() if hasattr(p, "to_local") else p.numel()


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def main(argv=None):
    import argparse

    from .config import load_config

    ap = argparse.ArgumentParser(description="Train micro_engram on a frozen base (torchrun -m micro_engram.train cfg.yaml)")
    ap.add_argument("config")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    import warnings

    # The text model's output is only read (reshape + detach in the loss), never changed in place,
    # so FSDP2's pre-backward hook on it stays intact; the warning is about in-place ops only.
    warnings.filterwarnings("ignore", message=r"FSDP2-wrapped module .* returned a view tensor")
    if os.environ.get("RANK", "0") != "0":  # one copy of the setup log, from rank 0; errors from all
        logging.getLogger("micro_engram").setLevel(logging.ERROR)
    cfg = load_config(args.config)
    t = Trainer(cfg)
    try:
        t.build()
        t.train()
    except BaseException:
        # Print the error NOW and exit hard: destroy_process_group() would wait for the other
        # GPUs, which are stuck in a collective this rank never reaches, so the error would never
        # show and the run would hang. Exiting lets torchrun stop the others.
        import sys
        import traceback

        rank = os.environ.get("RANK", "?")
        print(f"\n[micro_engram] rank {rank} FAILED:", file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.stderr.flush()
        if torch.cuda.is_available():
            dev = torch.cuda.current_device()
            print(f"[micro_engram] rank {rank}: {torch.cuda.memory_allocated(dev) / 2**30:.2f} GiB allocated, "
                  f"{torch.cuda.memory_reserved(dev) / 2**30:.2f} GiB reserved", file=sys.stderr, flush=True)
        os._exit(1)
    if dist.is_initialized():
        dist.destroy_process_group()
