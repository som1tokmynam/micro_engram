"""YAML config of micro_engram.train.

Same key names as the Axolotl configs the engram used to train with, so an existing
YAML works after deleting the placeholder-LoRA lines. Keys that only meant something
to Axolotl are accepted and listed in one warning; any other unknown key is an error
(nothing is silently ignored).
"""
import logging
import os
from typing import Any, Dict, List, Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from ..args import MicroEngramArgs

LOG = logging.getLogger("micro_engram.train")

# Axolotl keys with no meaning here: accepted, listed in one warning line
IGNORED_KEYS = {
    "plugins", "strict", "tokenizer_type", "trust_remote_code", "bf16", "fp16", "save_safetensors",
    "eval_strategy", "freeze_mm_modules", "pad_to_sequence_len", "micro_engram_save_trainable_only",
    "micro_engram_save_steps", "train_on_inputs", "fsdp", "eval_sample_packing", "special_tokens",
    "chat_template", "flash_attention", "sdp_attention", "xformers_attention", "fsdp_version",
    # Axolotl's fused LoRA kernels (this trainer has its own LoRA path)
    "lora_mlp_kernel", "lora_qkv_kernel", "lora_o_kernel",
}
# The micro_engram Axolotl plugin's switches: built in here (vocab-parallel head, per-token loss over
# all GPUs); its trainable embeddings / head are embedding_lr here
PORT_PREFIX = "qlora_port_"
IGNORED_FSDP_KEYS = {
    "sync_module_states", "auto_wrap_policy", "transformer_layer_cls_to_wrap", "state_dict_type",
    "fsdp_version", "use_orig_params", "limit_all_gathers",
}
# Fused-loss switches: micro_engram.train always uses its own chunked vocab-parallel loss
# (full logits never exist), so these are accepted and have nothing to switch
LOSS_KEYS = {"cut_cross_entropy", "liger_cross_entropy", "liger_fused_linear_cross_entropy",
             "chunked_cross_entropy", "chunked_cross_entropy_num_chunks"}
# The placeholder QLoRA a 4-bit base needed under Axolotl (rank 1, unfrozen_parameters): gone, and must not
# come back. A real LoRA (adapter: lora / qlora, lora_r >= 2) trains next to the engram (train.lora).
LORA_KEYS = {"unfrozen_parameters"}
LORA_PREFIX = ("lora_", "peft_")
LORA_KNOWN = {"lora_r", "lora_alpha", "lora_dropout", "lora_target_modules", "lora_target_linear", "lora_lr",
              "lora_lr_epoch_decay", "peft_use_rslora", "lora_fan_in_fan_out"}


class LrGroup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    modules: List[str]
    lr: float


class PhaseConfig(BaseModel):
    """One part of train_phases: until (fractional) epoch `until_epoch`, train what `train` lists."""
    model_config = ConfigDict(extra="forbid")
    until_epoch: float
    train: List[Literal["lora", "engram", "tokens", "embeddings"]]


class DatasetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str
    type: Literal["completion", "chat_template"]
    field: Optional[str] = None                       # completion: text field (default "text")
    field_messages: Optional[str] = None              # chat: list of turns (default "messages")
    message_property_mappings: Optional[Dict[str, str]] = None  # {role: "from", content: "value", ...}
    roles: Optional[Dict[str, List[str]]] = None      # our role -> names used in the file
    roles_to_train: Optional[List[str]] = None        # chat: default ["assistant"]
    split: Optional[str] = None                       # accepted for compatibility; .jsonl only has "train"
    ds_type: Optional[str] = None


class FsdpConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    offload_params: bool = False
    cpu_ram_efficient_loading: bool = False
    reshard_after_forward: bool = True
    activation_checkpointing: Optional[bool] = None   # refused: use gradient_checkpointing (owner: FSDP AC OOMs)

    @model_validator(mode="before")
    @classmethod
    def _drop_ignored(cls, data):
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if k not in IGNORED_FSDP_KEYS}
        return data


class TrainConfig(MicroEngramArgs):
    model_config = ConfigDict(extra="forbid")

    # --- model ---
    base_model: str
    tokenizer_config: Optional[str] = None
    load_in_4bit: bool = False
    attn_implementation: Literal["sdpa", "flash_attention_2", "eager"] = "sdpa"
    gemma4_hybrid_attn_impl: bool = False             # FA2 on sliding layers, packed SDPA on the 512-dim globals
    large_head_attention: Optional[Literal["sdpa", "auto", "triton_flash"]] = None
    flash_attn_d512: Optional[bool] = None            # old name: true -> large_head_attention: auto
    fused_attn_kernel: bool = True                    # Gemma 4 fused q/k/v norm + RoPE (Axolotl always used it)
    liger_rms_norm: bool = False
    liger_layer_norm: bool = False                    # Gemma 4 has no LayerNorm in the text model: no-op
    liger_glu_activation: bool = False
    liger_rope: bool = False                          # covered by fused_attn_kernel; must stay off
    tf32: bool = False

    # --- data ---
    datasets: List[DatasetConfig]
    sequence_len: int = 2048
    sample_packing: bool = True
    dataset_prepared_path: Optional[str] = None
    axolotl_prepared_dataset: Optional[str] = None    # read an Axolotl prepared dataset folder as-is (exact parity)
    dataset_num_proc: Optional[int] = None
    chat_template_jinja: Optional[str] = None         # file path or the template itself
    chat_template_kwargs: Optional[Dict[str, Any]] = None
    eot_tokens: Optional[List[str]] = None            # end-of-turn tokens trained with the assistant turn
    shuffle_each_epoch: bool = True                   # bins reshuffled every epoch (seed + epoch)

    # --- training ---
    output_dir: str
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    num_epochs: float = 1
    max_steps: Optional[int] = None
    learning_rate: float = 1e-3                       # engram tables (and everything, without micro_engram_dense_lr)
    micro_engram_dense_lr: Optional[float] = None     # key/value/gates/scales; same schedule; default learning_rate
    micro_engram_train_scales: bool = True            # false: scalar_sqrt's gate norm scales stay as they are (1.0 if new)
    lr_scheduler: Literal["constant", "constant_with_warmup", "cosine", "linear",
                          "warmup_stable_decay"] = "constant_with_warmup"
    lr_scheduler_kwargs: Optional[Dict[str, Any]] = None
    cosine_min_lr_ratio: Optional[float] = None
    warmup_ratio: Optional[float] = None
    warmup_steps: Optional[int] = None
    weight_decay: float = 0.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    optimizer: Optional[str] = None                   # key/value/scales: AdamW (fused when on CUDA)
    seed: int = 42
    gradient_checkpointing: bool = True
    gradient_checkpointing_kwargs: Optional[Dict[str, Any]] = None
    activation_offloading: bool = False
    no_grad_prefix: bool = True                       # layers before the first trained engram run without autograd
    sharded_vocab: bool = True                        # embedding/lm_head rows split across GPUs (vocab-parallel loss)
    sparse_row_grads: bool = True                     # lazy_adam/rowwise_adam: keep only touched rows' gradients
    loss_chunk_tokens: int = 2048                     # tokens per chunk of the fused loss
    fsdp_config: FsdpConfig = FsdpConfig()

    # --- LoRA (optional): a real adapter on the decoder layers, trained next to the engram ---
    adapter: Optional[Literal["lora", "qlora"]] = None  # qlora = lora on a load_in_4bit base (same here)
    lora_r: Optional[int] = None
    lora_alpha: Optional[float] = None
    lora_dropout: float = 0.0
    lora_target_modules: Optional[Union[List[str], str]] = None  # names (q_proj...) or one regex; default q/k/v/o/gate/up/down
    lora_target_linear: Optional[bool] = None         # Axolotl's switch: the default targets already are every linear
    peft_use_rslora: bool = False                     # scale alpha / sqrt(r) instead of alpha / r
    lora_lr: Optional[float] = None                   # the adapter's LR (learning_rate stays the engram tables')
    lora_lr_epoch_decay: Optional[float] = None       # LR x this at each epoch of the adapter; default micro_engram_lr_epoch_decay
    # New-token rows (tribe_tokens.py add): only those rows of the tied embedding / head train, fp32,
    # input and output side together. Off unless tokens_lr is set.
    # Axolotl-style LR groups for the LoRA: an adapter whose module name contains one of `modules`
    # trains at `lr` (same schedule), e.g. the global-attention layers
    lr_groups: Optional[List["LrGroup"]] = None
    tokens_lr: Optional[float] = None
    tokens_lr_epoch_decay: Optional[float] = None    # default micro_engram_lr_epoch_decay
    new_tokens: Optional[str] = None                  # tribe_tokens.json (default: the tokenizer folder's)
    # The whole tied embedding / head (every row, input and output side), bf16 with stochastic
    # rounding, row-wise Adam. With tokens_lr the new rows keep their own LR. Off unless set.
    embedding_lr: Optional[float] = None
    embedding_lr_epoch_decay: Optional[float] = None  # default micro_engram_lr_epoch_decay
    # What trains when, in (fractional) epochs of the data, e.g.
    #   [{until_epoch: 1.0, train: [lora]}, {until_epoch: 1.3, train: [engram]}, {until_epoch: 3.0, train: [lora, engram]}]
    # A part that is not trained still acts (frozen); an engram that has not trained yet (and has no
    # init_from) is skipped. Each part warms up when it first trains and its epoch decay counts from
    # there. Unset: everything configured trains for the whole run.
    train_phases: Optional[List[PhaseConfig]] = None

    # --- checkpoints / logging ---
    save_steps: Optional[int] = None
    save_total_limit: Optional[int] = None
    keep_every_epochs: Optional[float] = None         # 0.2: at every 20% of an epoch also keep the engram for good
                                                      # in output_dir/kept/ (no optimizer state; never rotated)
    auto_resume_from_checkpoints: bool = True
    resume_from_checkpoint: Optional[str] = None
    logging_steps: int = 1
    profile_step: Optional[int] = None               # profile this step (torch.profiler) -> output_dir/profile/
    wandb_project: Optional[str] = None
    wandb_name: Optional[str] = None
    wandb_entity: Optional[str] = None
    wandb_mode: Optional[str] = None

    @model_validator(mode="after")
    def _check(self):
        if self.fsdp_config.activation_checkpointing:
            raise ValueError("fsdp_config.activation_checkpointing is not supported: use gradient_checkpointing: true "
                             "(per-layer non-reentrant checkpointing, as Axolotl's hf implementation)")
        if self.micro_engram_dense_lr is not None and self.micro_engram_dense_lr <= 0:
            raise ValueError("micro_engram_dense_lr must be > 0 (freeze an engram with micro_engram_frozen instead)")
        if self.keep_every_epochs is not None and self.keep_every_epochs <= 0:
            raise ValueError("keep_every_epochs must be > 0 (0.2 = every 20% of an epoch)")
        if self.liger_rope:
            raise ValueError("liger_rope: Gemma 4 RoPE is already fused with the q/k norms (fused_attn_kernel)")
        kw = self.gradient_checkpointing_kwargs or {}
        if kw.get("use_reentrant"):
            raise ValueError("gradient_checkpointing_kwargs.use_reentrant must be false (frozen inputs get no grads)")
        if self.micro_engram_sharding not in (None, "rows"):
            raise ValueError("micro_engram_sharding must be rows (or unset, which means rows here)")
        if self.adapter:
            if not self.lora_r or self.lora_r < 2:
                raise ValueError("adapter: lora needs lora_r >= 2 (a rank-1 placeholder LoRA is not a thing here: "
                                 "without an adapter micro_engram.train trains the engram on the frozen base)")
            if self.lora_alpha is None or not self.lora_lr:
                raise ValueError("adapter: lora needs lora_alpha and lora_lr (learning_rate is the engram tables' LR)")
        if (self.adapter or self.tokens_lr or self.embedding_lr) and self.lr_scheduler not in ("constant", "constant_with_warmup"):
            raise ValueError("with an adapter / tokens_lr the schedule is warmup + epoch decay per part: "
                             "lr_scheduler must be constant(_with_warmup)")
        if not self.adapter and any(v is not None for v in (self.lora_r, self.lora_lr)):
            raise ValueError("lora_r / lora_lr without adapter: lora")
        if self.train_phases:
            ends = [p.until_epoch for p in self.train_phases]
            if ends != sorted(ends) or len(set(ends)) != len(ends) or ends[0] <= 0:
                raise ValueError(f"train_phases: until_epoch must increase strictly from > 0 (got {ends})")
            parts = {t for p in self.train_phases for t in p.train}
            if "lora" in parts and not self.adapter:
                raise ValueError("train_phases trains lora but no adapter is configured (adapter: lora)")
            if "tokens" in parts and not self.tokens_lr:
                raise ValueError("train_phases trains tokens but tokens_lr is not set")
            if "embeddings" in parts and not self.embedding_lr:
                raise ValueError("train_phases trains embeddings but embedding_lr is not set")
            if any(not p.train for p in self.train_phases):
                raise ValueError("train_phases: every phase must train something")
            unused = sorted(self.parts() - {"engram"} - parts)
            if unused:
                keys = {"lora": "adapter", "tokens": "tokens_lr", "embeddings": "embedding_lr"}
                raise ValueError(f"train_phases never trains {', '.join(unused)}, but "
                                 f"{', '.join(keys[u] for u in unused)} is set: add it to a phase "
                                 f"(e.g. train: [lora, embeddings, tokens]) or remove the setting")
        return self

    def parts(self):
        """What this run can train: {"lora", "engram"}."""
        return ({"engram"} | ({"lora"} if self.adapter else set()) | ({"tokens"} if self.tokens_lr else set())
                | ({"embeddings"} if self.embedding_lr else set()))

    def phase_at(self, epoch_pos):
        """The parts trained at this (fractional) epoch position."""
        if not self.train_phases:
            return self.parts()
        for p in self.train_phases:
            if epoch_pos < p.until_epoch - 1e-9:
                return set(p.train)
        return set(self.train_phases[-1].train)

    @property
    def large_head_policy(self):
        if self.large_head_attention:
            return self.large_head_attention
        return "auto" if self.flash_attn_d512 else "sdpa"

    def get(self, key, default=None):  # dict-style access some shared code uses
        v = getattr(self, key, default)
        return default if v is None else v


def load_config(path_or_dict):
    """TrainConfig from a YAML path (or a dict). Raises on LoRA keys and unknown keys."""
    if isinstance(path_or_dict, dict):
        raw = dict(path_or_dict)
    else:
        with open(path_or_dict, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    lora = sorted(k for k in raw if k in LORA_KEYS or (k.startswith(LORA_PREFIX) and k not in LORA_KNOWN
                                                       and k not in IGNORED_KEYS))
    if lora:
        raise ValueError(
            f"remove {', '.join(lora)}: micro_engram.train loads a 4-bit base directly (load_in_4bit: true), "
            "with no placeholder LoRA (no unfrozen_parameters needed); a real LoRA is adapter: lora + lora_r / "
            "lora_alpha / lora_lr")
    if raw.get("qlora_port_lr_epoch_decay") is not None and raw.get("lora_lr_epoch_decay") is None:
        raw["lora_lr_epoch_decay"] = raw["qlora_port_lr_epoch_decay"]  # the plugin's name for the LoRA's decay
    port = sorted(k for k in raw if k.startswith(PORT_PREFIX))
    if (raw.get("qlora_port_train_embeddings") or raw.get("qlora_port_train_lm_head")) and not raw.get("embedding_lr"):
        raise ValueError("qlora_port_train_embeddings / _lm_head: in micro_engram.train the tied embedding / head "
                         "trains with embedding_lr (and train_phases part 'embeddings'); set embedding_lr")
    if port and os.environ.get("RANK", "0") == "0":
        LOG.warning(f"[micro_engram] {', '.join(port)}: Axolotl plugin switches, built in here (vocab-parallel head, "
                    f"per-token loss over all GPUs; the table trains with embedding_lr)")
    for k in port:
        raw.pop(k)
    if raw.get("lora_fan_in_fan_out"):
        raise ValueError("lora_fan_in_fan_out is not supported")
    raw.pop("lora_fan_in_fan_out", None)
    if raw.get("fsdp_version") not in (None, 2, "2"):
        raise ValueError("only FSDP2 is supported (fsdp_version: 2, or leave it out)")
    first = os.environ.get("RANK", "0") == "0"  # one warning, not one per GPU
    ignored = sorted(k for k in raw if k in IGNORED_KEYS)
    if ignored and first:
        LOG.warning(f"[micro_engram] ignoring Axolotl-only keys: {', '.join(ignored)}")
    loss = sorted(k for k in raw if k in LOSS_KEYS)
    if loss and first:
        LOG.warning(f"[micro_engram] {', '.join(loss)}: not needed, the loss is always fused "
                    f"(chunked, vocab-parallel; no full logits)")
    for k in ignored + loss:
        raw.pop(k)
    if "load_in_8bit" in raw:
        if raw.pop("load_in_8bit"):
            raise ValueError("load_in_8bit is not supported (use load_in_4bit)")
    return TrainConfig(**raw)

