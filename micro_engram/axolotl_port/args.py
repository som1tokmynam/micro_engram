"""Config keys of the micro_engram Axolotl port plugin (merged into Axolotl's config schema)."""
from typing import Optional

from pydantic import BaseModel


class QLoRAPortArgs(BaseModel):
    # item 5: profile this optimizer step (1-based; 3 = after the optimizer state exists).
    qlora_port_profile_step: Optional[int] = None
    # item 1: global layers probe each call for packed rows (not Axolotl's static sample_packing).
    qlora_port_dynamic_packing: Optional[bool] = True
    # item 1: right padding continues the last document's position_ids instead of restarting at 0.
    qlora_port_continue_pad_positions: Optional[bool] = True
    # item 3 (minor): a packed document's first token is not the previous document's target.
    qlora_port_mask_cross_doc_targets: Optional[bool] = True
    # item 2: no model-built mask for the global layers, so packed rows reach the Triton kernel.
    qlora_port_unmask_global_layers: Optional[bool] = True
    # item 3: per-token loss over the whole step (Trainer gets num_items_in_batch).
    qlora_port_token_loss: Optional[bool] = True
    # item 3 across GPUs (opt-in): per-token mean over all GPUs (Axolotl forces this off).
    qlora_port_average_tokens_across_devices: Optional[bool] = False
    # LR schedule (opt-in): warmup, then LR x this factor at the start of every epoch (e.g. 0.5).
    # Same as micro_engram.train's micro_engram_lr_epoch_decay; replaces lr_scheduler.
    qlora_port_lr_epoch_decay: Optional[float] = None
    # item 6: a failing rank prints its traceback and exits instead of hanging in NCCL.
    qlora_port_fail_fast: Optional[bool] = True
    # Ricursive (remote code): packed rows on FlashAttention-2 varlen, documents isolated.
    qlora_port_ricursive_varlen: Optional[bool] = True
    # Ricursive: training loss over chunks of this many tokens (no full [S, vocab] logits). 0 = off.
    qlora_port_ricursive_loss_chunk: Optional[int] = 1024
    # Ricursive: clamp -> silu -> mul of the MLP as one fused Triton kernel (fwd + bwd).
    qlora_port_ricursive_fused_mlp: Optional[bool] = True
    # Any model: PEFT LoRA's "* scaling" and "+ result" folded into one addmm (no clone/mul/add passes).
    qlora_port_fused_lora: Optional[bool] = True
    # Ricursive: RMSNorm (layer norms + per-head Q/K norms) as one fused Triton kernel (fwd + bwd).
    qlora_port_ricursive_fused_rmsnorm: Optional[bool] = True
    # FSDP2: embed_tokens / lm_head as FSDP units of their own + vocab-parallel loss, so neither
    # sits whole on every GPU for the step (opt-in; untied, frozen heads only).
    qlora_port_vocab_parallel_head: Optional[bool] = False
    # Ricursive: train the 80 value_res_lambda scalars (own LR via lr_groups, weight_decay 0).
    qlora_port_train_value_res_lambda: Optional[bool] = False
    # Train the input embeddings (fp32, sharded with qlora_port_vocab_parallel_head; LR: embedding_lr).
    qlora_port_train_embeddings: Optional[bool] = False
    # Train the output head (fp32; with qlora_port_vocab_parallel_head its gradient comes from the
    # vocab-parallel loss, sharded 1/world). Needed for new tokens the model must generate. LR: embedding_lr
    # (Axolotl's embedding group also takes *lm_head*).
    qlora_port_train_lm_head: Optional[bool] = False
