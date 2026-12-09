"""The Axolotl plugin: applies ``patches`` at Axolotl's hooks. Axolotl objects are looked up by
module/attribute name, so this also works on a patched Axolotl build with the same names."""
from __future__ import annotations

import importlib
import logging
import os

from axolotl.integrations.base import BasePlugin

from . import patches

LOG = logging.getLogger("micro_engram.axolotl_port")

_GEMMA4_MODULES = (
    "transformers.models.gemma4.modeling_gemma4",
    "transformers.models.gemma4_unified.modeling_gemma4_unified",
)


def _on(cfg, key):
    v = cfg.get(key) if hasattr(cfg, "get") else getattr(cfg, key, None)
    return True if v is None else bool(v)  # unset -> default on


def _import(name):
    try:
        return importlib.import_module(name)
    except Exception as e:  # noqa: BLE001
        LOG.warning("[qlora_port] cannot import %s: %s", name, e)
        return None


class QLoRAPortPlugin(BasePlugin):
    def get_input_args(self):
        return "micro_engram.axolotl_port.args.QLoRAPortArgs"

    def register(self, cfg):
        import warnings

        # accelerate's gather (the per-step trained-token count with average_tokens_across_devices)
        # still calls the renamed collective; with warnings on "always" it prints once per rank per step
        for name in ("all_gather_into_tensor", "reduce_scatter_tensor"):
            warnings.filterwarnings("ignore", message=rf".*{name}` is deprecated", category=FutureWarning)
        if _on(cfg, "qlora_port_fail_fast") and patches.install_fail_fast():
            LOG.warning("[qlora_port] fail fast: a rank's uncaught error prints and exits (no NCCL hang)")

    def post_model_build(self, cfg, model):
        done = []
        pad, mask = _on(cfg, "qlora_port_continue_pad_positions"), _on(cfg, "qlora_port_mask_cross_doc_targets")
        if pad or mask:
            batching = _import("axolotl.utils.collators.batching")
            if batching is not None and patches.patch_collator(batching.DataCollatorForSeq2Seq, pad, mask):
                done.append("collator: " + ", ".join(
                    s for s, on in (("pads continue position_ids", pad),
                                    ("no cross-document targets", mask)) if on))
        if _on(cfg, "qlora_port_ricursive_varlen") and model is not None:
            from . import ricursive

            n = ricursive.patch_ricursive_varlen(model)
            if n:
                done.append(f"ricursive: {n} attention modules on FlashAttention-2 varlen for packed rows")
                if ricursive._flash_varlen() is None:
                    LOG.warning("[qlora_port] ricursive: flash-attn is not importable; packed rows use the "
                                "slow per-document reference")
                if os.environ.get("RIPPLE_MLP_CHUNK") is None:
                    # the model's inference-time MLP row chunking re-dequantizes the 4-bit MLP weights
                    # per chunk in training and saves no activation memory under autograd
                    os.environ["RIPPLE_MLP_CHUNK"] = "0"
                    done.append("ricursive: RIPPLE_MLP_CHUNK=0")
        if model is not None and _is_ricursive(model):
            from . import ricursive

            chunk = cfg.get("qlora_port_ricursive_loss_chunk")
            chunk = 1024 if chunk is None else int(chunk)
            if chunk > 0 and ricursive.patch_ricursive_chunked_loss(model, chunk):
                done.append(f"ricursive: training loss in {chunk}-token chunks (no full logits)")
            if _on(cfg, "qlora_port_ricursive_fused_mlp"):
                n = ricursive.patch_ricursive_fused_mlp(model)
                if n:
                    done.append(f"ricursive: fused clamp-SiLU-mul in {n} MLPs")
            if _on(cfg, "qlora_port_ricursive_fused_rmsnorm"):
                n = ricursive.patch_ricursive_fused_rmsnorm(model)
                if n:
                    done.append(f"ricursive: fused RMSNorm in {n} norms")
        if _on(cfg, "qlora_port_fused_lora") and cfg.get("adapter") in ("lora", "qlora"):
            from . import lora_fused

            names = lora_fused.patch_fused_lora()
            if names:
                done.append("fused LoRA scale+add (addmm) on " + ", ".join(names))
        if not cfg.get("gemma4_hybrid_attn_impl"):
            if (_on(cfg, "qlora_port_dynamic_packing") or _on(cfg, "qlora_port_unmask_global_layers")) \
                    and _is_gemma4(model):
                LOG.warning("[qlora_port] gemma4_hybrid_attn_impl is off: the global-layer fixes (items 1-2) "
                            "need it and are skipped")
        else:
            # large_head / set_large_head_packed / sdpa_global_packed exist from Axolotl v0.18.0; the
            # Gemma 4 hybrid work started earlier (b8358aa, v0.17.0) with plain-SDPA global layers.
            large_head = _import_quiet("axolotl.monkeypatch.attention.large_head")
            if _on(cfg, "qlora_port_dynamic_packing"):
                if cfg.get("torch_compile"):
                    LOG.warning("[qlora_port] torch_compile is on: the per-call packing probe is a graph "
                                "break; set qlora_port_dynamic_packing: false if compile matters more")
                if patches.dynamic_packing_probe(large_head):
                    done.append("global layers probe packing per call")
                else:
                    LOG.warning("[qlora_port] this Axolotl has no large_head.set_large_head_packed "
                                "(< v0.18.0): item 1's per-call probe skipped")
            if _on(cfg, "qlora_port_unmask_global_layers"):
                packed, plain = patches.global_attention_impls(model)
                if not packed:
                    LOG.warning("[qlora_port] no attention layer uses '%s' (%d other): the global layers "
                                "need the model's mask to isolate packed documents, so item 2 is skipped "
                                "(Axolotl < v0.18.0?)", patches.GLOBAL_PACKED_SDPA, plain)
                else:
                    n = sum(bool(m is not None and patches.unmask_global_layers(m))
                            for m in map(_import_quiet, _GEMMA4_MODULES))
                    if n:
                        done.append(f"{packed} global layers get no model mask ({n} namespace(s))")
                policy = (large_head.get_large_head_policy() if large_head is not None else "?")
                if packed and policy == "sdpa":
                    LOG.warning("[qlora_port] large_head_attention is 'sdpa': packed rows on the global "
                                "layers use the block mask, not the Triton kernel. Set "
                                "large_head_attention: auto for item 2.")
            flash = _import_quiet("axolotl.monkeypatch.attention.flash_attn_d512")
            if flash is not None and patches.warn_on_kernel_failure(flash):
                done.append("Triton kernel failures are logged")
        # last: the vocab-parallel forward wraps whatever loss path the patches above installed
        if cfg.get("qlora_port_vocab_parallel_head") and model is not None:  # opt-in
            from . import vocab_parallel

            if str(cfg.get("fsdp_version")) != "2":
                LOG.warning("[qlora_port] qlora_port_vocab_parallel_head needs fsdp_version: 2; skipped")
            elif vocab_parallel.register_head_units(model):
                vocab_parallel.install_fully_shard_hook()
                cls = vocab_parallel.patch_causal_lm(model)
                done.append(f"vocab-parallel embed_tokens/lm_head (own FSDP units, loss in {cls})")
        if done:
            LOG.warning("[qlora_port] %s", "; ".join(done))

    def post_lora_load(self, cfg, model):
        vr = bool(cfg.get("qlora_port_train_value_res_lambda"))
        emb = bool(cfg.get("qlora_port_train_embeddings"))
        head = bool(cfg.get("qlora_port_train_lm_head"))
        if not (vr or emb or head):
            return
        from . import trainable

        if vr and not _is_ricursive(_base_of(model)):
            LOG.warning("[qlora_port] qlora_port_train_value_res_lambda: not a Ricursive model, ignored")
            vr = False
        names = trainable.unfreeze_base_params(model, value_res=vr, embeddings=emb, lm_head=head)
        dtypes = sorted({str(p.dtype) for n, p in model.named_parameters()
                         if trainable.clean_name(n) in set(names)})
        parts = (["value_res_lambda x%d" % sum(n.endswith("value_res_lambda") for n in names)] if vr else []) \
            + (["embed_tokens"] if emb else []) + (["lm_head"] if head else [])
        LOG.warning("[qlora_port] trainable base params: %d tensors (%s), dtype %s; saved with every checkpoint",
                    len(names), ", ".join(parts), ", ".join(dtypes))
        if vr and float(cfg.get("weight_decay") or 0) != 0:
            LOG.warning("[qlora_port] weight_decay %s also applies to value_res_lambda and pulls every blend "
                        "toward 50/50: set weight_decay: 0", cfg.get("weight_decay"))
        if vr and not any("value_res_lambda" in m for g in (cfg.get("lr_groups") or []) for m in g.get("modules", [])):
            LOG.warning("[qlora_port] value_res_lambda trains at the LoRA learning rate, where it barely moves: "
                        "add an lr_groups entry with modules: [value_res_lambda] (e.g. lr: 1e-3)")
        if emb and not cfg.get("qlora_port_vocab_parallel_head"):
            LOG.warning("[qlora_port] qlora_port_train_embeddings without qlora_port_vocab_parallel_head: the "
                        "fp32 embedding, its gradient and Adam state sit in the root FSDP unit")

    def post_trainer_create(self, cfg, trainer):
        if cfg.get("qlora_port_average_tokens_across_devices"):  # opt-in
            LOG.warning("[qlora_port] average_tokens_across_devices: %s",
                        patches.average_tokens_across_devices(trainer))
        if not _on(cfg, "qlora_port_token_loss"):
            return
        info = patches.token_normalized_loss(trainer)
        LOG.warning("[qlora_port] loss normalization: %s", info)
        if not info["after"]:
            LOG.warning("[qlora_port] model_accepts_loss_kwargs stays False: the loss is a mean of "
                        "per-micro-batch means (biased for assistant-only chat SFT)")
        elif "liger" in info["forward_from"].lower():
            LOG.warning("[qlora_port] forward comes from %s: check it divides by num_items_in_batch",
                        info["forward_from"])

    def create_lr_scheduler(self, cfg, trainer, optimizer, num_training_steps):
        factor = cfg.get("qlora_port_lr_epoch_decay")
        if not factor:
            return None  # Axolotl's own lr_scheduler
        if cfg.get("lr_scheduler") not in (None, "constant", "constant_with_warmup"):
            LOG.warning("[qlora_port] qlora_port_lr_epoch_decay is set: lr_scheduler %r and its kwargs are ignored",
                        cfg.get("lr_scheduler"))
        warmup = trainer.args.get_warmup_steps(num_training_steps)
        epochs = cfg.get("num_epochs") or trainer.args.num_train_epochs
        return patches.epoch_step_scheduler(optimizer, num_training_steps, warmup, epochs, float(factor))

    def add_callbacks_post_trainer(self, cfg, trainer):
        from transformers import TrainerCallback

        out = []
        step = cfg.get("qlora_port_profile_step")
        if step:
            out.append(patches.profiler_callback(int(step), trainer.args.output_dir, TrainerCallback))
        if (cfg.get("qlora_port_train_value_res_lambda") or cfg.get("qlora_port_train_embeddings")
                or cfg.get("qlora_port_train_lm_head")):
            from . import trainable

            out.append(trainable.callback(lambda: trainer.model, TrainerCallback))
        return out


def _base_of(model):
    """The transformers model under a PEFT wrapper."""
    get = getattr(model, "get_base_model", None)
    return get() if callable(get) else model


def _is_gemma4(model):
    mt = str(getattr(getattr(model, "config", None), "model_type", "") or "")
    return mt.startswith("gemma4")


def _is_ricursive(model):
    return getattr(getattr(model, "config", None), "model_type", None) == "ricursive"


def _import_quiet(name):
    try:
        return importlib.import_module(name)
    except Exception:  # noqa: BLE001
        return None
