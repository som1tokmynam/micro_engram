#!/usr/bin/env -S uv run --script
# /// script
# dependencies =["logbar", "safetensors", "torch", "peft", "huggingface_hub"]
# ///
# Usage:
#   python mergescript_gemma4.py <base_model_path> <lora_path> <output_path> [--no-gpu] [--scale N]
#
# Supports:
#   - Standard dense models (Llama, Mistral, Qwen, Phi, Gemma, ...)
#   - Stacked MoE expert tensors stored as [E, in, out] (Gemma 4)
#   - RSLoRA scale (read directly from adapter_config.json)
#   - target_parameters (PEFT >=0.14 direct parameter targeting for MoE experts)
#   - NemoChonk (Mistral 5 preview) adapters from micro_engram.nemochonk.train: detected from
#     adapter_config.json ("format": "micro_engram.nemochonk.lora") and merged here, streaming
#     (self-contained: no other file needed), into a Mistral-format folder for llama.cpp
#   - new-token rows trained by micro_engram.train (tokens_lr): micro_engram_new_rows.safetensors
#     (ids + fp32 rows) next to the adapter; those rows of embed_tokens are replaced (Gemma's head is
#     tied to it, so the output side comes along). Same lookup as below (lora_path / --base-params).
#   - base params trained next to the LoRA by the micro_engram Axolotl plugin
#     (qlora_port_train_embeddings / qlora_port_train_value_res_lambda): the
#     micro_engram_base_params.rank*.{safetensors,json} files REPLACE those base tensors.
#     Looked up in lora_path; if the adapter was converted elsewhere, pass
#     --base-params <the checkpoint-N folder (or output_dir) of the same step>.
#     --no-base-params ignores them.

import argparse
import json
import math
import os
import shutil
from pathlib import Path

import safetensors
import safetensors.torch
import torch
from huggingface_hub import snapshot_download
from logbar import LogBar
import peft

log = LogBar.shared()


def resolve_path(path_or_repo_id: str) -> Path:
    path = Path(path_or_repo_id)
    if path.is_dir():
        log.info(f"'{path_or_repo_id}' is a local directory.")
        return path
    elif '/' in path_or_repo_id and not path.exists():
        log.info(f"Downloading HF repo '{path_or_repo_id}'...")
        try:
            return Path(snapshot_download(
                repo_id=path_or_repo_id,
                local_dir_use_symlinks=False,
                repo_type='model',
            ))
        except Exception as e:
            log.error(f"Failed to download '{path_or_repo_id}': {e}")
            exit(1)
    else:
        log.error(f"'{path_or_repo_id}' is not a valid local directory or HF repo ID.")
        exit(1)


parser = argparse.ArgumentParser(description="Merge LoRA adapter into base model weights.")
parser.add_argument('input_path',  help='Base model path or HF repo ID.')
parser.add_argument('lora_path',   help='LoRA adapter path or HF repo ID.')
parser.add_argument('output_path', help='Output directory (created if needed).')
parser.add_argument('--gpu', action='store_true', help='Use CUDA instead of CPU.')
parser.add_argument('--scale', type=float, default=1.0, help='Extra multiplier on top of LoRA scale (default 1.0).')
parser.add_argument('--base-params', default=None,
                    help='Folder with micro_engram_base_params.rank*.{safetensors,json} (base params trained next to '
                         'the LoRA by the micro_engram Axolotl plugin: embeddings, value_res_lambda). '
                         'Default: looked up in lora_path.')
parser.add_argument('--no-base-params', action='store_true', help='Ignore trained base params even if present.')
parser.add_argument('--expert-rounding', choices=('nearest', 'stochastic', 'none'), default='nearest',
                    help='NemoChonk expert LoRA: how W + BA is written. nearest / stochastic: back to MXFP4 on the '
                         'original block scales (nearest erases updates under half a grid step; stochastic keeps them '
                         'on average, noisy). none: bf16 experts, unrounded -- for a Q8_0 GGUF (needs the llama.cpp '
                         'converter patch llama_cpp/nemochonk_bf16_experts.patch, which writes them as Q8_0; ~180 GB of experts on disk).')
parser.add_argument('--seed', type=int, default=0, help='Seed of --expert-rounding stochastic.')
args = parser.parse_args()

log.info("Resolving paths...")
input_path  = resolve_path(args.input_path)
lora_path   = resolve_path(args.lora_path)
output_path = Path(args.output_path)
os.makedirs(output_path, exist_ok=True)
device = 'cuda' if args.gpu else 'cpu'


# -- NemoChonk (Mistral 5 preview) adapters ------------------------------
# micro_engram.nemochonk.train writes its own adapter format (not PEFT) for a Mistral-format base
# (params.json + consolidated*.safetensors, MXFP4 experts). Same command, different merge: the
# output is a Mistral folder (bf16 trunk, the experts' original MXFP4 bytes) for llama.cpp's converter.
def _is_nemochonk_adapter(folder: Path) -> bool:
    cfg_file = folder / 'adapter_config.json'
    if not cfg_file.is_file():
        return False
    with open(cfg_file) as f:
        return json.load(f).get('format') == 'micro_engram.nemochonk.lora'


def _nemochonk_blocks(pattern: str):
    """hybrid_layer_pattern -> [(mixer sublayer, ffn sublayer or None)] per block: a mixer (M = GDP,
    * = sparse attention) owns the FFN after it (- = dense MLP, E = latent MoE), as the trainer groups them."""
    import re
    blocks, pos = [], 0
    for m in re.finditer(r"[M*][-E]?", pattern):
        if m.start() != pos:
            break
        pos = m.end()
        blocks.append((m.start(), m.start() + 1 if len(m.group()) == 2 else None))
    if pos != len(pattern):
        raise ValueError(f"invalid hybrid_layer_pattern at {pos}: {pattern!r}")
    return blocks


def _nemochonk_target(module_name: str, blocks, names) -> str:
    """Trainer module name of a LoRA target (layers.<block>.<path>) -> checkpoint tensor name, looked up in
    the base's own index (`names`): the release keeps a mixer and the MoE after it under the MIXER's index
    (the E index is empty), a dense MLP under its own index with the path nested once more (ffn.ffn.w1)."""
    _, b, rest = module_name.split(".", 2)
    mixer, ffn = blocks[int(b)]
    path = "ffn." + rest if rest.startswith("ffn.") else rest
    cands = [f"layers.{i}.{path}.weight" for i in (mixer, ffn) if i is not None]
    for c in cands:
        if c in names:
            return c
    raise KeyError(f"LoRA target {module_name}: none of {cands} is in the base checkpoint")


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _mxfp4_values(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """packed uint8 [rows, cols/2] + E8M0 scale [rows, cols/32] -> fp32 [rows, cols]."""
    rows, half = packed.shape
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(rows, half * 2 // 32, 32)
    s = (scale.to(torch.int32) << 23).view(torch.float32)
    return (torch.tensor(_E2M1)[codes.long()] * s.unsqueeze(-1)).reshape(rows, half * 2)


def _mxfp4_requant(values: torch.Tensor, scale: torch.Tensor, rounding: str, generator) -> torch.Tensor:
    """fp32 [rows, cols] -> packed MXFP4 on the GIVEN block scales; nearest = ties to the even code."""
    rows, cols = values.shape
    s = (scale.to(torch.int32) << 23).view(torch.float32).unsqueeze(-1)
    v = values.reshape(rows, cols // 32, 32) / s
    mag = torch.tensor(_E2M1[:8])
    a = v.abs().clamp(max=6.0)
    lo = (torch.searchsorted(mag, a.contiguous(), right=True) - 1).clamp(0, 7)
    hi = (lo + 1).clamp(max=7)
    if rounding == 'nearest':
        d_lo, d_hi = a - mag[lo], mag[hi] - a
        up = (d_hi < d_lo) | ((d_hi == d_lo) & (hi % 2 == 0) & (hi != lo))
    else:
        p = torch.where(hi == lo, torch.zeros_like(a), (a - mag[lo]) / (mag[hi] - mag[lo]).clamp_min(1e-30))
        up = torch.rand(a.shape, generator=generator) < p
    code = (torch.where(up, hi, lo) | ((v < 0).long() << 3)).reshape(rows, cols).to(torch.uint8)
    return (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous()


def _fp8_to_bf16(w: torch.Tensor, qscale: torch.Tensor) -> torch.Tensor:
    """fp8 weight + its block scale (E8M0 uint8 or fp32) -> bf16 (exact: MXFP8)."""
    s = (qscale.to(torch.int32) << 23).view(torch.float32) if qscale.dtype == torch.uint8 else qscale.float()
    if s.numel() == 1:
        return (w.float() * s.reshape(())).to(torch.bfloat16)
    m, n = s.shape
    bm, bn = w.shape[0] // m, w.shape[1] // n
    return (w.float().view(m, bm, n, bn) * s.view(m, 1, n, 1)).reshape(w.shape).to(torch.bfloat16)


def merge_nemochonk(base: Path, adapter: Path, out: Path, extra_scale: float = 1.0, expert_rounding: str = 'nearest',
                    seed: int = 0):
    """Stream the Mistral-format base shard by shard: each LoRA target becomes
    bf16(W + scale * B @ A) (fp8 weights dequantized first, exactly), every other fp8 weight is
    dequantized to bf16 (the output has no qscale tensors and no `quantization` block), everything
    else -- the routed MXFP4 experts included -- is copied byte for byte. Low RAM: one tensor at a time."""
    from safetensors import safe_open

    with open(adapter / 'adapter_config.json') as f:
        ac = json.load(f)
    with open(base / 'params.json') as f:
        params = json.load(f)
    merge_aware = bool(ac.get('expert_merge_aware'))
    if merge_aware and (expert_rounding != 'nearest' or extra_scale != 1.0):
        raise SystemExit("This adapter was trained with expert_merge_aware: its experts are MXFP4(W + LoRA), rounded to "
                         "nearest at scale 1. Any other --expert-rounding or --scale gives a model that was never "
                         "trained: merge it without those options.")
    r, alpha = ac['r'], ac['alpha']
    scale = (alpha / math.sqrt(r) if ac.get('rslora') else alpha / r) * extra_scale
    log.info(f"NemoChonk LoRA: r={r}, alpha={alpha}{' (rsLoRA)' if ac.get('rslora') else ''}, groups "
             f"{', '.join(ac.get('lora_groups', []))}: scale {scale:.6f}")
    blocks = _nemochonk_blocks(params['hybrid_layer_pattern'])
    idx_file = base / 'consolidated.safetensors.index.json'
    if idx_file.is_file():
        wmap = json.load(open(idx_file))['weight_map']
        shards, names = sorted(set(wmap.values())), set(wmap)
    else:
        from safetensors import safe_open as _so
        shards = sorted(f.name for f in base.glob('consolidated*.safetensors'))
        names = set()
        for sh in shards:
            with _so(str(base / sh), 'pt') as h:
                names.update(h.keys())
    lora = safetensors.torch.load_file(str(adapter / 'adapter_model.safetensors'))
    targets = {}
    for k in lora:
        if k.endswith('.lora_A'):
            mod = k[:-len('.lora_A')]
            targets[_nemochonk_target(mod, blocks, names)] = (lora[k], lora[mod + '.lora_B'])
    # routed experts' LoRA: layers.<block>.experts.lora_A1 [E, r, L] ... -> per-expert checkpoint tensors
    expert_lora, expert_scale = {}, 0.0
    if any('.experts.lora_' in k for k in lora):
        er, ea = ac['expert_r'], ac['expert_alpha']
        expert_scale = (ea / math.sqrt(er) if ac.get('rslora') else ea / er) * extra_scale
        log.info(f"NemoChonk expert LoRA: r={er}, alpha={ea}: scale {expert_scale:.6f}; experts written "
                 + ("as bf16 (unrounded, for Q8_0)" if expert_rounding == 'none'
                    else f"back to MXFP4: {expert_rounding} (original block scales)"))
        for k in lora:
            if k.endswith('.experts.lora_A1'):
                b = int(k.split('.')[1])
                mixer, ffn = blocks[b]
                sub = next((i for i in (mixer, ffn) if i is not None and f"layers.{i}.experts.0.w1.weight" in names), None)
                if sub is None:
                    raise KeyError(f"{k}: no experts of block {b} in the base checkpoint")
                pre = k[:-len('lora_A1')]
                expert_lora[sub] = (lora[pre + 'lora_A1'], lora[pre + 'lora_B1'], lora[pre + 'lora_A2'], lora[pre + 'lora_B2'])
    gen = torch.Generator().manual_seed(seed)
    exp_done, exp_vals, exp_changed = 0, 0, 0
    bf16_scales = set()  # with --expert-rounding none: the MXFP4 scales of experts written as bf16 are dropped
    weight_map, done, total = {}, set(), 0
    pbar = log.pb(shards).title("NemoChonk shards").manual()
    for shard in pbar:
        outd = {}
        with safe_open(str(base / shard), 'pt', device='cpu') as h:
            keys = set(h.keys())
            for name in sorted(keys):
                if name.endswith('.qscale_weight'):
                    continue
                t = h.get_tensor(name)
                if t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                    q = name[:-len('weight')] + 'qscale_weight'
                    if q not in keys:
                        raise KeyError(f"{name} is fp8 but {q} is not in the same shard")
                    t = _fp8_to_bf16(t, h.get_tensor(q))
                if name in targets:
                    A, B = targets[name]
                    t = (t.float() + (B.float() @ A.float()) * scale).to(torch.bfloat16)
                    done.add(name)
                parts = name.split('.')
                if (expert_lora and len(parts) == 6 and parts[2] == 'experts' and parts[5] == 'weight'
                        and int(parts[1]) in expert_lora):
                    e, w = int(parts[3]), parts[4]
                    A1, B1, A2, B2 = expert_lora[int(parts[1])]
                    A, B = (A1[e], B1[e]) if w == 'w1' else (A2[e], B2[e])
                    sc = h.get_tensor(name + '_scale')
                    old = _mxfp4_values(t, sc)
                    new = old + (B.float() @ A.float()) * expert_scale
                    exp_done += 1
                    exp_vals += old.numel()
                    if expert_rounding == 'none':  # bf16, unrounded: llama.cpp quantizes it (Q8_0)
                        t = new.to(torch.bfloat16)
                        exp_changed += int((t.float() != old).sum())
                        bf16_scales.add(name + '_scale')
                    else:
                        t = _mxfp4_requant(new, sc, expert_rounding, gen)
                        exp_changed += int((_mxfp4_values(t, sc) != old).sum())
                outd[name] = t.contiguous()
        for k in [k for k in outd if k in bf16_scales]:
            del outd[k]
        safetensors.torch.save_file(outd, str(out / shard), metadata={'format': 'pt'})
        for name, t in outd.items():
            weight_map[name] = shard
            total += t.numel() * t.element_size()
        pbar.draw()
    missing = sorted(set(targets) - done)
    if missing:
        raise KeyError(f"{len(missing)} LoRA targets not found in the base checkpoint, e.g. {missing[:3]}")
    with open(out / 'consolidated.safetensors.index.json', 'w') as f:
        json.dump({'metadata': {'total_size': total}, 'weight_map': weight_map}, f, indent=2)
    params.pop('quantization', None)  # every weight is bf16 / MXFP4 now
    with open(out / 'params.json', 'w') as f:
        json.dump(params, f, indent=2)
    for f in base.iterdir():
        if f.is_file() and not f.name.endswith('.safetensors') and f.name not in (
                'params.json', 'consolidated.safetensors.index.json'):
            shutil.copy2(f, out / f.name)
    if expert_lora:
        want = sum(A1.shape[0] for A1, *_ in expert_lora.values()) * 2
        if exp_done != want:
            raise KeyError(f"expert LoRA: {exp_done} expert tensors merged, expected {want}")
        if expert_rounding == 'none':
            log.info(f"NemoChonk experts: {exp_done} expert matrices merged and written as bf16 (unrounded; "
                     f"{100 * exp_changed / max(1, exp_vals):.3f}% of values differ from the base). Convert with the "
                     f"patched llama.cpp converter (llama_cpp/nemochonk_bf16_experts.patch): experts Q8_0, the rest --outtype (bf16)")
        else:
            log.info(f"NemoChonk experts: {exp_done} expert matrices merged; {100 * exp_changed / max(1, exp_vals):.3f}% of "
                     f"their values changed after rounding to MXFP4 ({expert_rounding})"
                     + ("  (merge-aware training: exactly the experts it was trained on)" if merge_aware else
                        "  <- most of the expert LoRA was rounded away: consider --expert-rounding none + Q8_0"
                        if exp_changed < 0.05 * exp_vals else ""))
    log.info(f"NemoChonk: {len(done)} LoRA targets merged, {len(weight_map)} tensors written")


if _is_nemochonk_adapter(lora_path):
    if args.gpu:
        log.info("NemoChonk adapter: --gpu ignored (streams one tensor at a time on the CPU)")
    if args.base_params or args.no_base_params:
        log.info("NemoChonk adapter: --base-params / --no-base-params do not apply (only LoRA trains)")
    log.info(f"NemoChonk adapter ({lora_path}): merging into the Mistral-format base {input_path}")
    merge_nemochonk(input_path, lora_path, output_path, args.scale, args.expert_rounding, args.seed)
    log.info(f"Done: {output_path} (Mistral format: convert with llama.cpp's convert_hf_to_gguf.py)")
    raise SystemExit(0)


# -- Scale factor ------------------------------
# Read as plain JSON -- avoids any LoraConfig dataclass attribute pitfalls.

with open(lora_path / 'adapter_config.json') as f:
    adapter_cfg = json.load(f)

lora_r     = adapter_cfg['r']
lora_alpha = adapter_cfg['lora_alpha']
use_rslora = adapter_cfg.get('use_rslora', False)

if use_rslora:
    base_scale = lora_alpha / math.sqrt(lora_r)
    log.info(f"RSLoRA: scale = {lora_alpha} / sqrt({lora_r}) = {base_scale:.6f}")
else:
    base_scale = lora_alpha / lora_r
    log.info(f"Standard LoRA: scale = {lora_alpha} / {lora_r} = {base_scale:.6f}")

final_scale = base_scale * args.scale
log.debug(f"User multiplier: x{args.scale}  ->  final scale: {final_scale:.6f}")

with open(output_path / "merge_scale_info.txt", "w") as f:
    f.write(f"use_rslora:  {use_rslora}\n")
    f.write(f"lora_alpha:  {lora_alpha}\n")
    f.write(f"r:           {lora_r}\n")
    f.write(f"base_scale:  {base_scale}\n")
    f.write(f"multiplier:  {args.scale}\n")
    f.write(f"final_scale: {final_scale}\n")

scale = final_scale


# -- Load LoRA weights -------------------------

log.info("Loading LoRA weights...")
lora_file = lora_path / 'adapter_model.safetensors'
if lora_file.exists():
    lora_state = safetensors.torch.load_file(lora_file, device=device)
else:
    lora_state = torch.load(lora_path / 'adapter_model.bin', map_location=device)


# -- Build lookup: canonical  {lora_A, lora_B} --
# Strip 'base_model.model.' PEFT prefix to get canonical path.

PEFT_PREFIX = 'base_model.model.'
lora_lookup = {}

for raw_key, weight in lora_state.items():
    key = raw_key[len(PEFT_PREFIX):] if raw_key.startswith(PEFT_PREFIX) else raw_key

    if '.lora_A.weight' in key:
        canonical, ab = key.replace('.lora_A.weight', ''), 'lora_A'
    elif '.lora_B.weight' in key:
        canonical, ab = key.replace('.lora_B.weight', ''), 'lora_B'
    else:
        log.debug(f"Skipping: {raw_key}")
        continue

    lora_lookup.setdefault(canonical, {})[ab] = weight

complete_pairs = {k: v for k, v in lora_lookup.items()
                  if 'lora_A' in v and 'lora_B' in v}

incomplete = set(lora_lookup) - set(complete_pairs)
if incomplete:
    log.debug(f"WARNING: {len(incomplete)} canonicals missing A or B: {sorted(incomplete)[:5]}")

log.info(f"LoRA has {len(complete_pairs)} complete A/B pairs.")


# -- Trained base params (micro_engram Axolotl plugin) --
# qlora_port_train_embeddings / qlora_port_train_value_res_lambda train base tensors next to the
# LoRA. PEFT's adapter does not contain them: the plugin saves each GPU's row shard to
# micro_engram_base_params.rank<r>.{safetensors,json} (json: global shape + first row of that
# shard). They REPLACE the base tensors here (no LoRA delta applies to them).

BASE_PARAMS_FILE = 'micro_engram_base_params'


def load_trained_base_params(folder: Path) -> dict:
    files = sorted(folder.glob(f'{BASE_PARAMS_FILE}.rank*.json'))
    if not files:
        return {}
    full, covered = {}, {}
    for jf in files:
        with open(jf) as f:
            info = json.load(f)
        world = int(info.get('world', len(files)))
        if world != len(files):
            log.error(f"{folder}: {len(files)} rank files but the run had {world} GPUs: a shard is missing.")
            exit(1)
        tens = safetensors.torch.load_file(jf.with_suffix('.safetensors'))
        for name, m in info['params'].items():
            if name not in full:
                full[name] = torch.zeros(m['global_shape'], dtype=torch.float32)
                covered[name] = 0
            if name in tens:
                t = tens[name].float()
                if full[name].dim() == 0:
                    full[name].copy_(t.reshape(()))
                    covered[name] += 1
                else:
                    full[name][m['start']:m['start'] + t.shape[0]] = t
                    covered[name] += t.shape[0]
    for name, t in full.items():
        need = 1 if t.dim() == 0 else t.shape[0]
        if covered[name] != need:
            log.error(f"{name}: shards cover {covered[name]} of {need} rows.")
            exit(1)
    return full


trained_base = {}
new_rows = None  # (ids, rows, tensor name) from micro_engram.train's tokens_lr
if not args.no_base_params:
    bp_dir = Path(args.base_params) if args.base_params else lora_path
    nr_file = bp_dir / 'micro_engram_new_rows.safetensors'
    if nr_file.exists():
        with safetensors.safe_open(str(nr_file), framework='pt', device='cpu') as _f:
            _meta = _f.metadata() or {}
            new_rows = (_f.get_tensor('ids').long(), _f.get_tensor('rows').float(), _meta.get('tensor', ''))
        log.info(f"New-token rows: {new_rows[0].numel()} rows of {new_rows[2] or 'embed_tokens.weight'} from {nr_file}")
    trained_base = load_trained_base_params(bp_dir)
    if trained_base:
        log.info(f"Trained base params: {len(trained_base)} tensors from {bp_dir} "
                 f"({', '.join(sorted(trained_base)[:3])}{', ...' if len(trained_base) > 3 else ''})")
    elif args.base_params:
        log.error(f"--base-params {bp_dir}: no {BASE_PARAMS_FILE}.rank*.json there.")
        exit(1)

# suffix index, like the LoRA fallback: 'layers.N...' or the last two name parts (embed_tokens.weight)
def _suffix(name: str) -> str:
    parts = name.split('.')
    return '.'.join(parts[parts.index('layers'):]) if 'layers' in parts else '.'.join(parts[-2:])

trained_by_suffix = {}
for name in trained_base:
    trained_by_suffix.setdefault(_suffix(name), []).append(name)


def find_trained_base(base_key: str):
    """Trained tensor replacing this base key, or (None, None)."""
    if base_key in trained_base:
        return base_key, trained_base[base_key]
    if base_key.split('.')[0] == 'mtp':
        return None, None
    names = trained_by_suffix.get(_suffix(base_key), [])
    if len(names) == 1:
        return names[0], trained_base[names[0]]
    return None, None

# -- Suffix-based fallback index ---------------
# Indexes LoRA pairs by everything from 'layers.N.' onwards so that prefix
# differences between the base model safetensors and the LoRA adapter_model
# don't cause silent misses.
#
# Example mismatch this handles:
#   Base model key:   language_model.model.layers.N.self_attn.q_proj.weight
#   LoRA canonical:   model.language_model.layers.N.self_attn.q_proj
#   Common suffix:    layers.N.self_attn.q_proj   <- matched here
#
# The suffix is unique in practice (one proj per layer), so first-match is safe.

lora_by_suffix = {}
for canonical, pair in complete_pairs.items():
    parts = canonical.split('.')
    if 'layers' in parts:
        suffix = '.'.join(parts[parts.index('layers'):])
        if suffix not in lora_by_suffix:
            lora_by_suffix[suffix] = (canonical, pair)
log.debug(f"Suffix index: {len(lora_by_suffix)} entries (vs {len(complete_pairs)} pairs).")


# -- Merge helpers -----------------------------

def apply_lora_2d(tensor: torch.Tensor, A: torch.Tensor, B: torch.Tensor, scale: float) -> torch.Tensor:
    """Standard Linear / Embedding: W += scale * B @ A"""
    old = tensor.dtype
    W = tensor.float()
    delta = B.float() @ A.float()
    if delta.shape != W.shape:
        delta = delta.T     # Embedding weights stored transposed in some models
    W += scale * delta
    return W.to(old)


def apply_lora_conv(tensor: torch.Tensor, A: torch.Tensor, B: torch.Tensor, scale: float) -> torch.Tensor:
    """Conv2D/3D: flatten spatial dims, merge, reshape back."""
    old = tensor.dtype
    W = tensor.float()
    delta = (B.float().reshape(B.shape[0], -1) @ A.float().reshape(A.shape[0], -1)).reshape(W.shape)
    W += scale * delta
    return W.to(old)


def apply_lora_stacked_experts(
    tensor: torch.Tensor,   # [E, in_dim, out_dim]  -- Gemma 4 stores as [E, in, out]
    A: torch.Tensor,        # [E*r, in_dim]          -- PEFT blocked, stacked row-wise
    B: torch.Tensor,        # [out_dim, E*r]          -- PEFT blocked, stacked col-wise
    scale: float,
    key: str,
) -> torch.Tensor:

    old = tensor.dtype
    W  = tensor.float()    # [E, in, out]
    Af = A.float()         # [E*r, in]
    Bf = B.float()         # [out, E*r]

    E, in_dim, out_dim = W.shape
    Er,  in_A = Af.shape
    b0,  b1   = Bf.shape

    assert in_A == in_dim, \
        f"{key}: A in_dim {in_A} != tensor in_dim {in_dim}. W={tuple(W.shape)}, A={tuple(Af.shape)}, B={tuple(Bf.shape)}"
    assert Er % E == 0, \
        f"{key}: A rows {Er} not divisible by num_experts E={E}"
    assert b1 == Er, \
        f"{key}: B cols {b1} != E*r={Er}"
    assert b0 == out_dim, \
        f"{key}: B first dim {b0} != out_dim {out_dim}. W={tuple(W.shape)}, A={tuple(Af.shape)}, B={tuple(Bf.shape)} -- please report."

    r  = Er // E
    A3 = Af.reshape(E, r, in_dim)                          # [E, r, in]
    B3 = Bf.reshape(out_dim, E, r).permute(1, 0, 2)        # [E, out, r]

    # W is [E, in, out], so delta must also be [E, in, out]
    # bmm(A3.T, B3.T) = bmm([E,in,r], [E,r,out]) -> [E, in, out]
    delta = torch.bmm(A3.transpose(1, 2), B3.transpose(1, 2))

    assert delta.shape == W.shape, \
        f"{key}: delta {tuple(delta.shape)} != W {tuple(W.shape)}"

    W += scale * delta
    return W.to(old)


# -- Key matching ------------------------------
#
# Gemma 4 MoE expert tensors and their LoRA canonicals:
#
#   Base key                                         LoRA canonical
#   ----------------------------------------------   -----------------------------------------
#   model.language_model.layers.N.experts.gate_up_proj    model...layers.N.experts.base_layer
#   model.language_model.layers.N.experts.down_proj       model...layers.N.experts
#
# These are explicitly mapped because the shape-driven search was ambiguous:
# both gate_up_proj and down_proj are 3D [E, ?, ?] and the in_dim check alone
# could match the wrong LoRA canonical.
#
# For all other architectures, standard layers hit the direct lookup path.

MOE_EXPLICIT_MAP = {
    'experts.gate_up_proj': 'experts.base_layer',
    'experts.down_proj':    'experts',
}

def find_lora_for_base_key(base_key: str, tensor_shape: tuple):
    """Returns (lora_A, lora_B, canonical, is_stacked_moe) or (None, None, None, False)."""
    key = base_key.removesuffix('.weight')

    # 1. Direct match (standard linear / embedding layers)
    if key in complete_pairs:
        pair = complete_pairs[key]
        return pair['lora_A'], pair['lora_B'], key, False

    # 1b. Suffix-based fallback -- handles prefix mismatches between base model
    #     safetensors and LoRA adapter_model (e.g. Gemma 3 multimodal stores LM
    #     weights under 'language_model.model.layers...' while the LoRA canonical
    #     is 'model.language_model.layers...').
    #
    #     Shape guard: multimodal models have vision encoder layers with the same
    #     layer-index/proj-name suffix as LM layers but different hidden dims
    #     (e.g. SigLIP 1152-dim vs LM 4096-dim). Verify that B@A would produce a
    #     delta compatible with this tensor before accepting the match.
    key_parts = key.split('.')
    if 'layers' in key_parts and len(tensor_shape) == 2:
        # Don't let MTP layers steal language_model LoRA deltas
        if key_parts[0] == 'mtp':
            return None, None, None, False

        suffix = '.'.join(key_parts[key_parts.index('layers'):])
        if suffix in lora_by_suffix:
            canonical, pair = lora_by_suffix[suffix]
            A, B = pair['lora_A'], pair['lora_B']
            # delta = B @ A -> shape (B.shape[0], A.shape[1])
            # Accept if it matches W or its transpose (embedding case).
            delta_shape = (B.shape[0], A.shape[1])
            if delta_shape == tensor_shape or delta_shape == tensor_shape[::-1]:
                log.debug(f"Suffix fallback: {key} -> {canonical}")
                return A, B, canonical, False
            # else: shape mismatch -- vision encoder layer, skip silently

    # 2. Explicit MoE mapping (Gemma 4 stacked expert tensors)
    if len(tensor_shape) == 3:
        for base_suffix, lora_suffix in MOE_EXPLICIT_MAP.items():
            if key.endswith('.' + base_suffix):
                prefix    = key[: -(len(base_suffix) + 1)]
                canonical = prefix + '.' + lora_suffix
                if canonical in complete_pairs:
                    pair = complete_pairs[canonical]
                    return pair['lora_A'], pair['lora_B'], canonical, True

    return None, None, None, False


# -- Pre-merge diagnostic ----------------------

log.info("Running pre-merge diagnostic...")
shards = list(input_path.glob('model*.safetensors'))
if not shards:
    log.error(f"No model*.safetensors shards found in {input_path}")
    exit(1)

# Dump a few keys from both sides so prefix mismatches are immediately visible.
with safetensors.safe_open(shards[0], framework='pt', device='cpu') as _f:
    _sample_base = [k for k in _f.keys() if 'layers' in k][:3]
log.debug(f"Sample base model keys : {_sample_base}")
log.debug(f"Sample LoRA canonicals : {sorted(complete_pairs)[:3]}")

def is_new_rows_target(base_key: str) -> bool:
    if new_rows is None:
        return False
    name = new_rows[2]
    return base_key == name or (base_key.endswith('embed_tokens.weight') and 'per_layer' not in base_key
                                and (not name or name.endswith('embed_tokens.weight')))


matched_canonicals = set()
matched_trained = set()
matched_new_rows = []
for shard in shards:
    with safetensors.safe_open(shard, framework='pt', device='cpu') as f:
        for base_key in f.keys():
            tensor = f.get_tensor(base_key)
            _, _, canonical, _ = find_lora_for_base_key(base_key, tuple(tensor.shape))
            if canonical:
                matched_canonicals.add(canonical)
            if is_new_rows_target(base_key):
                if tensor.dim() != 2 or int(new_rows[0].max()) >= tensor.shape[0] or new_rows[1].shape[1] != tensor.shape[1]:
                    log.error(f"New-token rows {tuple(new_rows[1].shape)} (ids up to {int(new_rows[0].max())}) "
                              f"don't fit {base_key} {tuple(tensor.shape)}.")
                    exit(1)
                matched_new_rows.append(base_key)
            tname, trained = find_trained_base(base_key)
            if tname is not None:
                if trained.numel() != tensor.numel():
                    log.error(f"Trained {tname} has {tuple(trained.shape)}, base {base_key} has {tuple(tensor.shape)}.")
                    exit(1)
                matched_trained.add(tname)

if new_rows is not None and len(matched_new_rows) != 1:
    log.error(f"New-token rows: expected one embed_tokens tensor in the base, found {matched_new_rows}.")
    exit(1)
if trained_base:
    missing = set(trained_base) - matched_trained
    if missing:  # before writing anything
        log.error(f"{len(missing)} trained base params not found in the base model: {sorted(missing)[:5]}")
        exit(1)
    log.info(f"All {len(trained_base)} trained base params matched.")

unmatched = set(complete_pairs) - matched_canonicals
if unmatched:
    log.debug(f"WARNING: {len(unmatched)} LoRA targets unmatched:")
    for c in sorted(unmatched):
        log.debug(f"  UNMATCHED: {c}")
else:
    log.info("All LoRA targets matched. ?")

log.info(f"Will merge {len(matched_canonicals)}/{len(complete_pairs)} LoRA targets.")


# -- Copy non-model files ----------------------

log.info("Copying non-model files to output...")
shard_set = set(shards)
for filepath in input_path.glob('*'):
    fp = Path(filepath)
    if fp in shard_set or fp.is_dir() or fp.name.startswith('.'):
        continue
    if fp.suffix in ('.gguf', '.md'):
        continue
    if fp.suffix == '.safetensors' and 'model' in fp.name:
        continue
    log.debug(f"Copying {fp.name}")
    shutil.copy(fp, output_path)


# -- Merge shards ------------------------------

pbar = log.pb(shards).title('Merging shards').manual()
total_merged = 0
moe_merged   = 0
replaced_trained = 0

for shard in pbar:
    tensors = {}
    with safetensors.safe_open(shard, framework='pt', device=device) as f:
        metadata = f.metadata()
        for base_key in f.keys():
            tensor = f.get_tensor(base_key)
            tname, trained = find_trained_base(base_key)
            if tname is not None:  # trained next to the LoRA: replaces the base value
                tensor = trained.to(device=tensor.device, dtype=tensor.dtype).reshape(tensor.shape)
                replaced_trained += 1
            if is_new_rows_target(base_key):  # the trained new-token rows (tied head included)
                tensor = tensor.clone()
                tensor[new_rows[0].to(tensor.device)] = new_rows[1].to(device=tensor.device, dtype=tensor.dtype)
            lora_A, lora_B, canonical, is_moe = find_lora_for_base_key(base_key, tuple(tensor.shape))

            if lora_A is not None:
                total_merged += 1
                pbar.subtitle(f"{'[MoE] ' if is_moe else ''}merging {base_key}")

                if is_moe:
                    moe_merged += 1
                    tensor = apply_lora_stacked_experts(tensor, lora_A, lora_B, scale, base_key)
                elif len(tensor.shape) in (4, 5):
                    tensor = apply_lora_conv(tensor, lora_A, lora_B, scale)
                else:
                    tensor = apply_lora_2d(tensor, lora_A, lora_B, scale)

            tensors[base_key] = tensor
            pbar.draw()

    safetensors.torch.save_file(tensors, output_path / shard.name, metadata=metadata)

log.info(f"Merge complete.")
log.info(f"  Standard tensors merged: {total_merged - moe_merged}")
log.info(f"  MoE stacked merged:      {moe_merged}")
log.info(f"  Total:                   {total_merged}")
log.info(f"  LoRA coverage:           {len(matched_canonicals)}/{len(complete_pairs)} targets")
if trained_base:
    log.info(f"  Trained base params:     {replaced_trained}/{len(trained_base)} replaced")
if new_rows is not None:
    log.info(f"  New-token rows:          {new_rows[0].numel()} rows of {matched_new_rows[0]}")


# -- Copy tokenizer ----------------------------

log.info("Copying tokenizer files...")
for tok_file in ['tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'tokenizer.model']:
    try:
        shutil.copy(lora_path / tok_file, output_path)
        log.debug(f"Copied {tok_file}")
    except FileNotFoundError:
        log.debug(f"{tok_file} not found in LoRA dir, skipping.")

log.info("Done.")