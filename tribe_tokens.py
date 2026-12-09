#!/usr/bin/env python
"""Tribe-name tokens for a model with unused vocab rows (Ripple-65B: 74 rows beyond its tokenizer).

  python tribe_tokens.py add    --base <model> --tribes <DatasetGen/configs/tribes.json> --out <s0> --extra AllWing
  python tribe_tokens.py stage1 --base <s0> --dataset <prepared dataset> --out <s1> --steps 300 [--lr --batch ...]
  python tribe_tokens.py show   <s1> --against <s0>   # cos-to-init / rel-move / norm of the new rows

The recipe used on Gemma 4 31B (28 tokens there: 14 singular names x 2 forms). add: every dragon
tribe's singular name (e.g. SkyWing; --plurals adds SkyWings, --extra adds names not in the file,
e.g. AllWing) becomes an atomic token in two forms, " SkyWing" (running text) and "SkyWing" (line
start, after a quote...). Each new token's rows, in the input embedding AND the output head when
they are separate (Ripple is untied), start as the " dragon" (space forms) / "dragon" (bare forms)
row, mixed (--init description, default) with the direction of the tribe's lore text from
tribes.json instead of noise; names without lore (AllWing) stay plain dragon copies.

stage1: only the new rows train, the model frozen in NF4, on the real SFT dataset (Gemma: 300
steps) or on the lore texts (--tribes). The rows are fp32 copies spliced in by forward hooks
(embedding output where a new id is the input, logits columns of the new ids), so nothing else
gets gradients or optimizer state; the loss is the causal LM loss on the dataset's trained labels,
its logits built in chunks. The output folder is the input folder with the trained rows (rounded
to the checkpoint dtype) in the embed_tokens / lm_head shards; the exact fp32 rows and their
initial values are kept in tribe_rows_stage1_fp32.pt. Stage 2 is the usual QLoRA SFT on it.

The new folder has the extended tokenizer, the shards holding embed_tokens / lm_head rewritten
with the new rows (every other shard hard-linked when on the same disk, else copied), the rest of
the base files copied, and tribe_tokens.json: {"tokens": [{"id", "text", "tribe", "from"}, ...]}.
Nothing about the model's shape changes: the new ids must fall inside its existing vocab rows.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def tribe_names(tribes_path, plurals=False, extra=()):
    """[(tribe, [name, ...]), ...] for every dragon tribe in tribes.json. By default only the singular
    (the first entry of "names"; the Gemma recipe: a plural then tokenizes as the singular + "s"),
    with plurals=True every listed name. `extra`: names not in the file (e.g. AllWing)."""
    with open(tribes_path, encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for tribe, e in data["tribes"].items():
        if e.get("dragon", True):
            names = list(dict.fromkeys(e.get("names") or [tribe]))
            out.append((tribe, names if plurals else names[:1]))
    known = {n for _, ns in out for n in ns}
    for name in extra:
        if name not in known:
            out.append((name, [name]))
    return out


def single_id(tok, text):
    ids = tok(text, add_special_tokens=False).input_ids
    if len(ids) != 1:
        raise SystemExit(f"{text!r} is not a single token in this tokenizer: {tok.convert_ids_to_tokens(ids)}")
    return ids[0]


def find_key(weight_map, suffixes):
    for k in weight_map:
        if any(k.endswith(s) for s in suffixes):
            return k
    return None


def load_weight_map(folder):
    folder = Path(folder)
    idx_path = folder / "model.safetensors.index.json"
    if idx_path.exists():
        with open(idx_path) as f:
            return json.load(f)["weight_map"]
    with safe_open(folder / "model.safetensors", "pt") as f:
        return {k: "model.safetensors" for k in f.keys()}


def _copy_rows(w, mapping):
    w = w.clone()
    for dst, src in mapping.items():
        w[dst] = w[src]
    return w


def write_folder(base, out, weight_map, edit):
    """Copy model folder `base` to `out`, rewriting tensors {name: fn(tensor) -> tensor}. Shards
    without an edited tensor are hard-linked (copied across disks), other files copied."""
    base, out = Path(base), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    shards = set(weight_map.values())
    rewrite = {weight_map[k] for k in edit}
    for p in base.iterdir():
        if p.is_dir() or p.name.startswith("."):
            continue
        if p.name in shards and p.name not in rewrite:
            try:
                os.link(p, out / p.name)
            except OSError:
                shutil.copy2(p, out / p.name)
        elif p.name not in shards:
            shutil.copy2(p, out / p.name)
    for fname in rewrite:
        with safe_open(base / fname, "pt") as f:
            meta = f.metadata() or {"format": "pt"}
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        for k, fn in edit.items():
            if weight_map[k] == fname:
                tensors[k] = fn(tensors[k])
        save_file(tensors, out / fname, metadata=meta)


def add(args):
    from tokenizers import AddedToken
    from transformers import AutoConfig, AutoTokenizer

    base, out = Path(args.base), Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(base, trust_remote_code=True)
    cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    V = int(cfg.vocab_size)
    src = {" ": single_id(tok, " dragon"), "": single_id(tok, "dragon")}

    forms = []
    tribes = tribe_names(args.tribes, args.plurals, args.extra)
    for tribe, names in tribes:
        for name in names:
            for lead in (" ", ""):
                text = lead + name
                ids = tok(text, add_special_tokens=False).input_ids
                if len(ids) == 1 and ids[0] < len(tok):
                    raise SystemExit(f"{text!r} is already a single token ({ids[0]}): nothing to add")
                forms.append((text, tribe, lead))
    first = len(tok)
    # description init: each tribe's lore text, tokenized BEFORE the new tokens exist
    desc = {}
    if args.init == "description":
        lore = dict(lore_texts(args.tribes))
        for tribe, _ in tribes:
            if tribe in lore:
                desc[tribe] = [t for t in tok(lore[tribe], add_special_tokens=False).input_ids if t < first]
    added = tok.add_tokens([AddedToken(t, normalized=False, special=False, lstrip=False, rstrip=False,
                                       single_word=False) for t, _, _ in forms])
    if added != len(forms):
        raise SystemExit(f"tokenizer added {added} of {len(forms)} tokens")
    if first + added > V:
        raise SystemExit(f"{added} new tokens from id {first} exceed the model's {V} vocab rows")
    new = []
    for i, (text, tribe, lead) in enumerate(forms):
        tid = tok.convert_tokens_to_ids(text)
        if tid != first + i:
            raise SystemExit(f"{text!r} got id {tid}, expected {first + i}")
        new.append({"id": tid, "text": text, "tribe": tribe, "from": " dragon" if lead else "dragon",
                    "init": "dragon+description" if tribe in desc else "dragon"})
    # every form must now tokenize to its own id, also inside running text
    for e in new:
        probe = ("The" + e["text"] + ".") if e["text"].startswith(" ") else (e["text"] + ".")
        ids = tok(probe, add_special_tokens=False).input_ids
        if e["id"] not in ids:
            raise SystemExit(f"{e['text']!r} is not used when tokenizing {probe!r}: {tok.convert_ids_to_tokens(ids)}")

    weight_map = load_weight_map(base)
    emb_key = find_key(weight_map, ("embed_tokens.weight",))
    head_key = find_key(weight_map, ("lm_head.weight",))
    if emb_key is None:
        raise SystemExit("no embed_tokens.weight in the base model")
    keys = [emb_key] + ([head_key] if head_key else [])  # tied models have no lm_head tensor

    copy = {e["id"]: src[" " if e["text"].startswith(" ") else ""] for e in new}

    def init_rows(w):
        w = _copy_rows(w, copy)
        if desc:
            mix_description(w, new, desc, first, args.desc_weight)
        return w
    write_folder(base, out, weight_map, {k: init_rows for k in keys})
    tok.save_pretrained(out)
    with open(out / "tribe_tokens.json", "w", encoding="utf-8") as f:
        json.dump({"base": str(base), "first_id": first, "count": len(new),
                   "copied_rows": {" dragon": src[" "], "dragon": src[""]}, "tensors": keys,
                   "init": args.init, "desc_weight": args.desc_weight if desc else None, "tokens": new},
                  f, indent=1, ensure_ascii=False)
    print(f"added {len(new)} tokens (ids {first}..{first + len(new) - 1}) for {len(tribes)} tribes; "
          f"rows of {', '.join(keys)} from ' dragon' ({src[' ']}) / 'dragon' ({src['']}) -> {out}")
    if args.init == "description":
        print(f"  + description (weight {args.desc_weight}) for {len(desc)} tribes"
              + (f"; no lore text, dragon copy only: {[t for t, _ in tribes if t not in desc]}"
                 if len(desc) < len(tribes) else ""))
    return new


def mix_description(w, new, desc, first, weight):
    """In place: each new row (already the ' dragon' / 'dragon' copy d) becomes
        |d| * unit((1 - weight) * unit(d) + weight * unit(mean(rows of its description) - mean(all rows)))
    The vocab mean is subtracted so the shared "average token" direction (the, of, ',' ...) cancels
    and what's left is what the description is about; the row keeps the dragon row's norm."""
    real = w[:first].float()
    centre = real.mean(0)
    unit = lambda v: v / v.norm().clamp_min(1e-12)  # noqa: E731
    for e in new:
        ids = desc.get(e["tribe"])
        if not ids:
            continue
        d = w[e["id"]].float()
        m = real[torch.tensor(ids)].mean(0) - centre
        w[e["id"]] = (d.norm() * unit((1 - weight) * unit(d) + weight * unit(m))).to(w.dtype)


# ---------------------------------------------------------------------------------------------
# stage 1: train only the new rows on the tribes' lore text, the model frozen


def lore_texts(tribes_path, species=False):
    """[(name, text)]: the lore "text" of every entry under "tribes" (+ "non_dragon_species")."""
    with open(tribes_path, encoding="utf-8") as f:
        data = json.load(f)
    entries = list(data["tribes"].items())
    if species:
        sp = data.get("non_dragon_species") or []
        entries += list(sp.items()) if isinstance(sp, dict) else [(str(i), e) for i, e in enumerate(sp)]
    out = []
    for name, e in entries:
        lore = e.get("lore") if isinstance(e, dict) else None
        text = lore.get("text") if isinstance(lore, dict) else lore
        if isinstance(text, str) and text.strip():
            out.append((name, text.strip()))
    return out


class NewRows(torch.nn.Module):
    """fp32 trainable copies of the new tokens' rows, spliced into the frozen model by forward hooks:
    the embedding output at positions holding a new id, and the logits' columns of the new ids.
    Every other weight stays as loaded (NF4 or not). Tied models: one table serves both."""

    def __init__(self, model, first, E0, H0=None):
        super().__init__()
        emb, head = model.get_input_embeddings(), model.get_output_embeddings()
        if type(emb).forward is not torch.nn.Embedding.forward:
            raise SystemExit(f"{type(emb).__name__} is not a plain nn.Embedding: its output can't be spliced")
        self.first, self.n = first, E0.shape[0]
        self.E = torch.nn.Parameter(E0.float().to(emb.weight.device))
        self.H = None if H0 is None else torch.nn.Parameter(H0.float().to(head.weight.device))
        self.hooks = [emb.register_forward_hook(self._embed), head.register_forward_hook(self._head)]

    def head_rows(self):
        return self.E if self.H is None else self.H

    def _embed(self, module, inputs, out):
        ids = inputs[0]
        mask = (ids >= self.first) & (ids < self.first + self.n)
        if not mask.any():
            return out
        rows = self.E[(ids - self.first).clamp(0, self.n - 1).to(self.E.device)]
        return torch.where(mask.unsqueeze(-1), rows.to(device=out.device, dtype=out.dtype), out)

    def _head(self, module, inputs, out):
        h = inputs[0]
        new = (h.float() @ self.head_rows().to(h.device).t()).to(out.dtype)
        return torch.cat([out[..., :self.first], new, out[..., self.first + self.n:]], dim=-1)

    def remove(self):
        for h in self.hooks:
            h.remove()


def _row_stats(now, init):
    now, init = now.float().cpu(), init.float().cpu()
    cos = torch.nn.functional.cosine_similarity(now, init, dim=-1)
    rel = (now - init).norm(dim=-1) / init.norm(dim=-1).clamp_min(1e-12)
    return cos, rel, now.norm(dim=-1)


def report(tokens, tables):
    """tables: [(label, now, init)] -> per-token cos-to-init / rel-move / norm, like the Gemma printout."""
    stats = [(label, *_row_stats(now, init)) for label, now, init in tables]
    head = f"{'id':>7} {'token':<14}" + "".join(
        f" | {label + ' cos':>11} {'rel-move':>8} {'norm':>6}" for label, *_ in stats)
    print(head)
    print("-" * len(head))
    for i, e in enumerate(tokens):
        line = f"{e['id']:>7} {e['text'].replace(' ', '▁'):<14}"
        for _, cos, rel, norm in stats:
            line += f" | {cos[i].item():>11.4f} {rel[i].item():>8.4f} {norm[i].item():>6.3f}"
        print(line)
    for label, cos, rel, norm in stats:
        print(f"{label}: cos-to-init {cos.min():.3f}..{cos.max():.3f}, rel-move {rel.min():.3f}..{rel.max():.3f} "
              f"(mean {rel.mean():.3f}), norm {norm.min():.3f}..{norm.max():.3f}")


def _max_memory(spec):
    if not spec:
        return None
    out = {}
    for part in spec.split(","):
        k, v = part.split("=")
        out[int(k) if k.strip().isdigit() else k.strip()] = v.strip()
    return out


def _decoder(model):
    for name in ("model", "transformer"):
        m = getattr(model, name, None)
        if isinstance(m, torch.nn.Module):
            return m
    raise SystemExit(f"can't find the decoder of {type(model).__name__}")


def seq_loss(model, ids, labels, first, n, chunk=1024):
    """Summed next-token NLL of one sequence (labels -100 = ignored), the logits built `chunk`
    positions at a time and recomputed in backward, so the full [T, vocab] matrix never exists.
    Returns (loss_sum tensor, count, nll_sum on new-token targets, count of new-token targets)."""
    from torch.utils.checkpoint import checkpoint

    dec, head = _decoder(model), model.get_output_embeddings()
    dev = model.get_input_embeddings().weight.device
    x = torch.as_tensor(ids).long().unsqueeze(0).to(dev)
    h = dec(input_ids=x, use_cache=False)[0][0, :-1]
    y = torch.as_tensor(labels).long()[1:].to(h.device)

    def part(hc, yc):
        nll = torch.nn.functional.cross_entropy(head(hc.unsqueeze(0))[0].float(), yc.to(hc.device),
                                                reduction="none", ignore_index=-100)
        return nll

    total, cnt, new_sum, new_cnt = None, 0, 0.0, 0
    for s in range(0, y.shape[0], chunk):
        yc = y[s:s + chunk]
        keep = yc != -100
        if not keep.any():
            continue
        nll = checkpoint(part, h[s:s + chunk], yc, use_reentrant=False) if h.requires_grad else part(h[s:s + chunk], yc)
        ssum = nll.sum()
        total = ssum if total is None else total + ssum.to(total.device)
        cnt += int(keep.sum())
        m = (yc >= first) & (yc < first + n)
        if m.any():
            new_sum += nll.detach()[m.to(nll.device)].sum().item()
            new_cnt += int(m.sum())
    return total, cnt, new_sum, new_cnt


def load_examples(args, tok, first, n):
    """[(name, input_ids, labels)] from an Axolotl prepared dataset (--dataset) or the lore texts."""
    if args.dataset:
        from datasets import load_from_disk
        ds = load_from_disk(args.dataset)
        if hasattr(ds, "keys"):
            ds = ds[list(ds.keys())[0]]
        cols = ["input_ids"] + (["labels"] if "labels" in ds.column_names else [])
        out = []
        for i, row in enumerate(ds.select_columns(cols)):
            ids = torch.tensor(row["input_ids"][:args.max_len], dtype=torch.int32)
            lab = torch.tensor(row["labels"][:args.max_len], dtype=torch.int32) if "labels" in row else ids
            out.append((f"row{i}", ids, lab))
        return out
    out = []
    for name, text in lore_texts(args.tribes, args.species):
        ids = tok(text, add_special_tokens=True, truncation=True, max_length=args.max_len).input_ids
        ids = torch.tensor(ids, dtype=torch.int32)
        out.append((name, ids, ids))
    return out


def stage1(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if bool(args.dataset) == bool(args.tribes):
        raise SystemExit("give exactly one of --dataset (prepared SFT data) or --tribes (lore texts)")
    base, out = Path(args.base), Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    with open(base / "tribe_tokens.json", encoding="utf-8") as f:
        info = json.load(f)
    tokens, first, keys = info["tokens"], info["first_id"], info["tensors"]
    n = len(tokens)
    if [e["id"] for e in tokens] != list(range(first, first + n)):
        raise SystemExit("tribe_tokens.json: ids are not contiguous from first_id")
    weight_map = load_weight_map(base)

    def rows_of(key):
        with safe_open(base / weight_map[key], "pt") as f:
            return f.get_slice(key)[first:first + n]
    E0 = rows_of(keys[0])
    H0 = rows_of(keys[1]) if len(keys) > 1 else None

    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    examples = load_examples(args, tok, first, n)
    if not examples:
        raise SystemExit("no training text")
    seen_in = torch.zeros(n, dtype=torch.long)    # as an input (moves the embedding row)
    seen_out = torch.zeros(n, dtype=torch.long)   # as a trained target (pulls the head row up)
    has = []
    for _, ids, lab in examples:
        t = ids.long()
        m = (t >= first) & (t < first + n)
        has.append(bool(m.any()))
        seen_in += torch.bincount(t[m] - first, minlength=n)
        l = lab.long()
        m = (l >= first) & (l < first + n)
        seen_out += torch.bincount(l[m] - first, minlength=n)
    src = "dataset " + str(args.dataset) if args.dataset else "lore of " + str(args.tribes)
    print(f"{len(examples)} sequences from {src}, {sum(len(x) for _, x, _ in examples):,} tokens, "
          f"{sum(has)} with a tribe token. Occurrences (input / trained target):")
    print("  " + ", ".join(f"{e['text'].replace(' ', '▁')}={seen_in[i].item()}/{seen_out[i].item()}"
                           for i, e in enumerate(tokens)))
    if seen_in.sum() == 0:
        raise SystemExit("no tribe token in the data: tokenize the dataset with this folder's tokenizer "
                         "(Axolotl base_model / tokenizer = the 'add' output, new dataset_prepared_path)")
    unseen = [e["text"] for i, e in enumerate(tokens) if seen_in[i] == 0]
    if unseen:
        print(f"  never an input (embedding row won't move, head row only gets pushed down): {unseen}")
    if args.tribe_rows_only:
        examples = [ex for ex, h in zip(examples, has) if h]
        print(f"  --tribe-rows-only: training on the {len(examples)} sequences holding a tribe token")

    cuda = torch.cuda.is_available() and not args.cpu
    kw = dict(trust_remote_code=True, low_cpu_mem_usage=True,
              torch_dtype=torch.bfloat16 if cuda else torch.float32)
    if cuda and not args.no_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    if cuda:
        kw["device_map"] = "auto"
        if args.max_memory:
            kw["max_memory"] = _max_memory(args.max_memory)
    if args.attn:
        kw["attn_implementation"] = args.attn
    model = AutoModelForCausalLM.from_pretrained(base, **kw)
    model.requires_grad_(False)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
    else:
        model.eval()
    rows = NewRows(model, first, E0, H0)
    params = [rows.E] + ([rows.H] if rows.H is not None else [])
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)

    per_epoch = -(-len(examples) // args.batch)
    total = args.steps or per_epoch * args.epochs
    warm = min(args.warmup, total)
    log_every = args.log_every or (per_epoch if not args.dataset else 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(warm, 1)))
    g = torch.Generator().manual_seed(args.seed)
    print(f"training {n} rows of {' + '.join(keys)} ({sum(p.numel() for p in params):,} params, fp32): "
          f"{total} steps of {args.batch} sequences (~{total * args.batch / len(examples):.2f} epochs), "
          f"lr {args.lr}, warmup {warm}", flush=True)
    order, pos = [], 0
    tot = cnt = new_tot = new_cnt = 0
    gn = None
    hist = []
    for step in range(1, total + 1):
        batch = []
        while len(batch) < args.batch:
            if pos >= len(order):
                order, pos = torch.randperm(len(examples), generator=g).tolist(), 0
            batch.append(examples[order[pos]])
            pos += 1
        ntok = sum(int((lab[1:] != -100).sum()) for _, _, lab in batch)
        for _, ids, lab in batch:
            loss, c, ns, nc = seq_loss(model, ids, lab, first, n, args.loss_chunk)
            if loss is None:
                continue
            (loss / max(ntok, 1)).backward()
            tot += loss.item()
            cnt += c
            new_tot += ns
            new_cnt += nc
        if args.clip > 0:
            gn = torch.nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % log_every == 0 or step == total:
            _, rel_e, _ = _row_stats(rows.E.detach(), E0)
            msg = f"step {step}/{total}: loss {tot / max(cnt, 1):.4f}"
            if new_cnt:
                msg += f" | on tribe tokens {new_tot / new_cnt:.4f} (n={new_cnt})"
            msg += f" | embed rel-move {rel_e.mean():.4f}"
            if rows.H is not None:
                _, rel_h, _ = _row_stats(rows.H.detach(), H0)
                msg += f" | head rel-move {rel_h.mean():.4f}"
            if gn is not None:
                msg += f" | grad norm {gn:.3g}"
            print(msg, flush=True)
            hist.append({"step": step, "loss": tot / max(cnt, 1),
                         "loss_tribe_tokens": new_tot / new_cnt if new_cnt else None})
            tot = cnt = new_tot = new_cnt = 0

    E = rows.E.detach().cpu()
    H = None if rows.H is None else rows.H.detach().cpu()
    rows.remove()
    print()
    report(tokens, [("embed", E, E0)] + ([("head", H, H0)] if H is not None else []))

    new_rows = {keys[0]: E}
    if H is not None:
        new_rows[keys[1]] = H

    def put(w, r):
        w = w.clone()
        w[first:first + n] = r.to(w.dtype)
        return w
    write_folder(base, out, weight_map, {k: (lambda w, r=r: put(w, r)) for k, r in new_rows.items()})
    torch.save({"first_id": first, "tokens": tokens, "rows": new_rows, "init_rows": {keys[0]: E0, **(
        {keys[1]: H0} if H is not None else {})}}, out / "tribe_rows_stage1_fp32.pt")
    info = dict(info)
    info["stage1"] = {"from": str(base), "data": str(args.dataset or args.tribes), "sequences": len(examples),
                      "steps": total, "batch": args.batch, "lr": args.lr, "warmup": warm, "max_len": args.max_len,
                      "tribe_rows_only": args.tribe_rows_only, "log": hist}
    with open(out / "tribe_tokens.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, ensure_ascii=False)
    print(f"\nwrote {out}: rows in {', '.join(sorted({weight_map[k] for k in new_rows}))} "
          f"(exact fp32 rows + their init in tribe_rows_stage1_fp32.pt)")
    return E, H


def show(args):
    """How far a folder's new rows are from their initial rows: those of --against (e.g. the 'add'
    output a stage-1 folder was trained from), else the ' dragon' / 'dragon' rows they were made from."""
    base = Path(args.model)
    with open(base / "tribe_tokens.json", encoding="utf-8") as f:
        info = json.load(f)
    tokens, first, keys, src = info["tokens"], info["first_id"], info["tensors"], info["copied_rows"]
    n, wm = len(tokens), load_weight_map(base)
    ref = Path(args.against) if args.against else None
    wm_ref = load_weight_map(ref) if ref else None
    tables = []
    for label, key in zip(("embed", "head"), keys):
        with safe_open(base / wm[key], "pt") as f:
            sl = f.get_slice(key)
            now = sl[first:first + n]
            if ref is None:
                init = torch.stack([sl[src[e["from"]]:src[e["from"]] + 1][0] for e in tokens])
        if ref is not None:
            with safe_open(ref / wm_ref[key], "pt") as f:
                init = f.get_slice(key)[first:first + n]
        tables.append((label, now, init))
    print(f"{base} vs " + (str(ref) if ref else "the ' dragon' / 'dragon' rows"))
    report(tokens, tables)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="add the tribe tokens and initialise their rows from ' dragon' / 'dragon'")
    a.add_argument("--base", required=True)
    a.add_argument("--tribes", required=True, help="DatasetGen configs/tribes.json")
    a.add_argument("--out", required=True)
    a.add_argument("--plurals", action="store_true", help="also add the plural names (Gemma: singular only)")
    a.add_argument("--extra", action="append", default=[], metavar="NAME",
                   help="a name not in tribes.json, e.g. AllWing (repeatable)")
    a.add_argument("--init", choices=("description", "dragon"), default="description",
                   help="description: the dragon row mixed with the tribe's lore text (default); dragon: plain copy")
    a.add_argument("--desc-weight", type=float, default=0.5,
                   help="share of the description direction in the initial row (0 = dragon copy)")
    t = sub.add_parser("stage1", help="train only the new rows (model frozen) on the SFT dataset or the lore")
    t.add_argument("--base", required=True, help="folder written by 'add' (has tribe_tokens.json)")
    t.add_argument("--out", required=True)
    t.add_argument("--dataset", help="Axolotl prepared dataset (load_from_disk; input_ids + labels), "
                                     "tokenized with the 'add' folder's tokenizer")
    t.add_argument("--tribes", help="instead of --dataset: train on the lore texts of this tribes.json")
    t.add_argument("--species", action="store_true", help="with --tribes: also the non_dragon_species lore")
    t.add_argument("--tribe-rows-only", action="store_true", help="only sequences holding a tribe token")
    t.add_argument("--steps", type=int, default=0, help="optimizer steps (Gemma: 300); 0 = --epochs")
    t.add_argument("--epochs", type=int, default=20, help="when --steps is 0")
    t.add_argument("--batch", type=int, default=4, help="sequences per optimizer step")
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--warmup", type=int, default=5, help="optimizer steps")
    t.add_argument("--clip", type=float, default=1.0, help="grad-norm clip (0 = off)")
    t.add_argument("--max-len", type=int, default=8192, help="longer sequences are cut")
    t.add_argument("--loss-chunk", type=int, default=1024, help="positions per logits chunk")
    t.add_argument("--log-every", type=int, default=0, help="steps (0 = every epoch / 10 steps)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--max-memory", default="", help="e.g. '0=20GiB,1=22GiB,2=22GiB' for device_map=auto")
    t.add_argument("--attn", default="sdpa", help="attn_implementation ('' = model default)")
    t.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (long texts)")
    t.add_argument("--no-4bit", action="store_true", help="load bf16 instead of NF4")
    t.add_argument("--cpu", action="store_true")
    w = sub.add_parser("show", help="cos-to-init / rel-move / norm of a folder's new rows vs ' dragon' / 'dragon'")
    w.add_argument("model")
    w.add_argument("--against", help="compare with this folder's rows (e.g. the 'add' output)")
    args = ap.parse_args(argv)
    {"add": add, "stage1": stage1, "show": show}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
