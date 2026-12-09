#!/usr/bin/env python
"""Tribe-name tokens for a model with unused vocab rows (Ripple-65B: 74 rows beyond its tokenizer).

  python tribe_tokens.py add --base <model folder> --tribes <DatasetGen/configs/tribes.json> --out <new folder>

Step 1 of the recipe used on Gemma 4 31B (28 tokens there: 14 singular names x 2 forms): every
dragon tribe's singular name (e.g. SkyWing; --plurals adds SkyWings, --extra adds names not in the
file, e.g. AllWing) becomes an atomic token in two forms, " SkyWing" (running text) and "SkyWing"
(line start, after a quote...). Each new token's rows are copied from an existing token:
" dragon" for the space forms, "dragon" for the bare forms, in the input embedding AND the output
head when they are separate (Ripple is untied). Stage 2 (training the new rows on the tribes' lore
text with the model frozen) then turns the copies of "dragon" into tribes.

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
        new.append({"id": tid, "text": text, "tribe": tribe, "from": " dragon" if lead else "dragon"})
    # every form must now tokenize to its own id, also inside running text
    for e in new:
        probe = ("The" + e["text"] + ".") if e["text"].startswith(" ") else (e["text"] + ".")
        ids = tok(probe, add_special_tokens=False).input_ids
        if e["id"] not in ids:
            raise SystemExit(f"{e['text']!r} is not used when tokenizing {probe!r}: {tok.convert_ids_to_tokens(ids)}")

    idx_path = base / "model.safetensors.index.json"
    if idx_path.exists():
        with open(idx_path) as f:
            weight_map = json.load(f)["weight_map"]
    else:
        with safe_open(base / "model.safetensors", "pt") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}
    emb_key = find_key(weight_map, ("embed_tokens.weight",))
    head_key = find_key(weight_map, ("lm_head.weight",))
    if emb_key is None:
        raise SystemExit("no embed_tokens.weight in the base model")
    keys = [emb_key] + ([head_key] if head_key else [])  # tied models have no lm_head tensor

    out.mkdir(parents=True, exist_ok=True)
    shards = set(weight_map.values())
    rewrite = {weight_map[k] for k in keys}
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
        for k in keys:
            if weight_map[k] != fname:
                continue
            w = tensors[k].clone()
            for e in new:
                w[e["id"]] = w[src[" " if e["text"].startswith(" ") else ""]]
            tensors[k] = w
        save_file(tensors, out / fname, metadata=meta)
    tok.save_pretrained(out)
    with open(out / "tribe_tokens.json", "w", encoding="utf-8") as f:
        json.dump({"base": str(base), "first_id": first, "count": len(new),
                   "copied_rows": {" dragon": src[" "], "dragon": src[""]}, "tensors": keys, "tokens": new},
                  f, indent=1, ensure_ascii=False)
    print(f"added {len(new)} tokens (ids {first}..{first + len(new) - 1}) for {len(tribes)} tribes; "
          f"rows of {', '.join(keys)} copied from ' dragon' ({src[' ']}) / 'dragon' ({src['']}) -> {out}")
    return new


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
    args = ap.parse_args(argv)
    if args.cmd == "add":
        add(args)


if __name__ == "__main__":
    sys.exit(main())
