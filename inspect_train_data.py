"""
See exactly what a micro_engram.train run trains on: the tokenized samples the trainer uses (same
config, same code, same cache), with the trained tokens marked.

    python inspect_train_data.py run.yaml                       # summary + 3 random samples, terminal
    python inspect_train_data.py run.yaml --n 20 --html masks.html
    python inspect_train_data.py run.yaml --index 0 5 17        # given samples
    python inspect_train_data.py run.yaml --axolotl --n 1       # Axolotl's debug style: token(label, id)

Terminal: trained text in green, untrained dim. HTML: trained text highlighted, token boundaries on
hover. --axolotl prints every token as piece(label, id), label -100 when not trained, like
`axolotl preprocess --debug`.

The summary checks what usually goes wrong with chat masks:
  - share of trained tokens; samples with nothing trained (dropped by nothing: they only cost time);
  - the end-of-turn tokens (eot_tokens): how many are trained (each assistant turn's should be);
  - thinking blocks (Gemma 4's <|channel>): samples holding one, and whether its tokens are trained;
  - the new name tokens (tribe_tokens.json next to the tokenizer): how often they occur, trained or not.
Needs no GPU and no weights (the tokenizer only). The first run tokenizes the whole dataset into
dataset_prepared_path, the same cache training reads, so training then starts without tokenizing.
"""
import argparse
import html
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

GREEN, DIM, RESET = "\033[32m", "\033[2m", "\033[0m"


def runs(tok, ids, mask):
    """[(trained, text, [token texts])] over maximal runs of equal mask."""
    out, a = [], 0
    for b in range(1, len(ids) + 1):
        if b == len(ids) or mask[b] != mask[a]:
            pieces = [tok.decode([int(t)], skip_special_tokens=False) for t in ids[a:b]]
            out.append((bool(mask[a]), "".join(pieces), pieces))
            a = b
    return out


def single_id(tok, text):
    ids = tok.convert_tokens_to_ids([text])
    return ids[0] if ids and ids[0] is not None and ids[0] != tok.unk_token_id else None


def summary(samples, tok, cfg, tok_path):
    lens = samples.lengths()
    toks, tr = samples.tokens, samples.trained
    trained, total = int(tr.sum()), int(len(toks))
    pct = np.percentile(lens, [50, 90, 99]).astype(int)
    none = sum(1 for i in range(len(samples)) if not samples.get(i)[1].any())
    lines = [f"{len(samples):,} samples, {total:,} tokens, {trained:,} trained ({100 * trained / max(1, total):.1f}%); "
             f"length median {pct[0]}, p90 {pct[1]}, p99 {pct[2]}, max {int(lens.max())}; "
             f"{none:,} samples with nothing trained"]
    for eot in cfg.eot_tokens or []:
        i = single_id(tok, eot)
        if i is None:
            lines.append(f"end of turn {eot!r}: not a single token in this tokenizer")
            continue
        at = toks == i
        lines.append(f"end of turn {eot!r}: {int(at.sum()):,} in the data, {int((at & tr).sum()):,} trained "
                     f"(each assistant turn's own should be; the others' not)")
    ch = single_id(tok, "<|channel>")
    if ch is not None:
        at = toks == ch
        n = sum(1 for i in range(len(samples)) if ch in samples.get(i)[0])
        lines.append(f"thinking blocks (<|channel>): in {n:,} samples, {int(at.sum()):,} blocks, "
                     f"{int((at & tr).sum()):,} of the opening tokens trained")
    tt = os.path.join(tok_path, "tribe_tokens.json")
    if os.path.isfile(tt):
        with open(tt, encoding="utf-8") as f:
            ids = np.array(sorted({int(e["id"]) for e in json.load(f)["tokens"]}))
        at = np.isin(toks, ids)
        used = len(np.unique(toks[at]))
        lines.append(f"new name tokens ({len(ids)} in tribe_tokens.json): {int(at.sum()):,} occurrences "
                     f"({int((at & tr).sum()):,} trained), {used} of them used at least once")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--index", type=int, nargs="*")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--html")
    ap.add_argument("--axolotl", action="store_true", help="every token as piece(label, id), like axolotl --debug")
    a = ap.parse_args()

    from transformers import AutoTokenizer

    from micro_engram.train.config import load_config
    from micro_engram.train.data import prepare

    cfg = load_config(a.config)
    tok_path = cfg.tokenizer_config or cfg.base_model
    tok = AutoTokenizer.from_pretrained(tok_path)
    samples = prepare(cfg, tok, tok_path)
    summ = summary(samples, tok, cfg, tok_path)
    print(summ)
    idx = a.index if a.index else random.Random(a.seed).sample(range(len(samples)), min(a.n, len(samples)))

    if a.html:
        parts = ["<html><meta charset='utf-8'><style>body{font-family:monospace;white-space:pre-wrap;max-width:110ch;"
                 "margin:2em auto}.t{background:#cdeccd}.u{color:#888}span span:hover{outline:1px solid #555}"
                 "h3{font-family:sans-serif;border-top:1px solid #ccc;padding-top:1em}</style><body>",
                 f"<pre>{html.escape(summ)}</pre><p>Highlighted = trained. Hover shows token boundaries.</p>"]
        for i in idx:
            ids, mask = samples.get(i)
            parts.append(f"<h3>sample {i}: {len(ids)} tokens, {int(mask.sum())} trained</h3><div>")
            for trained, _, pieces in runs(tok, ids, mask):
                inner = "".join(f"<span>{html.escape(p)}</span>" for p in pieces)
                parts.append(f"<span class='{'t' if trained else 'u'}'>{inner}</span>")
            parts.append("</div>")
        with open(a.html, "w", encoding="utf-8") as f:
            f.write("".join(parts) + "</body></html>")
        print(f"wrote {a.html} ({len(idx)} samples)")
        return
    for i in idx:
        ids, mask = samples.get(i)
        print(f"\n===== sample {i}: {len(ids)} tokens, {int(mask.sum())} trained"
              f"{'' if a.axolotl else ' (green)'} =====")
        if a.axolotl:
            print(" ".join(f"{tok.decode([int(t)], skip_special_tokens=False)}({int(t) if m else -100}, {int(t)})"
                           for t, m in zip(ids, mask)))
        else:
            print("".join(f"{GREEN if t else DIM}{text}{RESET}" for t, text, _ in runs(tok, ids, mask)))


if __name__ == "__main__":
    main()
