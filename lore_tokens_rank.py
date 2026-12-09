#!/usr/bin/env python
"""Rank Wings of Fire names as candidates for atomic tokens (read-only: changes nothing).

    python lore_tokens_rank.py --tokenizer <model folder> --datasetgen ~/LLM/DatasetGen --out lore_tokens.csv

For every name in the lore sources it reports how many tokens the model's tokenizer splits it into
today (running-text form " Name" and bare form "Name"), how often it appears in the books and in
the SFT data, and whether it is also an ordinary English word (configs/word_names.txt). Sorted by
gain = (pieces - 1) x mentions: the positions where one atomic token would replace several.

Sources (each optional, skipped with a note if missing), all under --datasetgen:
  data/bible.json                       characters (keys of "characters")
  data/wiki_cache/list_locations.json   places ("pages"[].title)
  data/wiki_cache/list_objects.json     objects ("pages"[].title)
  --extra-file                          one name per line (# comments ok)
Wiki disambiguation suffixes ("Horizon (TDP)") are stripped. Tribe names (configs/tribes.json) are
skipped: they already have their tokens.

Counting: case-sensitive whole-word matches (letters around a match don't count) in
data/books/*.txt and data/combined.jsonl (raw lines). Big files take a few minutes.

"suggested" = a single-word name (no space; multi-word names are listed but only suggested with
--multiword) whose running-text form " Name" splits into >= --min-pieces tokens, not an English word,
mentions >= --min-mentions. Both splits are shown (the bare form "Name" is the one after a quote mark
or at a line start); a name whose " Name" is already one token can't get tokens (tribe_tokens.py add
skips it). Frequent 2-piece names are listed apart. The final list is yours: flip the CSV's
"suggested" column and pass the CSV to tribe_tokens.py add --names.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import Counter

DISAMBIG = re.compile(r"\s*\([^)]*\)\s*$")


def clean(name):
    name = DISAMBIG.sub("", (name or "").strip())
    name = re.sub(r"\s+", " ", name)
    if not name or "/" in name or name.lower().startswith(("list of", "category:", "file:")):
        return None
    return name


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]


def collect(root, extra_file=None):
    """[(name, category, source)], first source wins per name."""
    out, seen, notes = [], set(), []

    def add(name, cat, src):
        n = clean(name)
        if n and n not in seen:
            seen.add(n)
            out.append((n, cat, src))

    p = os.path.join(root, "data", "bible.json")
    if os.path.isfile(p):
        for k in json.load(open(p, encoding="utf-8")).get("characters", {}):
            add(k, "character", "bible")
    else:
        notes.append(f"missing {p}")
    for kind, cat in (("locations", "place"), ("objects", "object")):
        p = os.path.join(root, "data", "wiki_cache", f"list_{kind}.json")
        if os.path.isfile(p):
            for page in json.load(open(p, encoding="utf-8")).get("pages", []):
                add(page.get("title"), cat, f"wiki {kind}")
        else:
            notes.append(f"missing {p}")
    tribes = set()
    p = os.path.join(root, "configs", "tribes.json")
    if os.path.isfile(p):
        t = json.load(open(p, encoding="utf-8"))
        for tribe, e in t.get("tribes", {}).items():
            tribes.update(e.get("names") or [tribe])
            tribes.add(tribe)
    if extra_file:
        for n in read_lines(extra_file):
            add(n, "extra", os.path.basename(extra_file))
    out = [r for r in out if r[0] not in tribes]
    return out, notes


def english_words(root):
    p = os.path.join(root, "configs", "word_names.txt")
    return {w.lower() for w in read_lines(p)} if os.path.isfile(p) else set()


def count_mentions(names, files):
    """{name: count} over the files, case-sensitive whole-word, longest name first."""
    counts = Counter()
    if not names or not files:
        return counts
    ordered = sorted(names, key=len, reverse=True)
    rx = re.compile(r"(?<![A-Za-z])(" + "|".join(re.escape(n) for n in ordered) + r")(?![A-Za-z])")
    for path in files:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                for m in rx.finditer(line):
                    counts[m.group(1)] += 1
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True, help="model folder (its tokenizer)")
    ap.add_argument("--datasetgen", required=True, help="DatasetGen folder")
    ap.add_argument("--extra-file", default=None)
    ap.add_argument("--sft", default=None, help="SFT .jsonl to count in (default data/combined.jsonl)")
    ap.add_argument("--no-count", action="store_true", help="skip counting (fast look at the token splits)")
    ap.add_argument("--min-pieces", type=int, default=3)
    ap.add_argument("--min-mentions", type=int, default=20)
    ap.add_argument("--multiword", action="store_true", help="also suggest multi-word names (Kingdom of the Sea)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    names, notes = collect(args.datasetgen, args.extra_file)
    for n in notes:
        print("note:", n)
    if not names:
        sys.exit("no names found")
    eng = english_words(args.datasetgen)

    books = sorted(glob.glob(os.path.join(args.datasetgen, "data", "books", "*.txt")))
    sft = args.sft or os.path.join(args.datasetgen, "data", "combined.jsonl")
    if not os.path.isfile(sft):
        print(f"note: SFT file not found ({sft}): counting the books only; pass --sft <path>")
        sft = []
    else:
        sft = [sft]
    all_names = [n for n, _, _ in names]
    if args.no_count:
        c_books, c_sft = Counter(), Counter()
    else:
        print(f"counting {len(all_names)} names in {len(books)} book files and {len(sft)} SFT file(s)...", flush=True)
        c_books, c_sft = count_mentions(all_names, books), count_mentions(all_names, sft)

    rows = []
    for name, cat, src in names:
        sp = tok(" " + name, add_special_tokens=False).input_ids
        bare = tok(name, add_special_tokens=False).input_ids
        pieces = len(sp)  # running text: the form most mentions use; a one-token " Name" is never added
        mentions = c_books[name] + c_sft[name]
        english = name.lower() in eng
        multi = " " in name
        suggested = (pieces >= args.min_pieces and not english and mentions >= args.min_mentions
                     and (args.multiword or not multi))
        rows.append({
            "name": name, "category": cat, "source": src, "multiword": multi,
            "pieces_space": len(sp), "pieces_bare": len(bare),
            "split_space": "|".join(tok.convert_ids_to_tokens(sp)),
            "split_bare": "|".join(tok.convert_ids_to_tokens(bare)),
            "mentions_books": c_books[name], "mentions_sft": c_sft[name],
            "english_word": english, "gain": (pieces - 1) * mentions, "suggested": suggested,
        })
    rows.sort(key=lambda r: (-r["gain"], -r["pieces_space"], r["name"]))
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    by_cat = Counter(r["category"] for r in rows)
    sug = [r for r in rows if r["suggested"]]
    hist = Counter(min(r["pieces_space"], 6) for r in rows)
    print(f"{len(rows)} names: " + ", ".join(f"{k} {v}" for k, v in by_cat.items()))
    print("pieces (space form): " + ", ".join(f"{k}{'+' if k == 6 else ''}: {hist[k]}" for k in sorted(hist)))
    print(f"English-word names: {sum(r['english_word'] for r in rows)} | already one token: "
          f"{sum(r['pieces_space'] == 1 for r in rows)}")
    print(f"suggested ({'' if args.multiword else 'single-word, '}>= {args.min_pieces} pieces, >= {args.min_mentions} "
          f"mentions, not English; ' Name' split): {len(sug)} -> {2 * len(sug)} tokens with both forms (of 6,227 unused slots)")
    for r in sug[:25]:
        print(f"  {r['name']:<22} {r['category']:<9} {r['mentions_books'] + r['mentions_sft']:>7} mentions  "
              f"\" {r['name']}\" [{r['split_space']}]  \"{r['name']}\" [{r['split_bare']}]")
    two = [r for r in rows if r["pieces_space"] == 2 and not r["english_word"] and not r["multiword"]
           and r["mentions_books"] + r["mentions_sft"] >= 1000]
    if two and args.min_pieces > 2:
        print(f"2-piece names with >= 1000 mentions (not suggested; set suggested=True in the CSV to add): "
              + ", ".join(f"{r['name']} {r['mentions_books'] + r['mentions_sft']} [{r['split_space']}]"
                          for r in two[:15]))
    multi = [r for r in rows if r["multiword"] and r["mentions_books"] + r["mentions_sft"] >= args.min_mentions]
    if multi and not args.multiword:
        print(f"multi-word names with >= {args.min_mentions} mentions (not suggested; --multiword to include): "
              + ", ".join(f"{r['name']} [{r['split_space']}]" for r in multi[:10]))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
