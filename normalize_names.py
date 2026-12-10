#!/usr/bin/env python
"""Spell the added name tokens canonically in an SFT / CPT .jsonl, so the model learns ONE form.

    python normalize_names.py data.jsonl --tokens <model>/tribe_tokens.json                 # report only
    python normalize_names.py data.jsonl --tokens <model>/tribe_tokens.json --out fixed.jsonl
    python normalize_names.py --tokens a.json --tokens b.json [--names-csv lore_tokens.csv] --export names.json

--tokens is repeatable: the names of every given tribe_tokens.json (e.g. the Gemma, Llama and Ripple
"-lore" folders) are used together. --names-csv adds every name of a lore_tokens_rank.py CSV, with or
without a token (English-word names such as Clay or Winter are skipped: recapitalizing "winter"
would wreck plain text). --export writes the full list plus one regex per name for a frontend
(same rules as below; JS and Python syntax; replace with "replace", where $1 is the plural "s").

The new tokens are case-sensitive: "Skywing" / "skywing" still split into the old pieces, so a
model trained on mixed spellings learns two forms of the same name and writes both. This rewrites
the variants to the canonical spelling (tribe_tokens.json's names) where the model LEARNS TO WRITE:
  - chat rows: assistant turns (content + reasoning_content) and system prompts. User turns are
    kept as typed: they are masked, and the model keeps seeing how people actually write the
    names, so it still understands "skywing" while only ever writing "SkyWing";
  - completion rows ("text"): everything.
Which variants:
  - tribes (SkyWing...): every case variant, plural included ("skywings" -> "SkyWings");
  - lore names: variants with a capital letter ("DarkStalker", "Six-claws"); all-lowercase ones are
    kept unless --lowercase ("platypus", "ostrich" can be the animal, not the character);
  - ALL CAPS ("SKYWING!", usually shouting) only with --caps.
Matches are whole words (letters around a match don't count; possessives and hyphens are fine).
The input is never changed: --out writes a new file. Without --out it only reports what it would do.
"""
import argparse
import json
import re
import sys
from collections import Counter

CHAT_KEYS = ("conversations", "messages")
ROLE_KEYS = ("role", "from")
TEXT_KEYS = ("value", "content", "reasoning_content", "reasoning")
DEFAULT_ROLES = ("assistant", "gpt", "model", "system")


def load_names(paths, csv_path=None):
    """[(canonical name, is_tribe)]: every tribe_tokens.json in `paths` (literals such as <think>
    skipped), then the names of a lore_tokens_rank.py CSV that are not English words."""
    out, seen, skipped = [], {}, []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            info = json.load(f)
        for e in info["tokens"]:
            kind = e.get("kind", "tribe" if e.get("tribe") else "lore")
            name = e.get("name") or e["text"].lstrip(" ")
            if kind == "literal" or name in seen:
                continue
            seen[name] = len(out)
            out.append((name, kind == "tribe"))
    if csv_path:
        import csv
        with open(csv_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                name = r["name"]
                if str(r.get("english_word", "")).lower() == "true":
                    skipped.append(name)
                elif name not in seen:
                    seen[name] = len(out)
                    out.append((name, False))
    low = {}
    for name, _ in out:  # two canonical spellings of one name can't both win
        if name.lower() in low and low[name.lower()] != name:
            sys.exit(f"two spellings of one name: {low[name.lower()]!r} and {name!r}")
        low[name.lower()] = name
    return out, skipped


def name_rule(name, tribe, caps=False, lowercase=False):
    """One regex for a frontend, without flags (so JS and Python read it the same): the name in any
    letter case, whole word, plural "s" as group 1, with the same exceptions as Normalizer."""
    body = "".join(f"[{c.upper()}{c.lower()}]" if c.isalpha() else re.escape(c) for c in name)
    lead = r"(?<![A-Za-z])"
    if not caps:  # not an ALL-CAPS spelling
        lead += r"(?![A-Z\-']{%d}(?![a-z]))" % len(name)
    if not tribe and not lowercase:  # lore names: at least one capital letter
        lead += r"(?=[a-z\-']*[A-Z])"
    return lead + "(?:" + body + r")(s?)(?![A-Za-z])"


class Normalizer:
    def __init__(self, names, caps=False, lowercase=False):
        self.canon = {n.lower(): (n, tribe) for n, tribe in names}
        alts = sorted({n for n, _ in names}, key=len, reverse=True)
        self.rx = re.compile(r"(?<![A-Za-z])(" + "|".join(re.escape(n) for n in alts) + r")(s?)(?![A-Za-z])",
                             re.IGNORECASE)
        self.caps, self.lowercase = caps, lowercase
        self.fixed, self.kept = Counter(), Counter()

    def _sub(self, m):
        word, plural = m.group(1), m.group(2)
        name, tribe = self.canon[word.lower()]
        if word == name:
            if plural in ("", "s"):
                return m.group(0)
            self.fixed[(name, m.group(0))] += 1  # "SkyWingS"
            return name + "s"
        if (word + plural).isupper() and len(word) > 1 and not self.caps:
            self.kept[(name, m.group(0))] += 1
            return m.group(0)
        if word.islower() and not tribe and not self.lowercase:
            self.kept[(name, m.group(0))] += 1
            return m.group(0)
        if plural and not tribe:  # a lore name + "s" may be another word ("Ochres"): only the name part
            self.fixed[(name, word)] += 1
            return name + plural
        self.fixed[(name, m.group(0))] += 1
        return name + ("s" if plural else "")

    def text(self, s):
        return self.rx.sub(self._sub, s) if isinstance(s, str) and s else s


def fix_row(row, norm, roles):
    for key in CHAT_KEYS:
        msgs = row.get(key)
        if isinstance(msgs, list):
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = next((m[k] for k in ROLE_KEYS if k in m), None)
                if role in roles:
                    for k in TEXT_KEYS:
                        if k in m:
                            m[k] = norm.text(m[k])
            return row
    if "text" in row:
        row["text"] = norm.text(row["text"])
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsonl", nargs="?", help="SFT / CPT .jsonl to normalize (not needed with --export)")
    ap.add_argument("--tokens", action="append", required=True,
                    help="tribe_tokens.json of a model (repeatable: the names of all are used)")
    ap.add_argument("--names-csv", help="also every name of this lore_tokens_rank.py CSV (English words skipped)")
    ap.add_argument("--export", help="write the name list + one regex per name (JSON) and stop")
    ap.add_argument("--out", help="write the normalized file here (default: report only)")
    ap.add_argument("--roles", default=",".join(DEFAULT_ROLES), help="chat roles to normalize")
    ap.add_argument("--caps", action="store_true", help="also ALL-CAPS variants")
    ap.add_argument("--lowercase", action="store_true", help="also all-lowercase variants of lore names")
    args = ap.parse_args(argv)
    names, skipped = load_names(args.tokens, args.names_csv)
    if args.export:
        rules = [{"name": n, "kind": "tribe" if t else "lore", "find": name_rule(n, t, args.caps, args.lowercase),
                  "replace": n + "$1"} for n, t in names]
        with open(args.export, "w", encoding="utf-8") as f:
            json.dump({"count": len(names), "rules": rules, "skipped_english_words": skipped}, f,
                      indent=1, ensure_ascii=False)
        print(f"{len(names)} names ({sum(t for _, t in names)} tribes) -> {args.export}"
              + (f"; {len(skipped)} English-word names skipped" if skipped else ""))
        return
    if not args.jsonl:
        sys.exit("give a .jsonl to normalize, or --export")
    if args.out and args.out == args.jsonl:
        sys.exit("--out must be a new file")
    norm = Normalizer(names, args.caps, args.lowercase)
    roles = set(args.roles.split(","))
    rows = changed = 0
    out = open(args.out, "w", encoding="utf-8") if args.out else None
    with open(args.jsonl, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows += 1
            row = json.loads(line)
            before = sum(norm.fixed.values())
            row = fix_row(row, norm, roles)
            changed += sum(norm.fixed.values()) > before
            if out:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    if out:
        out.close()
    print(f"{rows:,} rows, {changed:,} changed, {sum(norm.fixed.values()):,} spellings fixed, "
          f"{sum(norm.kept.values()):,} kept (ALL CAPS / lowercase lore names)")
    for title, c in (("fixed", norm.fixed), ("kept", norm.kept)):
        if c:
            print(f"{title}: " + ", ".join(f"{v!r} x{n}" for (_, v), n in c.most_common(25)))
    print(f"wrote {args.out}" if args.out else "report only: add --out <new file> to write")


if __name__ == "__main__":
    main()
