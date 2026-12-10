#!/usr/bin/env python
"""Spell the added name tokens canonically in an SFT / CPT .jsonl, so the model learns ONE form.

    python normalize_names.py data.jsonl --tokens <model>/tribe_tokens.json                 # report only
    python normalize_names.py data.jsonl --tokens <model>/tribe_tokens.json --out fixed.jsonl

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


def load_names(path):
    """[(canonical name, is_tribe)] from tribe_tokens.json (literals such as <think> skipped)."""
    with open(path, encoding="utf-8") as f:
        info = json.load(f)
    out, seen = [], set()
    for e in info["tokens"]:
        kind = e.get("kind", "tribe" if e.get("tribe") else "lore")
        name = e.get("name") or e["text"].lstrip(" ")
        if kind == "literal" or name in seen:
            continue
        seen.add(name)
        out.append((name, kind == "tribe"))
    return out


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
    ap.add_argument("jsonl")
    ap.add_argument("--tokens", required=True, help="tribe_tokens.json of the model (the canonical names)")
    ap.add_argument("--out", help="write the normalized file here (default: report only)")
    ap.add_argument("--roles", default=",".join(DEFAULT_ROLES), help="chat roles to normalize")
    ap.add_argument("--caps", action="store_true", help="also ALL-CAPS variants")
    ap.add_argument("--lowercase", action="store_true", help="also all-lowercase variants of lore names")
    args = ap.parse_args(argv)
    if args.out and args.out == args.jsonl:
        sys.exit("--out must be a new file")
    norm = Normalizer(load_names(args.tokens), args.caps, args.lowercase)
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
