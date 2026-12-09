#!/usr/bin/env python
"""Mark a GGUF's added name tokens USER_DEFINED (token type 4), in place.

    python gguf_user_defined.py model-Q4_K_M.gguf --tokenizer <HF model folder>            # dry run
    python gguf_user_defined.py model-Q4_K_M.gguf --tokenizer <HF model folder> --write    # patch

Why: tribe_tokens.py add reuses Gemma 4's <unusedN> slots, which sit INSIDE the base vocab
(ids < 262,144). llama.cpp's converter (gguf.LlamaHfVocab, used for Gemma 4) only gives added
tokens beyond the base vocab the USER_DEFINED type; the renamed slots come out NORMAL. llama.cpp
produces a NORMAL token only through BPE merges, and no merge builds " Darkstalker", so the names
would be split into pieces again: not what the model was trained on. USER_DEFINED tokens are
matched in the raw text before anything else (like the HF tokenizer's normalized=False added
tokens) and printed as is.
Ripple / Llama 3 don't need this: their new tokens sit beyond the base vocab and already come out
USER_DEFINED (<think> / </think> look special and come out CONTROL, which the chat parsers expect).

Which tokens: every added token of the HF folder's tokenizer.json with "special": false (the
tribe / lore names; works for older tribe-token models too). Each one's GGUF text must equal its
HF content, or nothing is written. Only the token-type array changes (same size, patched in place
with a memory map): no reconversion, no requantization, every quant of the repo takes seconds.
"""
import argparse
import json
import sys
from pathlib import Path


def added_names(folder):
    with open(Path(folder) / "tokenizer.json", encoding="utf-8") as f:
        tj = json.load(f)
    return {a["id"]: a["content"] for a in tj.get("added_tokens", []) if not a.get("special")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf", nargs="+", help="GGUF file(s) (every shard of a split model holds the vocab only in the first)")
    ap.add_argument("--tokenizer", required=True, help="HF model folder whose tokenizer.json has the added tokens")
    ap.add_argument("--write", action="store_true", help="patch the files (default: only report)")
    args = ap.parse_args(argv)

    from gguf import GGUFReader, TokenType

    want = added_names(args.tokenizer)
    if not want:
        sys.exit(f"{args.tokenizer}/tokenizer.json has no non-special added tokens")
    for path in args.gguf:
        r = GGUFReader(path, "r+" if args.write else "r")
        toks, types = r.fields.get("tokenizer.ggml.tokens"), r.fields.get("tokenizer.ggml.token_type")
        if toks is None or types is None:
            print(f"{path}: no vocab (a later shard of a split model?), skipped")
            continue
        n = len(toks.data)
        bad, todo, done = [], [], 0
        for i, text in sorted(want.items()):
            if i >= n:
                bad.append(f"id {i} beyond the GGUF's {n} tokens")
                continue
            got = bytes(toks.parts[toks.data[i]]).decode("utf-8", errors="replace")
            if got != text:
                bad.append(f"id {i}: GGUF {got!r} != tokenizer {text!r}")
                continue
            t = int(types.parts[types.data[i]][0])
            if t == TokenType.USER_DEFINED:
                done += 1
            else:
                todo.append((i, text, TokenType(t).name))
        if bad:
            print(f"{path}: {len(bad)} mismatch(es), nothing written:\n  " + "\n  ".join(bad[:10]))
            continue
        print(f"{path}: {len(want)} added tokens, {done} already USER_DEFINED, {len(todo)} to mark"
              + (": " + ", ".join(f"{i} {t!r} ({k})" for i, t, k in todo[:6]) + (" ..." if len(todo) > 6 else "")
                 if todo else ""))
        if todo and args.write:
            for i, _, _ in todo:
                types.parts[types.data[i]][0] = int(TokenType.USER_DEFINED)
            r.data.flush()
            print(f"  patched {len(todo)} token types")
    if not args.write:
        print("dry run: add --write to patch")


if __name__ == "__main__":
    main()
