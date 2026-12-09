"""CPU test for tribe_tokens.py add. Run: python test_tribe_tokens.py

A byte-level BPE tokenizer (leading spaces belong to the word, like Ripple's), a tiny untied
Llama with spare vocab rows saved in 2 shards, and a tribes.json with 2 dragon tribes + 1 other:
  1. 2 tribes x 2 names x {" X", "X"} = 8 tokens at the first free ids, inside the model's rows
  2. each form is one token in running text, at line start, in plural and possessive use
  3. new rows == the " dragon" / "dragon" rows, in embed_tokens AND lm_head; all other rows equal
  4. the model's shape is unchanged; the untouched shard is hard-linked
  5. tribe_tokens.json maps every id to its text, tribe and source row
  6. a name that's already a single token, or too few free rows, is refused
"""
import json
import os
import subprocess
import sys
import tempfile

import torch
from safetensors.torch import load_file

ROOT = os.path.dirname(os.path.abspath(__file__))
FAIL = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAIL.append(name)


def make_tokenizer(folder):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    corpus = ["the dragon flew over the sea", "dragon wings and a dragon tail", "a small dragon slept",
              "the sky was blue", "wings of fire", "the night was dark and cold", "sand and sea and sky"] * 50
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=300, special_tokens=["<pad>"],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>")
    tok.save_pretrained(folder)
    return tok


def make_model(folder, vocab):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(vocab_size=vocab, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=False)
    torch.manual_seed(0)
    m = LlamaForCausalLM(cfg)
    m.save_pretrained(folder, safe_serialization=True, max_shard_size="20KB")
    return m


def run(*args):
    return subprocess.run([sys.executable, os.path.join(ROOT, "tribe_tokens.py"), *args],
                          capture_output=True, text=True, timeout=600)


def main():
    from transformers import AutoTokenizer

    with tempfile.TemporaryDirectory() as tmp:
        base = os.path.join(tmp, "base")
        os.makedirs(base)
        tok = make_tokenizer(base)
        n0 = len(tok)
        make_model(base, n0 + 20)
        tribes = os.path.join(tmp, "tribes.json")
        lore = {"SkyWing": "SkyWings have red scales and the largest wings. A SkyWing flies over the sea and sky.",
                "NightWing": "NightWings are dark dragons. The NightWing reads minds at night, unlike a SkyWing."}
        json.dump({"tribes": {"SkyWing": {"names": ["SkyWing", "SkyWings"], "dragon": True,
                                          "lore": {"title": "SkyWings", "text": lore["SkyWing"]}},
                              "NightWing": {"names": ["NightWing", "NightWings"], "dragon": True,
                                            "lore": {"title": "NightWings", "text": lore["NightWing"]}},
                              "Scavenger": {"names": ["scavenger"], "dragon": False}}}, open(tribes, "w"))
        out = os.path.join(tmp, "out")
        p = run("add", "--base", base, "--tribes", tribes, "--out", out, "--plurals")
        check("add runs", p.returncode == 0, p.stdout[-600:] + p.stderr[-1500:])
        if p.returncode:
            sys.exit(1)
        info = json.load(open(os.path.join(out, "tribe_tokens.json")))
        new = info["tokens"]
        check("8 tokens (2 dragon tribes x 2 names x 2 forms) at the first free ids",
              len(new) == 8 and [e["id"] for e in new] == list(range(n0, n0 + 8)), [e["text"] for e in new])
        t2 = AutoTokenizer.from_pretrained(out)
        ids = {e["text"]: e["id"] for e in new}
        cases = {"The SkyWings flew.": [ids[" SkyWings"]], "SkyWing at dawn": [ids["SkyWing"]],
                 "a NightWing's eyes": [ids[" NightWing"]], "two NightWings and a SkyWing": [ids[" NightWings"], ids[" SkyWing"]]}
        for text, want in cases.items():
            got = t2(text, add_special_tokens=False).input_ids
            check(f"tokenizes {text!r} with the tribe tokens", all(w in got for w in want), t2.convert_ids_to_tokens(got))
        check("decoding gives the text back", t2.decode(t2("The SkyWings flew.", add_special_tokens=False).input_ids)
              == "The SkyWings flew.")

        def load_all(folder):
            sd = {}
            for f in os.listdir(folder):
                if f.endswith(".safetensors"):
                    sd.update(load_file(os.path.join(folder, f)))
            return sd

        b, o = load_all(base), load_all(out)
        d_sp = tok(" dragon", add_special_tokens=False).input_ids[0]
        d_bare = tok("dragon", add_special_tokens=False).input_ids[0]
        for key in ("model.embed_tokens.weight", "lm_head.weight"):
            ok_rows = all(torch.equal(o[key][e["id"]], b[key][d_sp if e["text"].startswith(" ") else d_bare]) for e in new)
            mask = torch.ones(b[key].shape[0], dtype=torch.bool)
            mask[n0:n0 + 8] = False
            check(f"{key}: new rows == ' dragon' / 'dragon' rows, every other row unchanged",
                  ok_rows and torch.equal(o[key][mask], b[key][mask]))
        check("model shape unchanged (same tensors, same shapes)",
              set(o) == set(b) and all(o[k].shape == b[k].shape for k in b))
        rewritten = {json.load(open(os.path.join(base, "model.safetensors.index.json")))["weight_map"][k]
                     for k in ("model.embed_tokens.weight", "lm_head.weight")}
        others = [f for f in os.listdir(base) if f.endswith(".safetensors") and f not in rewritten]
        check("untouched shards are hard-linked", others and all(
            os.stat(os.path.join(base, f)).st_ino == os.stat(os.path.join(out, f)).st_ino for f in others), others)
        check("tribe_tokens.json: text, tribe and source row per id",
              all(set(e) == {"id", "text", "tribe", "from"} for e in new)
              and {e["tribe"] for e in new} == {"SkyWing", "NightWing"})

        # the Gemma recipe: singular only (a plural = the singular token + "s"), plus an extra name
        out_s = os.path.join(tmp, "singular")
        p = run("add", "--base", base, "--tribes", tribes, "--out", out_s, "--extra", "AllWing")
        info_s = json.load(open(os.path.join(out_s, "tribe_tokens.json")))
        t_s = AutoTokenizer.from_pretrained(out_s)
        sid = {e["text"]: e["id"] for e in info_s["tokens"]}
        got = t_s("The SkyWings flew.", add_special_tokens=False).input_ids
        check("default (Gemma recipe): singular + --extra AllWing = 6 tokens; a plural = singular token + 's'",
              p.returncode == 0 and len(sid) == 6 and " AllWing" in sid and " SkyWings" not in sid
              and sid[" SkyWing"] in got and t_s.decode(got) == "The SkyWings flew.",
              (sorted(sid), t_s.convert_ids_to_tokens(got)))
        p = run("add", "--base", out, "--tribes", tribes, "--out", os.path.join(tmp, "again"), "--plurals")
        check("refuses names that are already single tokens", p.returncode != 0 and "already a single token" in p.stdout + p.stderr)
        small = os.path.join(tmp, "small")
        os.makedirs(small)
        make_tokenizer(small)
        make_model(small, n0 + 4)
        p = run("add", "--base", small, "--tribes", tribes, "--out", os.path.join(tmp, "small_out"), "--plurals")
        check("refuses when the model has too few free rows", p.returncode != 0 and "exceed" in p.stdout + p.stderr)

        # ---- stage 1 on the singular folder (6 tokens; AllWing never appears in the lore) ----
        sys.path.insert(0, ROOT)
        import tribe_tokens as tt
        from transformers import AutoModelForCausalLM

        first, n = info_s["first_id"], len(info_s["tokens"])
        m0 = AutoModelForCausalLM.from_pretrained(out_s, torch_dtype=torch.float32).eval()
        x = torch.tensor([t_s(lore["NightWing"], add_special_tokens=False).input_ids])
        with torch.no_grad():
            ref = m0(input_ids=x).logits
        s0 = load_all(out_s)
        E0 = s0["model.embed_tokens.weight"][first:first + n].clone()
        H0 = s0["lm_head.weight"][first:first + n].clone()
        m0.requires_grad_(False)
        with torch.no_grad():  # the model's own rows -> something else, so only the hooks can give `ref` back
            m0.model.embed_tokens.weight[first:first + n] = 7.0
            m0.lm_head.weight[first:first + n] = -7.0
        rows = tt.NewRows(m0, first, E0, H0)
        got = m0(input_ids=x).logits
        check("hooks splice the rows: same logits as the model holding those rows", torch.allclose(got, ref, atol=1e-5),
              (got - ref).abs().max().item())
        got[0, :-1].float().log_softmax(-1).gather(-1, x[0, 1:, None]).sum().neg().backward()
        check("gradient reaches the new embed rows (in the input) and every new head row",
              rows.E.grad is not None and rows.E.grad.abs().sum() > 0 and bool((rows.H.grad.abs().sum(-1) > 0).all()))
        check("nothing else gets a gradient", all(p.grad is None for p in m0.parameters()))
        rows.remove()

        out_1 = os.path.join(tmp, "s1")
        p = run("stage1", "--base", out_s, "--tribes", tribes, "--out", out_1, "--cpu", "--epochs", "8", "--batch", "1",
                "--lr", "3e-2", "--warmup", "1")
        check("stage1 runs", p.returncode == 0, p.stdout[-800:] + p.stderr[-2000:])
        if p.returncode:
            print(p.stdout, p.stderr)
            sys.exit(1)
        losses = [float(l.split("loss ")[1].split()[0]) for l in p.stdout.splitlines() if l.startswith("epoch ")]
        check("loss goes down", len(losses) == 8 and losses[-1] < losses[0], losses)
        s1 = load_all(out_1)
        aw = [i for i, e in enumerate(info_s["tokens"]) if "AllWing" in e["text"]]
        seen = [i for i in range(n) if i not in aw]
        for key, init in (("model.embed_tokens.weight", E0), ("lm_head.weight", H0)):
            mask = torch.ones(s1[key].shape[0], dtype=torch.bool)
            mask[first:first + n] = False
            check(f"{key}: only the new rows changed", torch.equal(s1[key][mask], s0[key][mask]))
        moved_e = (s1["model.embed_tokens.weight"][first:first + n] - E0).norm(dim=-1)
        moved_h = (s1["lm_head.weight"][first:first + n] - H0).norm(dim=-1)
        check("embed rows of tokens in the lore moved, AllWing's (never an input) did not",
              bool((moved_e[seen] > 0).all()) and bool((moved_e[aw] == 0).all()), moved_e.tolist())
        check("every head row moved (AllWing's pushed down)", bool((moved_h > 0).all()), moved_h.tolist())
        check("other tensors identical", all(torch.equal(s1[k], s0[k]) for k in s0
                                             if k not in ("model.embed_tokens.weight", "lm_head.weight")))
        i1 = json.load(open(os.path.join(out_1, "tribe_tokens.json")))
        fp = torch.load(os.path.join(out_1, "tribe_rows_stage1_fp32.pt"))
        check("tribe_tokens.json keeps the tokens and records stage1; fp32 rows saved",
              i1["tokens"] == info_s["tokens"] and i1["stage1"]["epochs"] == 8
              and torch.equal(fp["rows"]["lm_head.weight"], s1["lm_head.weight"][first:first + n]))
        check("tokenizer copied", AutoTokenizer.from_pretrained(out_1)("The SkyWing", add_special_tokens=False).input_ids
              == t_s("The SkyWing", add_special_tokens=False).input_ids)
        p = run("show", out_1)
        check("show prints the per-token table", p.returncode == 0 and "▁SkyWing" in p.stdout and "head cos" in p.stdout,
              p.stdout[-500:] + p.stderr[-800:])
        print(p.stdout)
    print(f"\n{'ALL PASSED' if not FAIL else f'{len(FAIL)} FAILED: {FAIL}'}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
