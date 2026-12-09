"""CPU test for tribe_tokens.py add. Run: python test_tribe_tokens.py

A byte-level BPE tokenizer (leading spaces belong to the word, like Ripple's), a tiny untied
Llama with spare vocab rows saved in 2 shards, and a tribes.json with 2 dragon tribes + 1 other:
  1. 2 tribes x 2 names x {" X", "X"} = 8 tokens at the first free ids, inside the model's rows
  2. each form is one token in running text, at line start, in plural and possessive use
  3. new rows == the " dragon" / "dragon" rows, in embed_tokens AND lm_head; all other rows equal
  4. the model's shape is unchanged; the untouched shard is hard-linked
  5. tribe_tokens.json maps every id to its text, tribe and source row
  6. a name that's already a single token, or too few free rows (and no slots), is refused
  7. slot mode (no spare rows, Llama-style <|reserved_special_token_N|> added tokens; Gemma's <unusedN>
     vocab keys are the same code): tribes + lore names (--names) take a contiguous run of slots in
     place (--avoid-ids respected), len(tokenizer) unchanged, the slots become non-special, lore rows
     = mean of the name's pieces, a name whose " Name" form is one token is skipped, other text
     tokenizes as before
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


def load_all(folder):
    out = {}
    for f in os.listdir(folder):
        if f.endswith(".safetensors"):
            out.update(load_file(os.path.join(folder, f)))
    return out


def slots_case(tmp, tribes):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    folder = os.path.join(tmp, "slots")
    os.makedirs(folder)
    corpus = ["the dragon flew over the sea", "dragon wings and a dragon tail", "a small dragon slept",
              "the sky was blue", "wings of fire", "the night was dark and cold", "sand and sea and sky"] * 50
    reserved = [f"<|reserved_special_token_{i}|>" for i in range(12)]
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=300, special_tokens=["<pad>"] + reserved,
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>")
    tok.save_pretrained(folder)
    cfg_path = os.path.join(folder, "tokenizer_config.json")
    cfg = json.load(open(cfg_path))
    tj = json.load(open(os.path.join(folder, "tokenizer.json")))
    cfg["added_tokens_decoder"] = {str(a["id"]): {k: v for k, v in a.items() if k != "id"} for a in tj["added_tokens"]}
    json.dump(cfg, open(cfg_path, "w"))
    make_model(folder, len(tok))  # no spare rows
    names = os.path.join(tmp, "names.txt")
    open(names, "w").write("# lore\nFlamescale\ndragon\n")  # 'dragon': " dragon" is one token -> skipped
    out = os.path.join(tmp, "slots_out")
    p = run("add", "--base", folder, "--tribes", tribes, "--names", names, "--out", out, "--avoid-ids", "1")
    check("slots: add runs", p.returncode == 0, p.stdout + p.stderr)
    if p.returncode != 0:
        return
    info = json.load(open(os.path.join(out, "tribe_tokens.json")))
    new = info["tokens"]
    ids = [e["id"] for e in new]
    t2 = AutoTokenizer.from_pretrained(out)
    check("slots: 4 tribe + 2 lore tokens, contiguous, from id 2 (1 avoided), tokenizer length unchanged",
          info["mode"] == "slots" and len(new) == 6 and ids == list(range(2, 8)) and len(t2) == len(tok)
          and [e["text"] for e in new][-2:] == [" Flamescale", "Flamescale"], (ids, [e["text"] for e in new]))
    s = 'Flamescale met the SkyWings; "NightWing!" said Flamescale.'
    got = t2(s, add_special_tokens=False).input_ids
    by_text = {e["text"]: e["id"] for e in new}
    want = [by_text[t] for t in ("Flamescale", " SkyWing", "NightWing", " Flamescale")]
    check("slots: names are one token each and decode back", all(i in got for i in want)
          and t2.decode(got) == s, t2.convert_ids_to_tokens(got))
    dec = t2.added_tokens_decoder
    check("slots: renamed slots are not special, the others still are",
          not any(dec[i].special for i in ids) and dec[1].special and dec[9].special)
    plain = "the night was dark and cold, a dragon slept"
    check("slots: other text tokenizes as before", t2(plain).input_ids == tok(plain).input_ids)
    b, o = load_all(folder), load_all(out)
    for key in ("model.embed_tokens.weight", "lm_head.weight"):
        mean_ok = all(torch.allclose(o[key][e["id"]], b[key][e["pieces"]].float().mean(0).to(o[key].dtype))
                      for e in new if e["kind"] != "tribe")
        rest = torch.ones(len(b[key]), dtype=torch.bool)
        rest[ids] = False
        check(f"slots: {key}: lore rows = mean of their pieces, other rows untouched",
              mean_ok and torch.equal(o[key][rest], b[key][rest]))
    tc = json.load(open(os.path.join(out, "tokenizer_config.json")))["added_tokens_decoder"]
    check("slots: tokenizer_config added_tokens_decoder rewritten",
          tc[str(ids[-1])]["content"] == "Flamescale" and not tc[str(ids[-1])]["special"])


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
        p = run("add", "--base", base, "--tribes", tribes, "--out", out, "--plurals", "--init", "dragon")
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
              all(set(e) == {"id", "text", "tribe", "name", "kind", "from", "init"} for e in new)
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
        check("too few free rows after the tokenizer: refused (lower --max-names)", p.returncode != 0
              and "free rows after the tokenizer" in p.stdout + p.stderr, p.stdout + p.stderr)
        slots_case(tmp, tribes)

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

        # ---- description init (default of add): dragon row mixed with the tribe's lore direction ----
        tok_s = {e["text"]: e for e in info_s["tokens"]}
        for key in ("model.embed_tokens.weight", "lm_head.weight"):
            def row(t):
                return s0[key][tok_s[t]["id"]]
            dsp, dbare = b[key][d_sp], b[key][d_bare]
            cos = torch.nn.functional.cosine_similarity
            check(f"{key}: tribes with lore start near their dragon row (not a copy), same norm",
                  all(0.3 < cos(row(t), d, dim=0) < 0.999 and torch.isclose(row(t).norm(), d.norm(), rtol=1e-4)
                      for t, d in ((" SkyWing", dsp), ("SkyWing", dbare), (" NightWing", dsp), ("NightWing", dbare))),
                  [(t, round(cos(row(t), dsp if t[0] == " " else dbare, dim=0).item(), 3)) for t in tok_s])
            check(f"{key}: SkyWing and NightWing start apart; AllWing (no lore) is the plain dragon copy",
                  not torch.allclose(row(" SkyWing"), row(" NightWing"))
                  and torch.equal(row(" AllWing"), dsp) and torch.equal(row("AllWing"), dbare))
        check("tribe_tokens.json records the init", info_s["init"] == "description"
              and tok_s[" SkyWing"]["init"] == "dragon+description" and tok_s[" AllWing"]["init"] == "dragon")

        # ---- chunked loss == full-logits loss, same gradient ----
        rows = tt.NewRows(m0, first, E0, H0)
        ids = x[0].tolist()
        lab = [-100] * 5 + ids[5:]
        tot, c, _, _ = tt.seq_loss(m0, ids, lab, first, n, chunk=3)
        tot.backward()
        gE, gH = rows.E.grad.clone(), rows.H.grad.clone()
        rows.E.grad = rows.H.grad = None
        full = torch.nn.functional.cross_entropy(m0(input_ids=x).logits[0, :-1].float(), torch.tensor(lab[1:]),
                                                 reduction="sum", ignore_index=-100)
        full.backward()
        check("chunked loss (chunk=3, masked labels) == full-logits loss, same count and gradients",
              torch.allclose(tot, full, rtol=1e-5) and c == sum(t != -100 for t in lab[1:])
              and torch.allclose(gE, rows.E.grad, atol=1e-6) and torch.allclose(gH, rows.H.grad, atol=1e-6),
              (tot.item(), full.item()))
        rows.remove()

        out_1 = os.path.join(tmp, "s1")
        p = run("stage1", "--base", out_s, "--tribes", tribes, "--out", out_1, "--cpu", "--epochs", "8", "--batch", "1",
                "--lr", "3e-2", "--warmup", "1")
        check("stage1 runs", p.returncode == 0, p.stdout[-800:] + p.stderr[-2000:])
        if p.returncode:
            print(p.stdout, p.stderr)
            sys.exit(1)
        losses = [float(l.split("loss ")[1].split()[0]) for l in p.stdout.splitlines() if l.startswith("step ")]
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
              i1["tokens"] == info_s["tokens"] and i1["stage1"]["steps"] == 16
              and torch.equal(fp["rows"]["lm_head.weight"], s1["lm_head.weight"][first:first + n]))
        check("tokenizer copied", AutoTokenizer.from_pretrained(out_1)("The SkyWing", add_special_tokens=False).input_ids
              == t_s("The SkyWing", add_special_tokens=False).input_ids)
        p = run("show", out_1, "--against", out_s)
        check("show prints the per-token table", p.returncode == 0 and "▁SkyWing" in p.stdout and "head cos" in p.stdout,
              p.stdout[-500:] + p.stderr[-800:])
        print(p.stdout)

        # ---- stage 1 on a prepared SFT dataset (Axolotl: input_ids + labels, prompt masked) ----
        from datasets import Dataset
        rows_ds = []
        for text in ["User: tell me about SkyWings\nAssistant: A SkyWing flies over the sea and sky.",
                     "User: who reads minds?\nAssistant: The NightWing reads minds at night.",
                     "User: hi\nAssistant: the sky was blue and the sea was cold.",
                     "User: tribes?\nAssistant: SkyWing and NightWing dragons, a SkyWing and a NightWing."]:
            ids = t_s(text, add_special_tokens=False).input_ids
            cut = len(t_s(text.split("Assistant:")[0] + "Assistant:", add_special_tokens=False).input_ids)
            rows_ds.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * cut + ids[cut:]})
        dsp_path = os.path.join(tmp, "prepared")
        Dataset.from_list(rows_ds).save_to_disk(dsp_path)
        out_d = os.path.join(tmp, "s1_dataset")
        p = run("stage1", "--base", out_s, "--dataset", dsp_path, "--out", out_d, "--cpu", "--steps", "12",
                "--batch", "2", "--lr", "3e-2", "--warmup", "1", "--loss-chunk", "4", "--log-every", "3")
        check("stage1 --dataset runs (12 steps, chunked loss)", p.returncode == 0, p.stdout[-800:] + p.stderr[-2000:])
        losses = [float(l.split("loss ")[1].split()[0]) for l in p.stdout.splitlines() if l.startswith("step ")]
        check("--dataset: logged every 3 steps, loss goes down", len(losses) == 4 and losses[-1] < losses[0], losses)
        check("--dataset: occurrences counted, 3 of 4 rows hold a tribe token",
              "3 with a tribe token" in p.stdout, p.stdout[:600])
        if p.returncode == 0:
            sd = load_all(out_d)
            mask = torch.ones(sd["lm_head.weight"].shape[0], dtype=torch.bool)
            mask[first:first + n] = False
            check("--dataset: only the new rows changed",
                  all(torch.equal(sd[k][mask], s0[k][mask]) for k in ("model.embed_tokens.weight", "lm_head.weight"))
                  and not torch.equal(sd["lm_head.weight"][first:first + n], H0))
        bad = os.path.join(tmp, "prepared_old_tok")
        Dataset.from_list([{"input_ids": tok("the dragon flew", add_special_tokens=False).input_ids,
                            "labels": tok("the dragon flew", add_special_tokens=False).input_ids}]).save_to_disk(bad)
        p = run("stage1", "--base", out_s, "--dataset", bad, "--out", os.path.join(tmp, "nope"), "--cpu", "--steps", "1")
        check("--dataset without any tribe token (old tokenizer) is refused",
              p.returncode != 0 and "tokenize the dataset" in p.stdout + p.stderr)
    print(f"\n{'ALL PASSED' if not FAIL else f'{len(FAIL)} FAILED: {FAIL}'}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
