"""CPU test for merge_lora.py with trained base params (micro_engram_base_params.rank*).
Run: python test_merge_lora.py

A 2-shard base model (safetensors), a LoRA on q_proj, and trained embeddings + value_res_lambda
split over 2 ranks in the plugin's file format:
  1. the trained tensors replace the base ones (embedding rows from both ranks, lambda)
  2. the LoRA delta is still merged; every other tensor is untouched
  3. --no-base-params keeps the base values
  4. a missing rank file stops the script before anything is written
logbar (the script's logger) is replaced by a stub when it isn't installed.
"""
import json
import math
import os
import subprocess
import sys
import tempfile

import torch
from safetensors.torch import load_file, save_file

ROOT = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(ROOT, "merge_lora.py")
FAIL = []

STUB = '''
class _PB:
    def __init__(self, it): self.it = list(it)
    def title(self, *a): return self
    def manual(self): return self
    def subtitle(self, *a): return self
    def draw(self): pass
    def __iter__(self): return iter(self.it)
class LogBar:
    @staticmethod
    def shared(): return LogBar()
    def info(self, m): print("INFO", m)
    def debug(self, m): pass
    def error(self, m): print("ERROR", m)
    def pb(self, it): return _PB(it)
'''


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAIL.append(name)


def make(tmp):
    torch.manual_seed(0)
    V, D = 10, 6
    base = os.path.join(tmp, "base")
    lora = os.path.join(tmp, "lora")
    os.makedirs(base)
    os.makedirs(lora)
    s1 = {"model.embed_tokens.weight": torch.randn(V, D).bfloat16(),
          "model.layers.0.self_attn.q_proj.weight": torch.randn(D, D).bfloat16(),
          "model.layers.0.self_attn.value_res_lambda": torch.tensor([-2.5]).bfloat16()}
    s2 = {"model.layers.1.self_attn.value_res_lambda": torch.tensor([1.0]).bfloat16(),
          "model.norm.weight": torch.ones(D).bfloat16(),
          "lm_head.weight": torch.randn(V, D).bfloat16()}
    save_file(s1, os.path.join(base, "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
    save_file(s2, os.path.join(base, "model-00002-of-00002.safetensors"), metadata={"format": "pt"})
    open(os.path.join(base, "config.json"), "w").write("{}")
    A, B = torch.randn(2, D), torch.randn(D, 2)
    save_file({"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": A,
               "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": B},
              os.path.join(lora, "adapter_model.safetensors"))
    json.dump({"r": 2, "lora_alpha": 2, "use_rslora": True}, open(os.path.join(lora, "adapter_config.json"), "w"))
    # trained base params, 2 ranks (rows 0-4 / 5-9; lambda on rank 0), as the plugin writes them
    emb = torch.randn(V, D)
    lam0, lam1 = torch.tensor([-1.0]), torch.tensor([0.5])
    names = {"model.embed_tokens.weight": [V, D], "model.layers.0.self_attn.value_res_lambda": [1],
             "model.layers.1.self_attn.value_res_lambda": [1]}
    for r in range(2):
        per = {"model.embed_tokens.weight": 5, "model.layers.0.self_attn.value_res_lambda": 1,
               "model.layers.1.self_attn.value_res_lambda": 1}
        meta, tens = {}, {}
        for n, shape in names.items():
            start = min(r * per[n], shape[0])
            meta[n] = {"start": start, "global_shape": shape}
            full = {"model.embed_tokens.weight": emb, "model.layers.0.self_attn.value_res_lambda": lam0,
                    "model.layers.1.self_attn.value_res_lambda": lam1}[n]
            part = full[start:start + per[n]]
            if part.numel():
                tens[n] = part.contiguous()
        save_file(tens, os.path.join(lora, f"micro_engram_base_params.rank{r}.safetensors"), metadata={"format": "pt"})
        json.dump({"world": 2, "params": meta}, open(os.path.join(lora, f"micro_engram_base_params.rank{r}.json"), "w"))
    return base, lora, s1, s2, emb, lam0, lam1, A, B


def run(tmp, *args):
    env = dict(os.environ)
    try:
        import logbar  # noqa: F401
    except ImportError:
        stub = os.path.join(tmp, "stub")
        os.makedirs(stub, exist_ok=True)
        open(os.path.join(stub, "logbar.py"), "w").write(STUB)
        env["PYTHONPATH"] = stub + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, SCRIPT, *args], env=env, capture_output=True, text=True, timeout=300)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        base, lora, s1, s2, emb, lam0, lam1, A, B = make(tmp)
        out = os.path.join(tmp, "out")
        p = run(tmp, base, lora, out)
        check("merge runs", p.returncode == 0, p.stdout[-800:] + p.stderr[-800:])
        m = {**load_file(os.path.join(out, "model-00001-of-00002.safetensors")),
             **load_file(os.path.join(out, "model-00002-of-00002.safetensors"))}
        check("trained embedding replaces the base one (rows from both ranks)",
              torch.equal(m["model.embed_tokens.weight"], emb.bfloat16()))
        check("trained value_res_lambda replaces the base ones (both shards)",
              torch.equal(m["model.layers.0.self_attn.value_res_lambda"], lam0.bfloat16())
              and torch.equal(m["model.layers.1.self_attn.value_res_lambda"], lam1.bfloat16()))
        scale = 2 / math.sqrt(2)
        want_q = (s1["model.layers.0.self_attn.q_proj.weight"].float() + scale * (B @ A)).bfloat16()
        check("LoRA still merged into q_proj", torch.equal(m["model.layers.0.self_attn.q_proj.weight"], want_q))
        check("other tensors untouched", torch.equal(m["lm_head.weight"], s2["lm_head.weight"])
              and torch.equal(m["model.norm.weight"], s2["model.norm.weight"]))
        check("dtype kept (bf16)", m["model.embed_tokens.weight"].dtype == torch.bfloat16)
        check("log reports the replacement", "Trained base params:     3/3 replaced" in p.stdout, p.stdout[-400:])

        out2 = os.path.join(tmp, "out2")
        p = run(tmp, base, lora, out2, "--no-base-params")
        m2 = load_file(os.path.join(out2, "model-00001-of-00002.safetensors"))
        check("--no-base-params keeps the base embedding", p.returncode == 0
              and torch.equal(m2["model.embed_tokens.weight"], s1["model.embed_tokens.weight"]))

        os.remove(os.path.join(lora, "micro_engram_base_params.rank1.json"))
        out3 = os.path.join(tmp, "out3")
        p = run(tmp, base, lora, out3)
        check("a missing rank file stops the merge before writing any shard",
              p.returncode != 0 and not any(f.endswith(".safetensors") for f in os.listdir(out3) if os.path.isdir(out3)),
              p.stdout[-400:])
    print(f"\n{'ALL PASSED' if not FAIL else f'{len(FAIL)} FAILED: {FAIL}'}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
