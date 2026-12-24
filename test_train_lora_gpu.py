"""GPU test for LoRA + train_phases in micro_engram.train (one GPU, NCCL). Run: python test_train_lora_gpu.py

What the CPU test (test_train_lora.py) can't cover: a 4-bit NF4 base (bitsandbytes) under the LoRA
wrappers, FSDP2 with the CUDA mixed-precision path, fused AdamW, NCCL. Tiny Gemma 4 from test_train.py:
  1. every LoRA wrapper sits on a bitsandbytes Linear4bit; the run goes through Trainer.train()
     (phases lora -> engram -> both), the loss stays sane, the adapter + engram are written
  2. LoRA moved in the LoRA phases only, the engram only once it trains
  3. resumed from a checkpoint in the middle (the engram-only phase), the run ends with the same
     adapter, trained table and new rows, and the same loss log, as the uninterrupted run
The run also trains the whole table (embedding_lr) and the new rows (tokens_lr).
Needs CUDA + bitsandbytes; runs in a minute on a small card (written on a Quadro P620).
OFFLOAD=1: the same with fsdp_config.offload_params (FSDP's shards, LoRA's included, on the CPU).
"""
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

from test_train import base_cfg, make_assets  # noqa: E402

os.environ.pop("MICRO_ENGRAM_CPU", None)  # test_train sets it for its CPU tests
FAIL = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""), flush=True)
    if not ok:
        FAIL.append(name)


def run(cfg_dict):
    from micro_engram.train.config import load_config
    from micro_engram.train.loop import Trainer

    t = Trainer(load_config(cfg_dict))
    t.build()
    return t


def adapter(folder):
    from safetensors.torch import load_file

    return load_file(os.path.join(folder, "adapter_model.safetensors"))


def log(folder):
    with open(os.path.join(folder, "train_log.jsonl")) as f:
        return [json.loads(x) for x in f]


def main():
    if not torch.cuda.is_available():
        print("no CUDA: skipped")
        return
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29690", RANK="0", WORLD_SIZE="1", LOCAL_RANK="0")
    root = tempfile.mkdtemp(prefix="me_lora_gpu_")
    try:
        model_dir, data = make_assets(root)
        ids = list(range(20, 30))
        tok_json = os.path.join(root, "tribe_tokens.json")
        with open(tok_json, "w") as f:
            json.dump({"tokens": [{"id": i} for i in ids]}, f)
        phases = [{"until_epoch": 0.5, "train": ["lora", "tokens", "embeddings"]}, {"until_epoch": 0.75, "train": ["engram"]},
                  {"until_epoch": 1.0, "train": ["lora", "engram", "tokens", "embeddings"]}]
        cfg = base_cfg(root, model_dir, data, os.path.join(root, "a"), load_in_4bit=True, adapter="qlora", lora_r=8,
                       lora_alpha=8, lora_lr=1e-2, peft_use_rslora=True, train_phases=phases,
                       lr_scheduler="constant", save_steps=1, gradient_accumulation_steps=1, tokens_lr=5e-3,
                       new_tokens=tok_json, embedding_lr=1e-3,
                       fsdp_config={"offload_params": os.environ.get("OFFLOAD") == "1"},
                       micro_engram_dtype=os.environ.get("ENGRAM_DTYPE") or None)
        t = run(cfg)
        bases = {type(w.base).__name__ for w in t.lora.values()}
        check("every LoRA wrapper sits on a bitsandbytes Linear4bit (NF4 base)", bases == {"Linear4bit"}, bases)
        off = os.environ.get("OFFLOAD") == "1"
        check("LoRA optimizer: fused CUDA AdamW, or plain with offload_params (its shards on the CPU)",
              bool(t.lora_opt.defaults.get("fused")) != off and all((p.device.type == "cpu") == off for p in t.lora_params))
        n = t.plan.steps_per_epoch(0)
        from micro_engram.train.lora import _full

        lora0 = {k: _full(v.detach()).clone() for k, v in t.lora_named}
        t.train()
        a = adapter(os.path.join(root, "a"))
        la = log(os.path.join(root, "a"))
        phase_seq = [x["phase"] for x in la]
        check(f"Trainer.train() ran {n} steps through the phases", len(la) == n
              and phase_seq[0] == "embeddings+lora+tokens" and phase_seq[-1] == "embeddings+engram+lora+tokens"
              and "engram" in phase_seq, phase_seq)
        lo = [x["loss"] for x in la]
        # random-word data: the loss starts near its floor (ln 392 = 5.97), so it can't fall much; what
        # matters on the GPU is that nothing blows up with every part training
        check("loss stays finite and does not diverge (all parts training on the GPU)",
              all(x == x and abs(x) < 1e4 for x in lo) and sum(lo[-10:]) / 10 < sum(lo[:10]) / 10 + 0.3, lo)
        moved = {k: not torch.equal(v, _full(t.lora_named[i][1].detach()))
                 for i, (k, v) in enumerate(lora0.items())}
        check("LoRA trained (adapter_B no longer zero)", any(moved.values())
              and any(v.abs().sum() > 0 for k, v in a.items() if k.endswith("lora_B.weight")))
        check("engram written, adapter written",
              os.path.isdir(os.path.join(root, "a", "micro_engram_rows"))
              and os.path.isfile(os.path.join(root, "a", "adapter_config.json")))
        eng_only = [x for x in la if x["phase"] == "engram"]
        check("engram-only steps log no LoRA LR; LoRA steps log no engram LR",
              all("lora_lr" not in x and "learning_rate" in x for x in eng_only)
              and all("learning_rate" not in x and "lora_lr" in x and "embedding_lr" in x and "tokens_lr" in x
                      for x in la if x["phase"] == "embeddings+lora+tokens"))
        del t
        torch.cuda.empty_cache()

        # resume from the middle of the engram-only phase
        k = [i + 1 for i, x in enumerate(la) if x["phase"] == "engram"][0]
        b_dir = os.path.join(root, "b")
        os.makedirs(b_dir)
        shutil.copytree(os.path.join(root, "a", f"checkpoint-{k}"), os.path.join(b_dir, f"checkpoint-{k}"))
        t2 = run({**cfg, "output_dir": b_dir})
        t2.train()
        b = adapter(b_dir)
        lb = log(b_dir)
        from safetensors.torch import load_file

        for extra in ("micro_engram_new_rows.safetensors", "micro_engram_base_params.rank0.safetensors"):
            a.update({f"{extra}:{k}": v for k, v in load_file(os.path.join(root, "a", extra)).items()})
            b.update({f"{extra}:{k}": v for k, v in load_file(os.path.join(b_dir, extra)).items()})
        diff = max(float((a[x].float() - b[x].float()).abs().max()) for x in a)
        scale = max(float(a[x].float().abs().max()) for x in a)
        check(f"resume from checkpoint-{k} (engram-only phase): same final adapter, table and new rows as the "
              "uninterrupted run",
              diff <= 1e-3 * scale, f"max diff {diff:.2e} (values up to {scale:.2e})")
        tail_a = [x["loss"] for x in la[k:]]
        tail_b = [x["loss"] for x in lb]
        check("resumed steps: same losses", len(tail_b) == len(tail_a)
              and all(abs(p - q) < 1e-3 * max(1, abs(p)) for p, q in zip(tail_a, tail_b)), (tail_a, tail_b))
        del t2
    finally:
        shutil.rmtree(root, ignore_errors=True)
        import torch.distributed as dist

        if dist.is_initialized():
            dist.destroy_process_group()
    print(f"\n{'ALL PASSED' if not FAIL else f'{len(FAIL)} FAILED: {FAIL}'}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
