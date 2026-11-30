"""2-process CPU test for patches.average_tokens_across_devices. Run: python test_avg_tokens.py

Two processes (gloo) each run one HF Trainer step (gradient accumulation 2) on a tiny Gemma 4,
on rows with very uneven trained-token counts (1/3/9/15: every split between the ranks gives
unequal per-rank totals). The synced gradient is compared with a single-process reference: the
per-token mean over ALL rows.
  1. with average_tokens_across_devices=False (what Axolotl forces): differs from the reference
  2. after the patch: equals the reference
"""
import os
import socket
import sys
import tempfile

import torch
import torch.multiprocessing as mp

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

FAIL = []
TRAINED = [1, 3, 9, 15]
S = 16


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""), flush=True)
    if not ok:
        FAIL.append(name)


def make_rows():
    g = torch.Generator().manual_seed(5)
    rows = []
    for n in TRAINED:
        ids = torch.randint(3, 64, (S,), generator=g)
        lab = torch.full((S,), -100)
        lab[S - n:] = ids[S - n:]
        rows.append({"input_ids": ids, "labels": lab})
    return rows


def model():
    from test_axolotl_port import tiny_gemma4

    base = tiny_gemma4()

    class Model(type(base)):
        accepts_loss_kwargs = True

    m = Model(base.config)
    m.load_state_dict(base.state_dict())
    return m


def reference_grad():
    m = model()
    tot, cnt = 0.0, 0
    for r in make_rows():
        logits = m(input_ids=r["input_ids"][None]).logits[0, :-1].float()
        t = r["labels"][1:]
        tot = tot + torch.nn.functional.cross_entropy(logits, t, ignore_index=-100, reduction="sum")
        cnt += int((t != -100).sum())
    (tot / cnt).backward()
    return m.lm_head.weight.grad.clone()


def worker(rank, world, port, patched, q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank),
                      WORLD_SIZE=str(world), LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE=str(world))
    from transformers import Trainer, TrainerCallback, TrainingArguments

    from micro_engram.axolotl_port import patches

    m = model()
    m.train()
    got = {}

    class Grab(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, model=None, **kw):
            got["g"] = model.lm_head.weight.grad.clone()

    with tempfile.TemporaryDirectory() as d:
        args = TrainingArguments(output_dir=d, per_device_train_batch_size=1, gradient_accumulation_steps=2,
                                 max_steps=1, learning_rate=0.0, max_grad_norm=0.0, report_to=[], use_cpu=True,
                                 ddp_backend="gloo", remove_unused_columns=False, logging_strategy="no",
                                 save_strategy="no", dataloader_num_workers=0)
        t = Trainer(model=m, args=args, train_dataset=make_rows(), callbacks=[Grab()])
        t.args.average_tokens_across_devices = False  # what Axolotl forces
        info = patches.average_tokens_across_devices(t) if patched else None
        t.train()
    if rank == 0:
        q.put((got["g"].numpy().copy(), info))  # plain array: a shared tensor dies with the worker


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run(patched):
    ctx = mp.get_context("spawn")
    q = ctx.SimpleQueue()
    mp.spawn(worker, args=(2, free_port(), patched, q), nprocs=2, join=True)
    g, info = q.get()
    return torch.from_numpy(g), info


def rel(a, b):
    return float((a - b).norm() / b.norm())


def main():
    ref = reference_grad()
    g_off, _ = run(False)
    g_on, info = run(True)
    check("patch: flag turned on", info["before"] is False and info["after"] is True, info)
    check("2 GPUs, flag off (Axolotl's default): gradient != per-token mean over all GPUs", rel(g_off, ref) > 0.02,
          rel(g_off, ref))
    check("2 GPUs, after the patch: gradient == per-token mean over all GPUs", rel(g_on, ref) < 1e-4, rel(g_on, ref))
    print(f"\n{'ALL PASSED' if not FAIL else f'{len(FAIL)} FAILED: {FAIL}'}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
