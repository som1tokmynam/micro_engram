"""CPU test for micro_engram.axolotl_port.trainable (training base params next to the LoRA) with the
vocab-parallel head. Run: python test_trainable_base.py  (RICURSIVE_MODEL_DIR=... adds Ripple's
value_res_lambda)

3 processes (gloo, CPU, real FSDP2: decoder layers, then root, as Axolotl does), PEFT LoRA on
q/v, the input embeddings trainable (and value_res_lambda for Ricursive), lm_head frozen. Against a
single-process reference with the same LoRA and the same trainable params:
  1. the embedding is an FSDP unit of its own and trainable; lm_head is never called
  2. loss, embedding / value_res_lambda / LoRA gradients == reference
  3. after one AdamW step, the sharded values == reference
  4. save_base_params -> a fresh, sharded, untrained model -> load_base_params gives the trained values
  5. apply_base_params writes them into a saved model's safetensors
"""
import os
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import test_vocab_parallel as TV  # noqa: E402


def lora(model):
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=4, lora_alpha=4, target_modules=["q_proj", "v_proj"], lora_dropout=0.0)
    m = get_peft_model(model, cfg)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.1)
    return m


def setup(kind, sharded, world, mesh=None, head=False):
    """Base model -> (vocab-parallel registration + forward patch) -> PEFT -> unfreeze -> (FSDP)."""
    from micro_engram.axolotl_port import trainable as T
    from micro_engram.axolotl_port import vocab_parallel as VP

    base = TV.build(101)
    if kind == "ricursive":
        from micro_engram.axolotl_port import ricursive as R

        R.patch_ricursive_varlen(base)
    if sharded:
        VP.register_head_units(base)
        VP.install_fully_shard_hook()
        VP.patch_causal_lm(base)
    m = lora(base)
    names = T.unfreeze_base_params(m, value_res=(kind == "ricursive"), embeddings=True, lm_head=head)
    if sharded:
        from torch.distributed.fsdp import fully_shard

        for layer in base.model.layers:
            fully_shard(layer, mesh=mesh, reshard_after_forward=True)
        fully_shard(m, mesh=mesh, reshard_after_forward=True)
    return m, base, names


def full(p):
    return p.full_tensor() if hasattr(p, "full_tensor") else p


def run(rank, world, port, q, kind, tmp, head):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import FSDPModule

    from micro_engram.axolotl_port import trainable as T

    if kind == "ricursive":
        os.environ["RIPPLE_MLP_CHUNK"] = "0"
        from test_ricursive_port import load_remote

        cm, mm = load_remote(os.environ["RICURSIVE_MODEL_DIR"])
        TV.build = lambda V=101: TV.build_ricursive(cm, mm, V)
    res = {}
    V = 101
    data = TV.batches(world, V)
    total = sum(int((lab[:, 1:] != -100).sum()) for _, lab in data)

    # reference: unsharded, the sum over every rank's tokens, one AdamW step
    ref, _, names = setup(kind, False, world, head=head)
    ref.train()
    loss = sum(TV.ref_loss_sum(ref, ids, lab) for ids, lab in data) / total
    loss.backward()
    ref_grads = {T.clean_name(n): p.grad.clone() for n, p in ref.named_parameters() if p.grad is not None}
    opt = torch.optim.AdamW([p for p in ref.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
    opt.step()
    ref_after = {T.clean_name(n): p.detach().clone() for n, p in ref.named_parameters() if p.requires_grad}
    ids, lab = data[rank]

    mesh = init_device_mesh("cpu", (world,))
    m, base, names_s = setup(kind, True, world, mesh, head=head)
    res["names"] = sorted(names_s)
    emb = base.model.embed_tokens
    res["embed_unit_trainable"] = isinstance(emb, FSDPModule) and emb.weight.requires_grad
    calls = {"head": 0}
    base.lm_head.register_forward_pre_hook(lambda *a: calls.__setitem__("head", calls["head"] + 1))
    m.train()
    out = m(input_ids=ids, labels=lab, num_items_in_batch=total)
    out.loss.backward()
    res["head_calls"] = calls["head"]
    worst = {}
    for n, p in m.named_parameters():
        if p.grad is None:
            continue
        c = T.clean_name(n)
        g = full(p.grad) * world  # FSDP averages over ranks; the reference sums them
        r = ref_grads[c]
        worst[c] = float((g - r).abs().max() / (r.abs().max() + 1e-12))
    res["grad_names_match"] = sorted(worst) == sorted(ref_grads)
    res["grad_worst"] = max(worst.values())
    res["grad_embed"] = max(v for k, v in worst.items() if "embed_tokens" in k)
    res["grad_vr"] = max([v for k, v in worst.items() if "value_res_lambda" in k] or [0.0])
    res["grad_head"] = max([v for k, v in worst.items() if k == "lm_head.weight"] or [0.0])
    for p in m.parameters():
        if p.grad is not None:
            p.grad.mul_(world)  # sum over ranks, as the reference step
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
    opt.step()
    after = {T.clean_name(n): full(p).detach() for n, p in m.named_parameters() if p.requires_grad}
    res["step_worst"] = max(float((after[k] - ref_after[k]).abs().max()) for k in ref_after)

    # save -> fresh sharded model -> load
    folder = os.path.join(tmp, "ckpt")
    T.save_base_params(m, folder)
    dist.barrier()
    m2, base2, _ = setup(kind, True, world, mesh, head=head)
    n_loaded = T.load_base_params(m2, folder)
    trained = {k: v for k, v in after.items() if k in set(names_s)}
    res["loaded"] = n_loaded
    res["roundtrip_worst"] = max(float((full(p).detach() - trained[T.clean_name(n)]).abs().max())
                                 for n, p in m2.named_parameters() if T.clean_name(n) in trained)
    # apply into a saved base model (rank 0)
    if rank == 0:
        from safetensors.torch import load_file

        mdir = os.path.join(tmp, "merged")
        TV.build(101).to(torch.bfloat16).save_pretrained(mdir, safe_serialization=True)
        written = T.apply_base_params(folder, mdir)
        sd = load_file(os.path.join(mdir, "model.safetensors"))
        res["applied"] = sorted(written) == sorted(trained)
        res["applied_worst"] = max(float((sd[k].float() - trained[k]).abs().max() / (trained[k].abs().max() + 1e-12))
                                   for k in trained)
    q.put((rank, res))
    dist.destroy_process_group()


def main():
    world = 3
    fail = []
    cases = [("llama", False, 29711), ("llama", True, 29731)]
    if os.environ.get("RICURSIVE_MODEL_DIR"):
        cases += [("ricursive", False, 29721), ("ricursive", True, 29741)]
    else:
        print("SKIP Ricursive / value_res_lambda case (set RICURSIVE_MODEL_DIR)")

    def check(name, ok, detail=""):
        print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
        if not ok:
            fail.append(name)

    for kind, head, port in cases:
        with tempfile.TemporaryDirectory() as tmp:
            ctx = mp.get_context("spawn")
            q = ctx.Queue()
            ps = [ctx.Process(target=run, args=(r, world, port, q, kind, tmp, head)) for r in range(world)]
            for p in ps:
                p.start()
            results = dict(q.get(timeout=900) for _ in ps)
            for p in ps:
                p.join()
        tag = kind + ("+lm_head" if head else "")
        print(f"-- {tag}")
        n_expected = 1 + (5 if kind == "ricursive" else 0) + (1 if head else 0)
        for r in range(world):
            x = results[r]
            check(f"{tag} rank {r}: {n_expected} base tensors trainable {x['names']}", len(x["names"]) == n_expected)
            check(f"{tag} rank {r}: embedding is its own FSDP unit and trainable; lm_head never called",
                  x["embed_unit_trainable"] and x["head_calls"] == 0, (x["embed_unit_trainable"], x["head_calls"]))
            check(f"{tag} rank {r}: every gradient == reference (embedding {x['grad_embed']:.1e}, "
                  f"value_res {x['grad_vr']:.1e}, lm_head {x['grad_head']:.1e})", x["grad_names_match"] and x["grad_worst"] < 1e-4, x["grad_worst"])
            check(f"{tag} rank {r}: values after one AdamW step == reference", x["step_worst"] < 1e-5, x["step_worst"])
            check(f"{tag} rank {r}: save -> fresh sharded model -> load gives the trained values",
                  x["loaded"] == n_expected and x["roundtrip_worst"] == 0.0, (x["loaded"], x["roundtrip_worst"]))
        x = results[0]
        check(f"{tag}: apply_base_params wrote the trained values into the saved model (bf16)",
              x["applied"] and x["applied_worst"] < 1e-2, (x["applied"], x["applied_worst"]))
    print(f"\n{'ALL PASSED' if not fail else f'{len(fail)} FAILED: {fail}'}")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
