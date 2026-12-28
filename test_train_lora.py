"""CPU tests for LoRA + train_phases in micro_engram.train. Run: python test_train_lora.py

Same tiny Gemma 4 / data as test_train.py, 2 processes on gloo:
  1. config: LoRA keys accepted with adapter: lora; rank 1, LoRA keys without adapter and bad
     phases are errors
  2. step 1 (lora_B = 0) gives the plain HF loss; LoRA wraps q/k/v/o/gate/up/down of every layer
  3. phases: LoRA-only steps move only LoRA and never call the engram; engram-only steps move
     only the engram while LoRA still acts (frozen); combined steps move both
  4. LoRA gradients match a single-process reference (HF model + the same adapter, unsharded, bf16):
     cosine of all gradients together and their total size (per-matrix bf16 noise is large here)
  5. the PEFT adapter written by the trainer, loaded with PEFT, gives the trainer's loss
  6. save -> resume -> next step identical (LoRA, its AdamW state, the engram, part starts)
  7. LR per part: warmup from the part's first step, epoch decay counted from its first epoch
  8. new-token rows (tokens_lr): their gradient (input + tied head side, 2 GPUs) matches HF with
     a trainable embedding; a step changes exactly those rows of the vocab shard; resume across a
     phase change is exact; merge_lora.py patches them (and merges the LoRA) into a model that gives
     the trainer's loss
  9. the whole table (embedding_lr): each GPU's rows' gradient (input + tied head side) matches HF;
     with tokens_lr the table moves and the new rows keep their own values; resume is exact;
     merge_lora.py writes the trained table and the merged model gives the trainer's loss
"""
import subprocess
import json
import os
import shutil
import sys
import tempfile

import copy

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["MICRO_ENGRAM_CPU"] = "1"

from test_train import V, _engram_state, _init, _trainer, base_cfg, make_assets  # noqa: E402

FAIL = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""), flush=True)
    if not ok:
        FAIL.append(name)


def lora_cfg(root, model_dir, data, out, **over):
    c = base_cfg(root, model_dir, data, out, adapter="lora", lora_r=4, lora_alpha=8, lora_lr=2e-2,
                 peft_use_rslora=True)
    c.update(over)
    return c


def lora_state(t):
    from micro_engram.train.lora import _full

    return {n: _full(p.detach()).clone() for n, p in t.lora_named}


def changed(a, b):
    return {k for k in a if not torch.equal(a[k], b[k])}


def worker(rank, world, port, root, model_dir, data, q):
    _init(rank, world, port)
    from transformers import Gemma4ForCausalLM

    res = {}
    out = os.path.join(root, "lora_a")
    # 4 steps per epoch on this data: phases at 0.5 / 0.75 / 1.0 = 2 lora, 1 engram, 1 both
    phases = [{"until_epoch": 0.5, "train": ["lora"]}, {"until_epoch": 0.75, "train": ["engram"]},
              {"until_epoch": 1.0, "train": ["lora", "engram"]}]
    cfg = lora_cfg(root, model_dir, data, out, train_phases=phases, lr_scheduler="constant")
    t = _trainer(cfg)
    res["n_wrapped"] = len(t.lora)
    res["steps_per_epoch"] = t.plan.steps_per_epoch(0)

    # 2. step 1 == plain HF (lora_B = 0, engram skipped)
    micro = t.plan.micro_batches(0, 0, rank)
    batches = [t._micro_batch(b) for b in micro]
    ref = Gemma4ForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa")
    s = torch.zeros(2)
    with torch.no_grad():
        for b in batches:
            lg = ref(input_ids=b["input_ids"], position_ids=b["position_ids"]).logits.float()
            s[0] += torch.nn.functional.cross_entropy(lg.reshape(-1, V), b["labels"].reshape(-1), ignore_index=-100,
                                                      reduction="sum")
            s[1] += (b["labels"] != -100).sum()
    dist.all_reduce(s)
    res["ref_loss"] = float(s[0] / s[1])

    calls = {"n": 0}
    for sl in t.slots:
        sl.engram.register_forward_hook(lambda *a: calls.__setitem__("n", calls["n"] + 1))

    # 3. phases, step by step (as the loop drives them)
    hist = []
    for k in range(res["steps_per_epoch"]):
        e0, l0, c0 = _engram_state(t), lora_state(t), calls["n"]
        logs = t.train_step(t.plan.micro_batches(0, k, rank))
        t.global_step += 1
        t.step_in_epoch += 1
        e1, l1 = _engram_state(t), lora_state(t)
        hist.append({"phase": logs["phase"], "loss": logs["loss"], "engram_moved": bool(changed(e0, e1)),
                     "lora_moved": bool(changed(l0, l1)), "engram_calls": calls["n"] - c0,
                     "lora_lr": logs.get("lora_lr"), "lr": logs.get("learning_rate")})
    res["hist"] = hist
    res["first_loss"] = hist[0]["loss"]

    # 4. LoRA gradients == single-process reference (fresh trainer, B randomized, engram off)
    t4 = _trainer(lora_cfg(root, model_dir, data, os.path.join(root, "lora_g"), train_phases=[
        {"until_epoch": 1.0, "train": ["lora"]}], lr_scheduler="constant"))
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for n, p in t4.lora_named:
            full = torch.randn(p.shape, generator=g) * 0.1
            if hasattr(p, "to_local"):
                from torch.distributed.tensor import distribute_tensor

                p.copy_(distribute_tensor(full, p.device_mesh, p.placements))
            else:
                p.copy_(full)
    full_lora = lora_state(t4)
    t4._set_phase()
    mb = t4._micro_batch(t4.plan.micro_batches(0, 0, rank)[0])
    cnt = torch.tensor([(mb["labels"] != -100).sum()], dtype=torch.float32)
    dist.all_reduce(cnt)
    # train_step's scale: world / all tokens, then FSDP2 averages over GPUs (NCCL AVG). gloo sums
    # instead and train_step divides by world: the same here, so this is the trainer's gradient
    t4.forward_loss(mb, world / float(cnt))
    mine = {n: (p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad).clone() / world
            for n, p in t4.lora_named}
    # reference: plain HF + the same LoRA, both GPUs' micro-batches in one process
    from micro_engram.train.lora import LoRALinear

    refm = copy.deepcopy(ref)  # bf16 like the trainer: Gemma 4's gradients are touchy, fp32 vs bf16 differs ~20%
    for n, _ in t4.lora_named:
        mod = n.rsplit(".", 1)[0]
        parent, child = ("model." + mod).rsplit(".", 1)
        par = refm.get_submodule(parent)
        if not isinstance(getattr(par, child), LoRALinear):
            setattr(par, child, LoRALinear(getattr(par, child), 4, 8, 0.0, True))
    for n, _ in t4.lora_named:
        getattr(refm.get_submodule("model." + n.rsplit(".", 1)[0]), n.rsplit(".", 1)[1]).data.copy_(full_lora[n])
    gathered = [None] * world
    dist.all_gather_object(gathered, {k: v.cpu() for k, v in mb.items()})
    tot = torch.zeros(())
    for b in gathered:
        lg = refm(input_ids=b["input_ids"].reshape(1, -1), position_ids=b["position_ids"].reshape(1, -1)).logits
        tot = tot + torch.nn.functional.cross_entropy(lg.float().reshape(-1, V), b["labels"].reshape(-1),
                                                      ignore_index=-100, reduction="sum")
    (tot / float(cnt)).backward()
    a_all, r_all = [], []
    for n, _ in t4.lora_named:
        rg = refm.get_submodule("model." + n.rsplit(".", 1)[0])
        rg = getattr(rg, n.rsplit(".", 1)[1]).grad.float()
        a_all.append(mine[n].reshape(-1))
        r_all.append(rg.reshape(-1))
    a_all, r_all = torch.cat(a_all), torch.cat(r_all)
    res["grad_cos"] = float(torch.nn.functional.cosine_similarity(a_all, r_all, dim=0))
    res["grad_norm_ratio"] = float(a_all.norm() / r_all.norm())
    del refm

    # 5. PEFT adapter == the trainer's forward
    from micro_engram.train.lora import save_adapter

    adir = os.path.join(root, "adapter_t4")
    save_adapter(t4.lora, adir, t4.text_prefix, t4.cfg, rank)
    dist.barrier()
    with torch.no_grad():
        t4.ctx["ids"], t4.ctx["pos"] = None, None
        ids = mb["input_ids"].reshape(1, -1)
        emb = t4.vocab.embed(ids)
        h = t4.text(inputs_embeds=emb, position_ids=mb["position_ids"].reshape(1, -1), attention_mask=None,
                    use_cache=False).last_hidden_state
        tl, tc = t4.vocab.loss_sum(h.reshape(-1, h.shape[-1]), mb["labels"].reshape(-1))
    res["trainer_loss5"] = float(tl / mb["labels"].ne(-100).sum())
    if rank == 0:
        from peft import PeftModel

        pm = PeftModel.from_pretrained(Gemma4ForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16,
                                                                         attn_implementation="sdpa"), adir)
        with torch.no_grad():
            lg = pm(input_ids=ids, position_ids=mb["position_ids"].reshape(1, -1)).logits.float()
            pl = torch.nn.functional.cross_entropy(lg.reshape(-1, V), mb["labels"].reshape(-1), ignore_index=-100)
        res["peft_loss5"] = float(pl)
        res["peft_rslora"] = json.load(open(os.path.join(adir, "adapter_config.json")))["use_rslora"]
    del t4

    # 6. save -> resume == uninterrupted (save after step 2: the next step is the engram-only phase,
    # and the one after combined)
    cfg6 = {**cfg, "output_dir": os.path.join(root, "lora_r")}
    t6 = _trainer(cfg6)
    for k in range(2):
        t6.train_step(t6.plan.micro_batches(0, k, rank))
        t6.global_step += 1
        t6.step_in_epoch += 1
    t6.save_checkpoint()
    for k in (2, 3):
        t6.train_step(t6.plan.micro_batches(0, k, rank))
        t6.global_step += 1
        t6.step_in_epoch += 1
    a_l, a_e = lora_state(t6), _engram_state(t6)
    del t6
    t7 = _trainer({**cfg6, "resume_from_checkpoint": os.path.join(root, "lora_r", "checkpoint-2")})
    t7._maybe_resume()
    res["resume_step"] = t7.global_step
    res["resume_parts"] = dict(t7.part_start)
    for k in (2, 3):
        t7.train_step(t7.plan.micro_batches(0, k, rank))
        t7.global_step += 1
        t7.step_in_epoch += 1
    b_l, b_e = lora_state(t7), _engram_state(t7)
    res["resume_lora_same"] = all(torch.allclose(a_l[k], b_l[k], atol=1e-6) for k in a_l)
    res["resume_engram_same"] = all(torch.allclose(a_e[k], b_e[k], atol=1e-6) for k in a_e)
    res["ckpt_files"] = sorted(os.listdir(os.path.join(root, "lora_r", "checkpoint-2")))
    del t7

    # 7. LR per part
    t8 = _trainer(lora_cfg(root, model_dir, data, os.path.join(root, "lora_lr"), num_epochs=3, warmup_steps=2,
                           lr_scheduler="constant_with_warmup", micro_engram_lr_epoch_decay=0.5,
                           train_phases=[{"until_epoch": 1.0, "train": ["lora"]},
                                         {"until_epoch": 3.0, "train": ["lora", "engram"]}]))
    n = t8.plan.steps_per_epoch(0)
    t8.part_start = {"lora": 0, "engram": n}
    res["lr_lora"] = [t8._part_factor("lora", s) for s in range(3 * n)]
    res["lr_engram"] = [t8._part_factor("engram", s) for s in range(n, 3 * n)]
    res["lr_n"] = n
    del t8

    # 10. Axolotl-style regex targets (full module names) and lr_groups
    tr = _trainer(lora_cfg(root, model_dir, data, os.path.join(root, "lora_grp"), lr_scheduler="constant",
                           lora_target_modules=r"model.layers.[\d]+.(_checkpoint_wrapped_module.)?(mlp|self_attn)."
                                               r"(up|down|gate|q|k|v|o)_proj",
                           lr_groups=[{"name": "global_attn", "modules": ["model.layers.2."], "lr": 1e-4}],
                           train_phases=[{"until_epoch": 1.0, "train": ["lora"]}]))
    res["regex_wrapped"] = len(tr.lora)
    grp = {g["name"]: g for g in tr.lora_opt.param_groups}
    names = {id(p): n for n, p in tr.lora_named}
    res["grp_members"] = sorted({names[id(p)].split(".")[1] for p in grp["global_attn"]["params"]})
    tr.train_step(tr.plan.micro_batches(0, 0, rank))
    res["grp_lrs"] = (grp["lora"]["lr"], grp["global_attn"]["lr"])
    del tr

    # 8. new-token rows
    tok_json = os.path.join(root, "tribe_tokens.json")
    new_ids = json.load(open(tok_json))["ids"]
    tcfg = lora_cfg(root, model_dir, data, os.path.join(root, "tok_a"), tokens_lr=5e-3, new_tokens=tok_json,
                    lr_scheduler="constant", train_phases=[{"until_epoch": 0.5, "train": ["tokens"]},
                                                           {"until_epoch": 1.0, "train": ["lora", "tokens", "engram"]}])
    t9 = _trainer(tcfg)
    t9._set_phase()
    t9._tokens_begin()
    mb = t9._micro_batch(t9.plan.micro_batches(0, 0, rank)[0])
    cnt = torch.tensor([float((mb["labels"] != -100).sum())])
    dist.all_reduce(cnt)
    t9.forward_loss(mb, world / float(cnt))
    gmine = t9._tokens_grad()
    t9.tok_rows.grad = None
    t9.vocab.dW = t9.vocab.dW_rows = None
    refE = copy.deepcopy(ref)
    for p_ in refE.parameters():
        p_.requires_grad_(False)
    emb_w = refE.get_input_embeddings().weight
    emb_w.requires_grad_(True)
    res["tied"] = refE.get_output_embeddings().weight is emb_w
    gathered = [None] * world
    dist.all_gather_object(gathered, {k: v.cpu() for k, v in mb.items()})
    tot = torch.zeros(())
    for b in gathered:
        lg = refE(input_ids=b["input_ids"].reshape(1, -1), position_ids=b["position_ids"].reshape(1, -1)).logits
        tot = tot + torch.nn.functional.cross_entropy(lg.float().reshape(-1, V), b["labels"].reshape(-1),
                                                      ignore_index=-100, reduction="sum")
    (tot / float(cnt)).backward()
    gref = emb_w.grad[torch.tensor(new_ids)].float()
    res["tok_cos"] = float(torch.nn.functional.cosine_similarity(gmine.reshape(-1).cpu(), gref.reshape(-1), dim=0))
    res["tok_norm_ratio"] = float(gmine.norm().cpu() / gref.norm())
    del refE

    # one tokens-only step: exactly the new rows this GPU owns change in its shard, = the fp32 rows in bf16
    w0, l0 = t9.vocab.weight.clone(), lora_state(t9)
    t9.train_step(t9.plan.micro_batches(0, 0, rank))
    t9.global_step += 1
    t9.step_in_epoch += 1
    ch = (t9.vocab.weight != w0).any(dim=1).nonzero().squeeze(1)
    res["tok_rows_changed_ok"] = sorted(ch.tolist()) == sorted(t9.tok_own_loc.tolist()) and torch.equal(
        t9.vocab.weight[t9.tok_own_loc], t9.tok_rows.detach()[t9.tok_own_pos].to(t9.vocab.weight.dtype))
    res["tok_lora_still"] = not changed(l0, lora_state(t9))
    del t9

    # resume across the phase change (tokens -> lora + tokens + engram)
    t10 = _trainer({**tcfg, "output_dir": os.path.join(root, "tok_r")})
    spe = t10.plan.steps_per_epoch(0)
    half = spe // 2
    for k in range(spe):
        if k == half - 1:
            t10.save_checkpoint()
        t10.train_step(t10.plan.micro_batches(0, k, rank))
        t10.global_step += 1
        t10.step_in_epoch += 1
    end_rows, end_lora = t10.tok_rows.detach().clone(), lora_state(t10)
    del t10
    t11 = _trainer({**tcfg, "output_dir": os.path.join(root, "tok_r"),
                    "resume_from_checkpoint": os.path.join(root, "tok_r", f"checkpoint-{half - 1}")})
    t11._maybe_resume()
    for k in range(t11.step_in_epoch, spe):
        t11.train_step(t11.plan.micro_batches(0, k, rank))
        t11.global_step += 1
        t11.step_in_epoch += 1
    res["tok_resume_same"] = torch.allclose(end_rows, t11.tok_rows.detach(), atol=1e-6) and all(
        torch.allclose(end_lora[k], v, atol=1e-6) for k, v in lora_state(t11).items())
    del t11

    # merge_lora.py: LoRA + new rows into the base == the trainer's model (engram never trains here)
    mcfg = {**tcfg, "output_dir": os.path.join(root, "tok_m"),
            "train_phases": [{"until_epoch": 1.0, "train": ["lora", "tokens"]}]}
    t12 = _trainer(mcfg)
    for k in range(3):
        t12.train_step(t12.plan.micro_batches(0, k, rank))
        t12.global_step += 1
        t12.step_in_epoch += 1
    t12.save_checkpoint()
    with torch.no_grad():
        t12.ctx["ids"], t12.ctx["pos"] = None, None
        ids = mb["input_ids"].reshape(1, -1)
        h = t12.text(inputs_embeds=t12.vocab.embed(ids), position_ids=mb["position_ids"].reshape(1, -1),
                     attention_mask=None, use_cache=False).last_hidden_state
        tl, _ = t12.vocab.loss_sum(h.reshape(-1, h.shape[-1]), mb["labels"].reshape(-1))
    res["merge_trainer_loss"] = float(tl / mb["labels"].ne(-100).sum())
    ck = os.path.join(root, "tok_m", "checkpoint-3")
    dist.barrier()
    if rank == 0:
        merged = os.path.join(root, "merged")
        r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "merge_lora.py"),
                            model_dir, ck, merged], capture_output=True, text=True)
        res["merge_rc"] = r.returncode
        res["merge_err"] = (r.stdout + r.stderr)[-800:]
        if r.returncode == 0:
            mm = Gemma4ForCausalLM.from_pretrained(merged, dtype=torch.bfloat16, attn_implementation="sdpa")
            from safetensors.torch import load_file

            nr = load_file(os.path.join(ck, "micro_engram_new_rows.safetensors"))
            res["merge_rows_ok"] = torch.equal(mm.get_input_embeddings().weight[nr["ids"]],
                                               nr["rows"].to(torch.bfloat16))
            with torch.no_grad():
                lg = mm(input_ids=ids, position_ids=mb["position_ids"].reshape(1, -1)).logits.float()
                res["merge_loss"] = float(torch.nn.functional.cross_entropy(lg.reshape(-1, V), mb["labels"].reshape(-1),
                                                                            ignore_index=-100))
    dist.barrier()
    del t12

    # 9. the whole table
    ecfg = base_cfg(root, model_dir, data, os.path.join(root, "emb_a"), embedding_lr=2e-3, lr_scheduler="constant",
                    train_phases=[{"until_epoch": 1.0, "train": ["embeddings"]}])
    t13 = _trainer(ecfg)
    t13._set_phase()
    t13._tokens_begin()
    t13.forward_loss(mb, world / float(cnt))
    G = t13._embeddings_grad().cpu()
    refE = copy.deepcopy(ref)
    for p_ in refE.parameters():
        p_.requires_grad_(False)
    emb_w = refE.get_input_embeddings().weight
    emb_w.requires_grad_(True)
    tot = torch.zeros(())
    for b in gathered:
        lg = refE(input_ids=b["input_ids"].reshape(1, -1), position_ids=b["position_ids"].reshape(1, -1)).logits
        tot = tot + torch.nn.functional.cross_entropy(lg.float().reshape(-1, V), b["labels"].reshape(-1),
                                                      ignore_index=-100, reduction="sum")
    (tot / float(cnt)).backward()
    gr = emb_w.grad[t13.vocab.start:t13.vocab.start + t13.vocab.rows].float()
    res["emb_cos"] = float(torch.nn.functional.cosine_similarity(G.reshape(-1), gr.reshape(-1), dim=0))
    res["emb_norm_ratio"] = float(G.norm() / gr.norm())
    del refE, t13

    # table + new rows together: the table moves, the new rows stay their own part's values
    bcfg = lora_cfg(root, model_dir, data, os.path.join(root, "emb_b"), embedding_lr=2e-3, tokens_lr=5e-3,
                    new_tokens=tok_json, lr_scheduler="constant",
                    train_phases=[{"until_epoch": 0.5, "train": ["embeddings", "tokens"]},
                                  {"until_epoch": 1.0, "train": ["lora", "embeddings", "tokens", "engram"]}])
    t14 = _trainer(bcfg)
    w0 = t14.vocab.weight.detach().clone()
    t14.train_step(t14.plan.micro_batches(0, 0, rank))
    t14.global_step += 1
    t14.step_in_epoch += 1
    moved = (t14.vocab.weight.detach() != w0).any(dim=1).float().mean()
    res["emb_moved_share"] = float(moved)
    res["emb_newrows_own"] = torch.equal(t14.vocab.weight[t14.tok_own_loc].detach(),
                                         t14.tok_rows.detach()[t14.tok_own_pos].to(t14.vocab.weight.dtype))
    del t14

    # resume across the phase change, everything training
    rcfg = {**bcfg, "output_dir": os.path.join(root, "emb_r")}
    t15 = _trainer(rcfg)
    spe = t15.plan.steps_per_epoch(0)
    half = spe // 2
    for k in range(spe):
        if k == half - 1:
            t15.save_checkpoint()
        t15.train_step(t15.plan.micro_batches(0, k, rank))
        t15.global_step += 1
        t15.step_in_epoch += 1
    end_w, end_t, end_l = t15.vocab.weight.detach().clone(), t15.tok_rows.detach().clone(), lora_state(t15)
    del t15
    t16 = _trainer({**rcfg, "resume_from_checkpoint": os.path.join(root, "emb_r", f"checkpoint-{half - 1}")})
    t16._maybe_resume()
    for k in range(t16.step_in_epoch, spe):
        t16.train_step(t16.plan.micro_batches(0, k, rank))
        t16.global_step += 1
        t16.step_in_epoch += 1
    res["emb_resume_same"] = torch.equal(end_w, t16.vocab.weight.detach()) and torch.allclose(
        end_t, t16.tok_rows.detach(), atol=1e-6) and all(torch.allclose(end_l[k], v, atol=1e-6)
                                                         for k, v in lora_state(t16).items())
    del t16

    # merge: LoRA + the trained table + the new rows
    mcfg2 = {**bcfg, "output_dir": os.path.join(root, "emb_m"),
             "train_phases": [{"until_epoch": 1.0, "train": ["lora", "embeddings", "tokens"]}]}
    t17 = _trainer(mcfg2)
    for k in range(3):
        t17.train_step(t17.plan.micro_batches(0, k, rank))
        t17.global_step += 1
        t17.step_in_epoch += 1
    t17.save_checkpoint()
    with torch.no_grad():
        t17.ctx["ids"], t17.ctx["pos"] = None, None
        h = t17.text(inputs_embeds=t17.vocab.embed(ids), position_ids=mb["position_ids"].reshape(1, -1),
                     attention_mask=None, use_cache=False).last_hidden_state
        tl, _ = t17.vocab.loss_sum(h.reshape(-1, h.shape[-1]), mb["labels"].reshape(-1))
    res["emerge_trainer_loss"] = float(tl / mb["labels"].ne(-100).sum())
    full = [None] * world
    dist.all_gather_object(full, t17.vocab.weight.detach().cpu())
    ck = os.path.join(root, "emb_m", "checkpoint-3")
    dist.barrier()
    if rank == 0:
        merged = os.path.join(root, "merged_emb")
        r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "merge_lora.py"),
                            model_dir, ck, merged], capture_output=True, text=True)
        res["emerge_rc"] = r.returncode
        res["emerge_err"] = (r.stdout + r.stderr)[-800:]
        if r.returncode == 0:
            mm = Gemma4ForCausalLM.from_pretrained(merged, dtype=torch.bfloat16, attn_implementation="sdpa")
            res["emerge_table_ok"] = torch.equal(mm.get_input_embeddings().weight.detach(), torch.cat(full))
            with torch.no_grad():
                lg = mm(input_ids=ids, position_ids=mb["position_ids"].reshape(1, -1)).logits.float()
                res["emerge_loss"] = float(torch.nn.functional.cross_entropy(lg.reshape(-1, V), mb["labels"].reshape(-1),
                                                                             ignore_index=-100))
    dist.barrier()
    del t17
    q.put((rank, res))
    dist.destroy_process_group()


def main():
    root = tempfile.mkdtemp(prefix="me_lora_")
    try:
        model_dir, data = make_assets(root)
        ids = list(range(20, 30))  # "new tokens": words that occur in the data
        with open(os.path.join(root, "tribe_tokens.json"), "w") as f:
            json.dump({"tokens": [{"id": i, "text": f"w{i - 8}"} for i in ids], "ids": ids}, f)
        from micro_engram.train.config import load_config

        ok = load_config(lora_cfg(root, model_dir, data, "o", lora_target_linear=True, lora_dropout=0.0))
        check("config: adapter: lora with lora_r / lora_alpha / lora_lr / rsLoRA is accepted",
              ok.adapter == "lora" and ok.lora_r == 4 and ok.peft_use_rslora)
        bad = [({"lora_r": 1}, "rank 1 (placeholder)"), ({"lora_lr": None}, "no lora_lr"),
               ({"adapter": None}, "LoRA keys without adapter"), ({"lr_scheduler": "cosine"}, "cosine with an adapter"),
               ({"train_phases": [{"until_epoch": 1.0, "train": ["lora"]}, {"until_epoch": 0.5, "train": ["engram"]}]},
                "phases not increasing"), ({"unfrozen_parameters": ["x"]}, "unfrozen_parameters")]
        for over, why in bad:
            try:
                load_config(lora_cfg(root, model_dir, data, "o", **over))
                check(f"config: {why} is an error", False)
            except Exception:  # noqa: BLE001
                check(f"config: {why} is an error", True)
        c5 = load_config(lora_cfg(root, model_dir, data, "o", lora_mlp_kernel=False, lora_qkv_kernel=False,
                                  qlora_port_vocab_parallel_head=True, qlora_port_average_tokens_across_devices=True,
                                  qlora_port_train_embeddings=True, embedding_lr=5e-6))
        check("config: Axolotl's lora_*_kernel and the qlora_port_* switches are accepted (built in here)",
              c5.embedding_lr == 5e-6)
        for over, why in (({"qlora_port_train_embeddings": True}, "qlora_port_train_embeddings without embedding_lr"),
                          ({"embedding_lr": 5e-6, "train_phases": [{"until_epoch": 1.0, "train": ["lora"]}]},
                           "embedding_lr set but no phase trains embeddings")):
            try:
                load_config(lora_cfg(root, model_dir, data, "o", **over))
                check(f"config: {why} is an error", False)
            except Exception:  # noqa: BLE001
                check(f"config: {why} is an error", True)
        try:
            load_config(base_cfg(root, model_dir, data, "o", train_phases=[{"until_epoch": 1.0, "train": ["lora"]}]))
            check("config: phases training lora without an adapter is an error", False)
        except Exception:  # noqa: BLE001
            check("config: phases training lora without an adapter is an error", True)

        world = 2
        q = mp.get_context("spawn").SimpleQueue()
        mp.spawn(worker, args=(world, 29660, root, model_dir, data, q), nprocs=world)
        res = dict(q.get() for _ in range(world))
        r0 = res[0]
        check("LoRA wraps the 7 projections of each of the 4 layers (the global layer has no v_proj? -> 27/28)",
              r0["n_wrapped"] in (27, 28), r0["n_wrapped"])
        check("step 1 (lora_B = 0, engram not trained yet) == plain HF loss",
              abs(r0["first_loss"] - r0["ref_loss"]) < 2e-2 * r0["ref_loss"], f"{r0['first_loss']} vs {r0['ref_loss']}")
        h = r0["hist"]
        phases = [x["phase"] for x in h]
        spe = r0["steps_per_epoch"]
        want = ["lora" if k / spe < 0.5 else "engram" if k / spe < 0.75 else "engram+lora" for k in range(spe)]
        check(f"phases follow train_phases ({spe} steps/epoch: {want})",
              phases == want and {"lora", "engram", "engram+lora"} <= set(want), phases)
        by = {p: [x for x in h if x["phase"] == p] for p in ("lora", "engram", "engram+lora")}
        check("LoRA-only steps: LoRA moves, the engram neither moves nor runs",
              all(x["lora_moved"] and not x["engram_moved"] and x["engram_calls"] == 0 for x in by["lora"]), by["lora"])
        check("engram-only steps: the engram moves and runs, LoRA stays (and still acts)",
              all(x["engram_moved"] and not x["lora_moved"] and x["engram_calls"] > 0 for x in by["engram"]), by["engram"])
        check("combined steps: both move", all(x["engram_moved"] and x["lora_moved"] for x in by["engram+lora"]),
              by["engram+lora"])
        check("LoRA gradients match a single-process bf16 reference (HF + the same adapter, both GPUs' batches): "
              "same direction (cosine) and size (no world-size scaling error)",
              r0["grad_cos"] > 0.97 and abs(r0["grad_norm_ratio"] - 1) < 0.05,
              f"cos {r0['grad_cos']:.4f}, norm ratio {r0['grad_norm_ratio']:.4f}")
        check("PEFT loads the adapter (rsLoRA) and gives the trainer's loss",
              r0.get("peft_rslora") is True and abs(r0["peft_loss5"] - r0["trainer_loss5"]) < 1e-2 * r0["peft_loss5"],
              f"peft {r0.get('peft_loss5')} vs trainer {r0['trainer_loss5']}")
        check("save -> resume across a phase boundary: LoRA, its optimizer, the engram, part starts identical",
              all(res[r]["resume_lora_same"] and res[r]["resume_engram_same"] for r in res)
              and r0["resume_step"] == 2 and r0["resume_parts"] == {"lora": 0},
              (r0["resume_step"], r0["resume_parts"], [(res[r]["resume_lora_same"], res[r]["resume_engram_same"]) for r in res]))
        check("checkpoint holds the PEFT adapter and the sharded LoRA state",
              {"adapter_config.json", "adapter_model.safetensors", "lora_dcp"} <= set(r0["ckpt_files"]), r0["ckpt_files"])
        n = r0["lr_n"]
        want_l = [min(1.0, s / 2) * 0.5 ** (s // n) for s in range(3 * n)]
        want_e = [min(1.0, k / 2) * 0.5 ** (k // n) for k in range(2 * n)]
        check("LR per part: LoRA warms up from step 0 and halves each epoch; the engram warms up from its own "
              "start (epoch 1) and halves from there",
              all(abs(a - b) < 1e-9 for a, b in zip(r0["lr_lora"], want_l))
              and all(abs(a - b) < 1e-9 for a, b in zip(r0["lr_engram"], want_e)),
              (r0["lr_lora"], r0["lr_engram"]))
        check("new-token rows: gradient (input + tied head side, 2 GPUs) matches HF with a trainable embedding",
              r0["tied"] and r0["tok_cos"] > 0.97 and abs(r0["tok_norm_ratio"] - 1) < 0.05,
              f"tied {r0['tied']}, cos {r0['tok_cos']:.4f}, norm ratio {r0['tok_norm_ratio']:.4f}")
        check("new-token rows: a step changes exactly those rows of each GPU's vocab shard (= the fp32 rows in bf16), "
              "LoRA untouched in a tokens-only phase",
              all(res[r]["tok_rows_changed_ok"] and res[r]["tok_lora_still"] for r in res))
        check("new-token rows: resume across a phase change is exact (rows, LoRA)",
              all(res[r]["tok_resume_same"] for r in res))
        check("merge_lora.py merges LoRA + patches the new rows: the merged model gives the trainer's loss",
              r0.get("merge_rc") == 0 and r0.get("merge_rows_ok")
              and abs(r0["merge_loss"] - r0["merge_trainer_loss"]) < 2e-2 * r0["merge_trainer_loss"],
              f"rc {r0.get('merge_rc')}, rows {r0.get('merge_rows_ok')}, merged {r0.get('merge_loss')} vs trainer "
              f"{r0['merge_trainer_loss']}; {r0.get('merge_err', '')[-300:] if r0.get('merge_rc') else ''}")
        check("lora_target_modules as an Axolotl regex (full module names) wraps the same projections",
              r0["regex_wrapped"] == r0["n_wrapped"], (r0["regex_wrapped"], r0["n_wrapped"]))
        check("lr_groups: layer 2's adapters (and only them) train at the group's LR",
              r0["grp_members"] == ["2"] and r0["grp_lrs"] == (2e-2, 1e-4), (r0["grp_members"], r0["grp_lrs"]))
        check("whole table: each GPU's rows' gradient (input + tied head side) matches HF",
              all(res[r]["emb_cos"] > 0.97 and abs(res[r]["emb_norm_ratio"] - 1) < 0.05 for r in res),
              [(round(res[r]["emb_cos"], 4), round(res[r]["emb_norm_ratio"], 4)) for r in res])
        check("whole table + new rows: the table moves, the new rows keep their own part's values",
              all(res[r]["emb_moved_share"] > 0.9 and res[r]["emb_newrows_own"] for r in res),
              [(res[r]["emb_moved_share"], res[r]["emb_newrows_own"]) for r in res])
        check("whole table: resume across a phase change is exact (table, its optimizer, new rows, LoRA)",
              all(res[r]["emb_resume_same"] for r in res))
        check("merge_lora.py writes the trained table (+ new rows, LoRA): merged model == the trainer's loss",
              r0.get("emerge_rc") == 0 and r0.get("emerge_table_ok")
              and abs(r0["emerge_loss"] - r0["emerge_trainer_loss"]) < 2e-2 * r0["emerge_trainer_loss"],
              f"rc {r0.get('emerge_rc')}, table {r0.get('emerge_table_ok')}, merged {r0.get('emerge_loss')} vs trainer "
              f"{r0['emerge_trainer_loss']}; {r0.get('emerge_err', '')[-300:] if r0.get('emerge_rc') else ''}")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"\n{'ALL PASSED' if not FAIL else f'{len(FAIL)} FAILED: {FAIL}'}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
