# Next task: QLoRA trainer for Mistral 5 NemoChonk (preview) on 6x RTX 3090

Written 2026-12-18, updated after phase 1 the same day.

References:
- vLLM fork github.com/mistral/Mistral5-NemoChonk-Preview (commit 16916ca, 2026-12-17). This checkpoint is
  served by **`vllm/models/mistral/mistral_large5/nvidia/`** (`MistralLarge5ForCausalLM`; the config remap in
  `vllm/transformers_utils/configs/mistral.py` picks it when params.json has `hybrid_layer_pattern` + `gdp`),
  NOT by `vllm/models/nemotron_shortcut/` (a sibling model whose tests still hold useful references). It needs
  SM90 or SM100 (Hopper/Blackwell): no use on 3090s.
- **Upstream llama.cpp** (arch `nemochonk`, src/models/nemochonk.cpp + conversion/nemochonk.py; checked at
  87a9305, 2026-12-18). Runs on CPU and 3090s, converter reads the Mistral folder directly. This is the
  reference the PyTorch model is tested against.

**Correction 2026-12-20:** the owner asked for **all linear, routed experts included** ("experts are basically
the MLP"). The scope below excluded the routed experts by my misreading; the first full run trained without
them. Expert LoRA is the next task.

Recorded 2026-12-18 (misread, see above): base frozen; plain LoRA on **attention, GDP mixers (incl. the `w_beta` /
`w_decay` gate projections), shared experts, the dense MLPs and the latent MoE projections
(`routed_expert_down_proj` / `routed_expert_up_proj`)**; no LoRA on routed experts, router, indexer, embedding
or output head. Start with every target on; if it does not fit, drop targets one at a time during fitting
(each target group is a config switch). Serving: llama.cpp.

## The model (from params.json + the fork)

72 sublayers, pattern `M-M-M*EMEMEM*EMEMEMEM*...EMEM-M-` (32 `M`, 8 `*`, 28 `E`, 4 `-`), hidden 3072,
vocab 262144 (tekken v15, untied head). A mixer owns the FFN after it: **40 blocks** (8 `M`, 4 `M-`,
20 `ME`, 8 `*E`).

Parameter count (text, from the meta-device model): **routed experts 90.2B, trunk 2.68B, embedding + head
1.61B**. Active per token ≈ 2.7B trunk + 10/512 of the experts (1.8B) ≈ **4.5B** (+ head). (The first
estimate here, ~105B / 10-11B active, was wrong.)

| char | block | trainable (LoRA) | frozen |
|---|---|---|---|
| `M` | Gated DeltaProduct mixer: 24 heads, qk 128 / v 64, 3 Householder steps, conv1d k=4 + SiLU, decay `exp(-exp(A_log) * softplus(a + dt_bias))`, beta = sigmoid(b), l2-normed q/k, `o_norm` = RMSNormGated (norm(o * silu(gate)) per head, weight [24*64]) | wq wk wv w_beta w_decay wo_gate wo | A_log dt_bias conv o_norm |
| `*` | sparse MQA: 16 q heads, 1 kv head, head_dim 256, **no RoPE**; DSA indexer (4 heads x 128, top-2048, own index per layer); score = sum_h w_h relu(q_h . k), w = weights_proj(x)/sqrt(128*4), q = wq_b(LayerNorm(x)), k = LayerNorm(wk(x)) | wq wk wv wo | whole indexer |
| `E` | latent "shortcut" MoE: the routed branch reads the streams **before** the mixer writes (own read + `shortcut_moe_pre_norm`), the shared expert reads after (`ffn_norm`) | shared_experts w1 w2, routed_expert_down_proj / up_proj | gate (fp32), router_biases, routed_expert_norm, 512 routed experts (MXFP4) |
| `-` | dense squared-ReLU MLP (tanh clamp 16) | ffn w1 w2 | |

Wide residual: 3 streams; each branch reads `norm(sum sigmoid(read_logit_k) X_k)` and writes
`X_k * (1 - 0.1*sigmoid(-retention_logit_k)) + 2*sigmoid(write_logit_k) * update`. Final read
`wide_residual_readout`, then `norm`, then `output` (fp32 logits).

MoE routing: selection by sigmoid(logits) + router_biases (bias space "score"), weights = selected sigmoid
scores normalized x3.16, top-10 of 512; experts 768 -> 4096 -> 768 clamped ReLU^2 in the latent
(`routed_expert_down_proj` 3072->768, after the experts `routed_expert_norm` then `routed_expert_up_proj`).

Drop for text training: vision encoder, patch merger, MTP layers.

## Weights

- Only part of the trunk is fp8 (E4M3, block 1x32, E8M0 `qscale_weight` = MXFP8): sparse-attention wq/wk/wv/wo,
  indexer wq_b, shared experts, dense MLPs. The GDP projections, latent projections, router and norms are
  stored bf16/fp32. **fp8 -> bf16 is exact** (tested).
- Routed experts: packed MXFP4 (`PackMxfp4RoutedExperts`), the model was trained with MXFP4 fake quant
  (`experts_fake_quant: mxfp4`), so these ARE the weights. **Kept packed, never requantized.**
- No converter step: the loader reads the release folder directly (fp8 -> bf16 on load, experts copied as
  bytes). The saver writes the same Mistral format (bf16 trunk, no qscale, original expert bytes); llama.cpp's
  converter takes that output (tested on the tiny model).

Memory per GPU (6 ranks, sharded): experts 90.2B x 0.53 B = 47.9 GB, trunk bf16 5.4 GB, embedding + head
3.2 GB -> 56.5 GB / 6 ≈ **9.4 GB**, plus LoRA (r=16 on every group: 376 linears, 35.8M params, ~0.6 GB with
fp32 Adam, replicated or sharded), the gathered block being computed (an `E` block ~1.6 GB of MXFP4) and
activations. **Activation checkpoints are big**: one per block of [T, 3 x 3072] bf16 = 18 KB/token,
x40 blocks = 0.74 MB/token: 6 GB at 8192 tokens. Phase 3 must offload them to CPU (as the Gemma runs did) or
cap the row length.

## Phase 1 (done 2026-12-18): `micro_engram/nemochonk/`

| file | what |
|---|---|
| config.py | params.json -> config, pattern -> 40 blocks, rejects unsupported variants |
| quant.py | fp8 block dequant, MXFP4 unpack, `FrozenMXFP4Linear` (unpacks in forward and again in backward, input grad only) |
| gdp.py | Gated DeltaProduct: token-by-token reference (CPU/tests) and fla `chunk_gated_delta_rule` path (GPU, the R-step expansion vLLM uses); doc-restarting causal conv |
| model.py | the model; one row = packed documents (`tokens`, `pos`), nothing crosses a document; LoRA-capable frozen `Linear`; gradient checkpointing per block |
| lora.py | target groups `attn`, `gdp`, `gdp_gates`, `shared_experts`, `dense_mlp`, `latent` |
| checkpoint.py | Mistral folder <-> module (names, fp8, experts), sharded save with index |
| testing.py | tiny params.json with every block type, random init |

Tests:
- `python test_nemochonk.py [checkpoint dir]`: ports of the fork's references (GDP `_step`,
  `sigmoid_bias_routing`, clamped ReLU^2, wide-residual write, fp8 dequant), MXFP4 layout, GDP expansion ==
  product form, packed row == documents alone, indexer top-k, LoRA (zero init, only adapters train, grads),
  gradient checkpointing, save -> load round trip; and with the release's params.json + index: every text
  tensor maps to a parameter and back (all pass).
- `python llama_cpp/test/compare_nemochonk.py --llama-cpp ... --driver ... --tekken ...`: tiny model ->
  Mistral folder -> llama.cpp converter -> logits on CPU vs ours. Every block type but MoE: ≤2e-4 on every
  token, including rows longer than index_topk (the test fails from the first token past top_k when the
  indexer is switched off). MoE: ≤3e-4 when its inputs agree. llama.cpp's CPU MXFP4 matmul quantizes
  activations to q8_0 (emulated on our side); through several MoE blocks its rounding amplifies tiny
  differences (our own model moves by up to ~5e-3 for a 1e-5 input nudge), so the full model gets a looser
  check (median token ≤5e-3, argmax ≥90%; measured median ~1.5e-3, argmax 100%).

Found on the way: the indexer's scores tie exactly at 0 when every head's ReLU is 0. Selection uses a stable
sort (earlier key wins), so a document selects the same keys alone or packed. Other engines may break ties
differently: rare, small differences.

## Phase 2 (done 2026-12-18): real weights, one GPU

`eval_nemochonk.py` on the server's 3060 (weights in CPU RAM, one block on the GPU at a time):
*Pride and Prejudice* opening, 193 tokens, **loss 0.176 nats/token** (ppl 1.19); greedy continuation
coherent. Go.

## Phase 3 (written 2026-12-18, CPU-tested; first GPU run pending)

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    torchrun --nproc-per-node 6 -m micro_engram.nemochonk.train configs/nemochonk_lora.yaml

| file | what |
|---|---|
| nemochonk/shard.py | frozen base **byte-sharded** (not FSDP2: nothing to reduce-scatter, and blocks mix bf16/fp32/uint8): each block's frozen tensors are one flat 64-byte-aligned buffer, 1/world per rank; all_gather per block with the next block prefetched (forward and backward); `functional_call` with the gathered views. Per-block reentrant recompute (`_Block`): forward without autograd keeps only the block input (pinned CPU with `activation_offloading`, off by default like Axolotl since 2026-12-19), backward re-gathers, recomputes and back-props (LoRA dropout RNG replayed). Embedding / head row-sharded (`VocabShard.from_local`), **head in fp32** (bf16 logits would round a logit of 20 by 0.08). Loading reads only the tensors this rank holds bytes of. |
| nemochonk/data.py | tekken via mistral-common (finetuning mode): each message encoded by the calls `encode_instruct` makes (checked equal to it), assistant turns + `</s>` trained; CoT (`reasoning_content` / `reasoning` / leading `<think>`) becomes mistral's thinking chunk `[THINK]...[/THINK]` (kept in every turn, trained); or `axolotl_prepared_dataset` (an `axolotl preprocess` output, used as is); trailing untrained turns dropped; refused conversations counted and skipped. Packing / collation from micro_engram.train. |
| nemochonk/train.py | config (pydantic, unknown keys are errors), data-parallel loop: loss sum / global trained tokens, LoRA grads all-reduced, AdamW (fused), cosine/linear/constant schedules, checkpoints (adapter + optimizer + scheduler, `trainer_state.json` last), auto-resume, `profile_step`, wandb. |
| nemochonk/zero.py | AdamW with its state sharded over the GPUs (ZeRO-1): LoRA in one flat fp32 buffer, grads accumulate in place into a flat buffer, reduce-scatter -> global-norm clip -> AdamW on this rank's slice -> all-gather. == torch AdamW on the summed gradient; checkpoints hold the full state (resume on any GPU count). At r=128: 4.3 -> 1.4 + 2.9/world GiB per GPU. |
| inspect_nemochonk_data.py | the exact samples a config trains on (same code, same cache), special tokens visible, trained tokens green (terminal) or highlighted (`--html`), plus a summary (trained %, lengths, samples with [THINK]). |
| merge_lora.py (owner's usual command) | detects a NemoChonk adapter (`"format": "micro_engram.nemochonk.lora"` in adapter_config.json) and merges it itself, self-contained (the owner copies this one script around): streams the shards, LoRA targets -> bf16(W + s B A) (fp8 dequantized first), other fp8 -> bf16, experts byte for byte; a few GB of RAM; `--scale` honored; PEFT adapters unchanged. merge_nemochonk_lora.py stays as the test reference. |
| merge_nemochonk_lora.py | base + adapter -> Mistral folder (bf16 trunk, original MXFP4 bytes) for llama.cpp's converter; ~57 GB CPU RAM. |
| configs/nemochonk_lora.yaml | example run. |

Tests (`python test_nemochonk_train.py`, CPU, gloo): sharded == plain model on 3 ranks (loss rel 7e-8;
LoRA grads bit-exact with 1 rank, within the plain model's own bf16 noise with 3: the plain model moves
by 3e-2 just from scaling the loss before vs after the backward), with/without prefetch, with dropout;
checkpoint -> shards byte-exact, each rank reads only its experts; tekken chat masks; 2-rank training
(loss 13.2 -> 9.3 in 8 steps, ranks identical, stop + resume bit-exact); merge = bf16(W + s B A).
`python test_nemochonk_train.py gpu` (one GPU): fla, NCCL, pinned offload, fused AdamW, short run.

Memory per GPU (6 ranks, from the real params.json): blocks 8.5 GiB + vocab 0.75 GiB + LoRA/Adam 0.53
GiB + up to two gathered blocks (largest 1.77 GiB) + one block's recompute graph. Pinned host memory for
the block inputs: 2.8 GiB per GPU at 4096 tokens, 5.6 GiB at 8192 (x6 GPUs).

Found on the way: a cache race in `prepare` (micro_engram.train too): a rank that found the cache file
rank 0 had just written skipped the barrier rank 0 was waiting in. Only rank 0 checks now.

## Phase 4 (2026-12-19, CPU-tested): expert parallelism + grouped experts

First 6x3090 run (owner config: r=128 rsLoRA, 8192 tokens, 18 rows/step): works, loss ~1.56, peak 20.9
GiB/GPU, ~150 s/step (~550 trained tok/s, ~65 h/epoch). Profile of one step (3 micro-batches): all-gathers
59 s (28%, the MXFP4 experts are 48 of the 57 GB, gathered 6x per step), the per-expert loop ~70 s (~35%,
~130k FrozenMXFP4Linear calls, >1M kernels; CPU busy the whole step), block-input offload DtoH 36 s (17%,
~4 GB/s per card: 6 cards share the host PCIe), attention + big matmuls ~20 s.

`nemochonk/experts.py` (switches `expert_parallel`, default on, and `expert_chunk`, default 8):
- every rank keeps experts [r*86, (r+1)*86) of every MoE layer (7.4 GiB) for good; they leave the gathered
  bytes (gathered per pass: ~50 -> 6.4 GiB; largest block 1.77 -> 0.26 GiB). `_ExpertParallel`: the
  (token, expert) rows go to the owner by all_to_all, come back by all_to_all; backward the same with the
  gradients. Routing weights and the combine stay plain autograd (router-weight gradient unchanged).
- the owner sorts its rows by expert, runs `expert_chunk` experts per padded bmm pair (dequant through a
  256-entry byte table, bit-identical to dequant_mxfp4); the backward recomputes per chunk.
Tests: fast dequant bit-exact; grouped forward/backward == per-row reference (exact on CPU); 3-rank sharded
model with EP == plain model (loss identical to the non-EP path, grads within bf16 noise); each rank reads
and keeps only its experts. Next: re-profile on the 3090s; then decide offloading and a fused MXFP4 kernel.

### Phase 4b (2026-12-19): second profile -> deduplicated exchange, partial offload, imbalance stat

EP run: peak 16.9 GiB (was 20.9), 142 s/step (was 150). Profile: all_to_all 69 s (38%, 840 calls), gathers
23.5 s (was 59), offload DtoH 20 s, compute ~50 s; the per-expert kernels are gone, the time moved to the
exchange (rows were one per (token, expert) = 10 per token; NCCL time includes waiting for the busiest rank).
- one row per (token, owner rank) (~5 per token): the owner applies the routing weights and sums its experts
  in fp32, and in the backward returns the input-row and routing-weight gradients (<g, y_e>). Results go back
  in fp32 by default (`expert_combine: fp32`: exact vs the plain model, exchange 75% of before);
  `expert_combine: bf16` halves it (50%) at one extra bf16 rounding per rank's share (tiny model: loss rel 6e-4).
- `activation_offload_keep: N`: the last N block inputs stay on the GPU (~150 MB each at 8192).
- log: `ep_rows_max_over_mean` (expert rows per GPU, max / mean: 1.0 = balanced).

### Phase 4c (2026-12-19): the exchange itself

Run 3 (no offload, fp32 combine): 113 s/step, 727 tok/s, peak 21.6 GiB, expert load max/mean 1.07. Profile:
all_to_all 51 s = 48%. bench_nccl.py on the server: NCCL all_to_all 0.4 GB/s per GPU vs ring all_gather
10 GB/s (P2P/CUMEM, 3090s). `expert_exchange`: 64 MB of rows there and back = nccl 116 ms, allgather 57 ms,
**pairwise 10.7 ms** (world-1 rounds of shifted send/recv) -> pairwise is the default.

### Phase 4d (2026-12-19): low-hanging compute

Run 4 (pairwise exchange): **62-66 s/step, up to 1,428 trained tok/s** (first run: 150 s, 545 tok/s), peak
22.0 GiB, expert load 1.07. Profile (64 s GPU): exchange 8.2 s, gathers 5 s, dense mm 10.2 s, casts 8.7 s,
small elementwise ~12 s (mostly clamped ReLU^2 over the expert rows, 3x per micro-batch), expert bmm 5 s,
fp32 head ~5.4 s, attention 5.4 s. Done:
- output head matmuls in TF32 (`VocabShard.tf32`, NemoChonk only): forward exact (bf16-valued fp32
  operands), backward's softmax gradient rounded to 10 bits (below dH's bf16 rounding).
- `nemochonk/kernels.py`: fused clamped ReLU^2 (Triton, bf16 CUDA), one kernel each way, the eager rounding
  points; saves only the input. CPU: the formula == autograd of eager (<= 1 bf16 ulp where tanh saturates);
  compiled for sm_86 here; `test_nemochonk_train.py gpu` checks it against eager on the GPU.
Not done: keeping expert pre-activations for the backward (+0.7 GB; only ~1.5 GB free at 22.0 GiB).

## Phase 5a (2026-12-20): LoRA on the routed experts (owner: all linear, experts included)

- `experts` LoRA group: one LoRA per routed expert on w1 and w2 (lora_A1 [E, r, L], lora_B1 [E, H, r], lora_A2
  [E, r, H], lora_B2 [E, L, r]), own rank / alpha (`expert_lora_r`, `expert_lora_alpha`). Under expert
  parallelism each GPU holds and trains only its own experts' adapters (gradients complete on the owner: no
  exchange), own AdamW, the clipping norm global over both kinds; init per (seed, block, expert) so it does
  not depend on the GPU count. The adapter file holds every expert's LoRA (gathered); each GPU saves its
  experts' Adam state (`optimizer_experts.rank<r>.pt`: resume on the same GPU count).
- Grouped compute: LoRA terms inside the tile bmm's, gradients index_added per expert.
- Merge (`merge_lora.py --expert-rounding nearest|stochastic --seed N`): each expert's W + scale B A goes
  back to MXFP4 on its ORIGINAL block scales. Measured on random weights: an update of 1% of the weights'
  size changes 0% of the values with nearest (erased); stochastic keeps it on average, but even the mean of
  400 draws is 27% off -> compare by eval loss (unmerged vs nearest vs stochastic) before shipping;
  training through the MXFP4 rounding is the fallback.
- Owner's sizing: trunk r=64, experts r=16: expert LoRA ~375M params per GPU (~6 GB with grads + Adam) ->
  activation offloading back on.
Tests: sharded EP with expert LoRA == plain model (loss 1e-7, trunk grads exact, expert grads 2.6e-3); merged
experts == reference requant; stop + resume bit-exact incl. expert adapters and their Adam state.

### Serving the expert LoRA: Q8_0 experts (2026-12-21)

First real expert-LoRA checkpoint (560 steps) merged with --expert-rounding nearest: **0.235% of expert values
changed** -- MXFP4's grid erased nearly all of the expert training. llama.cpp's converter passes MXFP4 experts
through as raw MXFP4 (conversion/nemochonk.py), so --outtype q8_0 alone never touches them. Path that keeps it:
1. `merge_lora.py ... --expert-rounding none`: experts written bf16 = dequant(W) + scale B A (~180 GB on disk);
2. llama.cpp with `llama_cpp/nemochonk_bf16_experts.patch` (conversion/nemochonk.py: experts without
   weight_scale are stacked and written as Q8_0 whatever --outtype says, instead of passed through as MXFP4);
3. `convert_hf_to_gguf.py <merged> --mistral-format --outtype bf16` -> Q8_0 experts (~96 GB) + bf16 rest: the
   owner's base for release (2026-12-23); smaller quants from it need `llama-quantize --allow-requantize`.
Tested on the tiny model end to end: Q8_0 experts carry W + scale B A within 4% of the update (Q8_0's own
rounding); the MXFP4 nearest path lost 61% there. (Owner prefers vLLM W8A16 INT8 Marlin long-term: same idea.)

### Merge-aware experts: `expert_merge_aware: true` (2026-12-23)

The idea of Axolotl's `nvfp4_merge_aware` (docs.axolotl.ai/docs/nvfp4_lora.html; theirs is NVFP4 + SonicMoE only):
the forward runs on MXFP4(W + scale B A), W's block scales, nearest; the gradient passes straight through the
rounding, so updates under half a grid step add up in A/B until values flip. The merge is then exactly the trained
model: a stock MXFP4 GGUF, half the size of Q8_0 experts, no converter patch.
- The weights only change once per optimizer step, so `requant_experts()` rewrites each GPU's packed experts in place
  from W's codes in CPU RAM (~45 GB over the ranks). Same GPU memory and forward as before; estimated 6-7 s per step
  on the 3090s (scaled from a P620, not measured there): logged as `expert_requant_s`.
- `expert_changed_pct` (log / wandb) = share of expert values that differ from the release: the number to watch.
- Merge with merge_lora.py's defaults. It refuses --expert-rounding none/stochastic and --scale for these adapters,
  and nemochonk_lora_to_gguf.py refuses them (unrounded experts were never trained).
- Can be switched on when resuming an ordinary run, but its expert LoRA mostly rounds away at that moment.
- Tested on the tiny model on CPU only (`test_nemochonk_train.py merge_aware merge_aware_train`): brute-force
  comparison of loss and gradients, resume, merged file == trainer memory. Open question: whether r=16 at the
  owner's LR moves enough values on the real model.

### Serving option without forking llama.cpp: runtime LoRA (2026-12-21, owner's choice to test)

Stock llama.cpp applies LoRA to MoE experts at runtime (nemochonk -> build_moe_ffn -> build_lora_mm_id; per-expert
3-D lora_a/lora_b validated in src/llama-adapter.cpp). `nemochonk_lora_to_gguf.py` (ours, no llama.cpp change)
writes our adapter as a llama.cpp LoRA GGUF, reusing llama.cpp's NemoChonk converter class for tensor names and
the GDP row reordering (wk / wv / w_beta) and llama.cpp's LoraTorchTensor; trunk / expert scales folded into B,
adapter alpha 0. Serve the ORIGINAL release GGUF + `--lora`: expert LoRA exact, base unchanged (48 GB of MXFP4
experts), adapter ~4.7 GB f16. Test `llama_cpp/test/compare_nemochonk_lora.py` (CPU llama.cpp, tiny model): the
adapter's effect in llama.cpp == ours within the two-run noise floor (cosine 0.9988), every group checked alone.
The Q8_0 converter patch above stays unused unless chosen.

## Phases still to do

2. Real weights on the 6x3090: load (per-rank, sharded), eval loss on held-out text + greedy generation,
   compare logprobs against llama.cpp CUDA on the same text. Needs `flash-linear-attention` on the server.
   Go/no-go.
3. Training: FSDP2 per block (uint8 expert params sharded like the rest), LoRA, gradient checkpointing with
   CPU offload, the `micro_engram.train` loop / data / vocab-parallel head + chunked loss, mistral-common
   tokenization. Profile one step.
4. Faster kernels where the profile points: grouped MXFP4 experts (the v1 loops over active experts),
   sparse attention by gathered keys instead of a dense [T, T] mask (8 layers), fused GDP projections.
5. Export: `save_checkpoint` (LoRA merged) -> llama.cpp converter -> GGUF.

## Open questions for the owner

- ~~`reasoning_effort`~~ decided 2026-12-19: **low** (the replies carry short CoT). Serve with the same.

- Chat format: use mistral-common's tekken template (the `chat_template.jinja` next to the files is a
  Llama 3 template, probably unrelated).
