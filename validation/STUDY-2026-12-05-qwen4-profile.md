# Qwen4-35B-A3B decode / prefill profile (2026-12-05, build v31, a9ae49fa0)

Tools: `validation/v31-scripts/q4args.py` (arg files from the production rungs), `ab.sh` (32k prompt, greedy, 1,024 tokens,
2 requests per load), `q4-trace.sh` (rocprofv3 kernel trace, 512 tokens, k1 / k2 / k4 / k12 tables). Raw output on the rig:
`/mnt/cache/bench/v31val/q4-ab.log`, `q4-trace-k*.txt`, `prof-decode-v31-q4-*`.

## Timings (untraced)

| configuration | prefill t/s | no drafts | MTP drafts (n_max 4, p_min 0) |
|---|---:|---:|---:|
| single, Q6, all experts in VRAM, 65k | 3,265-3,583 | 14.4 ms/step (69.4 t/s) | - |
| dual (tensor split), same Q6 file, 65k | 4,336-4,949 | 14.1 ms/step (70.9 t/s) | - |
| dual, Q8_K_XL, 65k | 4,174-4,932 | 16.7 ms/step (60.0 t/s) | - |
| single :XL:SHQ (Q6, 14 expert blocks on CPU, 262k) | 2,177-2,280 | 20.1 ms/step (49.7 t/s) | 54.4 ms/step, 3.0 tok/step, 55.7 t/s |
| dual :HQ:XXL (Q8_K_XL, 458k) | 4,336-4,924 | 16.6 ms/step (60.2 t/s) | 29.4-30.6 ms/step, 2.3-2.7 tok/step, 78-88 t/s |
| Flash-Next :XL (2026-12-04, reference) | 2,142 | 22.1 ms/step (45.2 t/s) | 31.9 ms/step, ~3 tok/step, 94.7 t/s |

## Trace findings (first GPU, per decode step; tracing adds ~3.5 ms/step)

- One-token step, single card: 2,112 kernel launches, GPU busy 11.0 ms, 6.4 ms in the 3 us gaps between launches.
  Two cards: 2,208 launches on the first card, busy 10.5 ms. The split halves the width of each kernel, not their number.
- `mul_mat_vec_q<Q8_0, 1 col>`: 332 launches per step, 5.4 ms (single) / 4.0 ms (dual) = half of the GPU time. 8 per layer:
  the Q8_0 expert tensor of each MoE layer is computed one expert at a time. The Q6_K expert tensors use one launch
  per layer (`mul_mat_vec_k`, 40 + 24 per step), and batches of 2+ tokens use `mul_mat_vec_q_moe`.
  Q8_K_XL has more expert tensors in Q8_0: 16.6 against 14.1 ms/step (inferred from timing; the 1-token Q8 run was not traced).
- Tensor split adds `ncclDevKernel_Generic_4` (all-reduce): 80 per step, 1.7 ms.
- Drafts, dual: the 5-token verify pass costs 25.7 ms traced (1-token pass ~18); 4.5 MTP passes per step cost 7.6 ms
  (1.7 ms each), of which the output head (`mul_mat_vec_q<Q8_0,1>`, 434 us per call) is 1.7 ms; 3.4 ms host time between passes.
  Acceptance 291 / 916 drafted tokens (32%).
- Drafts, single :XL:SHQ: the 14 CPU expert blocks cost ~0.4 ms each for 1 token (20.1 vs 14.4 ms/step) and ~1.35 ms each
  for a 5-token verify batch: 16 ms per step in 1-5 ms gaps. The draft gain is eaten by CPU experts.
- Memory: the MTP draft context reserves a compute buffer as large as the main one (2-4 GiB per card).

## Plan (order = expected gain / effort)

1. Draft settings per rung (preset only): grid n_max 2/3/4 x p_min 0 / 0.5 / 0.75, 6 pooled prompts.
2. One-launch MoE mat-vec for Q8_0 (and BF16) experts at 1 token (engine): removes ~290 launches per step on Q6, more on Q8_K_XL.
3. MTP context compute buffer sized for the draft batch, not the prefill batch (engine): 2-4 GiB per card back
   -> 4-5 expert blocks back in VRAM on single rungs, context back on dual rungs.
4. Expert cache (tiered buffer + census hot set) for single rungs with CPU blocks.
5. MTP output head: top-k / argmax head as on the fork's shared-head path instead of the full vocabulary mat-vec.
6. Dual rungs: a Q6-file dual ladder as an option (14% faster decode than Q8_K_XL, 2x the context).
7. Launch count (2,100 per token): fusion candidates from the k1 table (scale, sigmoid, rms_norm, hc pre/post, quantize_q8_1).

## Wave 1 results (2026-12-05, dev tree; v31 = before, v31dev = after)

Correction: plan item 2 was a misreading. The 332 Q8_0 launches per step are the dense matrices of each layer, not one
launch per expert. Real finding: mat-vecs on 8,192 rows of K = 256 (hc_up) ran with 7 of 8 warps idle.

- Short-row mat-vec on RDNA4 (`GGML_CUDA_MMVQ_SMALL_K`, rows one warp covers in one iteration): hc_up 17 -> 5.5 us, same text.
- Fusions (`GGML_CUDA_HC_FUSE` bits): scale+view+silu (+q8_1 copy), sigmoid+scale into hc_post, sigmoid+mul+add
  (shared expert gate; changes rounding). 2,112 -> ~1,710 launches per token.
- Item 5 (MTP head): no change. The fork's fast top-k is already on this path; host sampling ~1 sample in 60.

| run (32k prompt, greedy) | before | after |
|---|---|---|
| Qwen4 single, all in VRAM, no drafts | 14.34 ms/step | 12.52 |
| Qwen4 single :XL:SHQ, no drafts | 20.02 | 18.26 |
| Qwen4 dual :HQ:XXL, no drafts | 16.72 | 14.97 |
| Flash-Next :XL, no drafts | 22.14 | 20.51 |
| Flash-Next :XL, drafts, pooled 6 runs | 95.96 t/s | 94.65 t/s (neutral) |

Tests: test-backend-ops 23,188 OK (known MUL_MAT f16 failure only); test-llama-archs: mistral4 on Meta 1.00e-04 once (known unstable case).

## Draft settings (m1 basket: 3 code + 3 general prompts, both passes, pooled)

| setting | single :XL:SHQ | dual :HQ:XXL |
|---|---:|---:|
| no drafts | 54.9 t/s | 68.5 |
| n_max 4, p_min 0 (first preset) | 54.6 | 77.3 |
| n_max 3, p_min 0 | 59.8 | 83.7 |
| n_max 2, p_min 0 (applied) | 66.3-67.1 | 89.3-90.6 |
| n_max 1, p_min 0 | 66.1 | 84.8 |
| n_max 2, p_min 0.5 / 0.75 | 61.4 / 58.0 | 52.2 / 48.8 |

Dual with p_min > 0 is slower than no drafts. The server logs "backend offload failed for seq_id=0; using CPU sampler"
under tensor split: the draft sampler runs on the CPU there (suspected cause, not verified).

## Draft ubatch (`spec-draft-n-ubatch`, preset only)

Same text md5 and tok/step at 512 / 256 / 128, prefill unchanged. MTP compute buffer: single :XL (ub 2048, 262k)
2,038 -> 1,057 / 803 / 675 MiB; dual :HQ:XXL (458k) per card 1,736 -> 482 (256) / 330 (128). Applied: 256 on the 17 rungs,
all load and answer on the release build. Rungs not resized yet (freed: ~1.2 GiB single :XL, ~1.3 GiB per card dual).

## Flash-Next after the same treatment (2026-12-05)

User decisions: IQ4_XS rungs and files dropped; Q4_K_XL (:HQ) is now the normal line, Q5_K_XL (:VHQ) is now :HQ; VISION
rungs added on the normal line.

- Draft grid on the normal :XL (m1 basket, pooled, 12 requests): n_max 3 p_min 0 = 88.7 t/s (kept), n2 86.3, n4 81.5;
  p_min 0.5 -> 63, 0.75 -> 50 (same CPU-sampler effect as Qwen4 dual). No change to the draft depth.
- spec-draft-n-ubatch 256: same text, MTP compute 822 -> 567 MiB per card (~330 MiB of VRAM per card).
- v31 uses ~1.2 GiB per card less than the build the rungs were sized on. Hot sets resized (one 32k request per rung,
  release build v31; decode before -> after, free MiB on the fuller card):

| rung | hot GiB | decode t/s | free |
|---|---|---|---:|
| :XL | 28 -> 31 | 91.8 -> 94.9 | 1,151 |
| :M | 28 -> 31 | 91.9 -> 94.6 | 1,630 |
| :S | 28 -> 32 | 92.1 -> 96.5 | 1,496 |
| :HQ:XL | 28 -> 29 | 72.5 -> 74.4 | 1,175 |
| :HQ:M | 28 -> 30 | 73.5 -> 75.9 | 1,188 |
| :HQ:S | 28 -> 30 | 73.3 -> 76.2 | 1,566 |
| :XL:VISION (new) | 28 | 91.6 | 1,605 (1,468 during an image request) |
| :M:VISION (new) | 29 | 94.0 | 1,536 (1,399) |
| :S:VISION (new) | 30 | not re-measured at 30 | 1,266 during an image request |

Vision checked on :XL:VISION: the mtmd test image (a New York Times clipping) is described correctly, second request
reuses the prompt cache (cache_n 340 of 344). Multi-slot rungs were probed with one request, not all slots at once.

## 2026-12-08: upstream fixes of 2026-12-05..08 (release v33)

Cherry-picked (clean): d9fdc03b8 qwen3-coder parser empty string parameter (upstream issue #33752: a single-newline
empty value swallowed the next parameter), 66f43d51f named tool_choice, 0a069810e MTP hidden norm over the full width,
a105b1924 MTP eh_proj one matmul, b40e0def7 aborted slot prompt, 4f4b5b261 in-place op backend, c59af87cb concat in one
launch, 8e821c729 HIP prefix sum, d293b7dad oversized batch error, 6606b17dd oneOf / anyOf, ad10e73c0 + b3dceabe7 jinja,
8b8de44c2 + 56354d960 media marker. Not taken: d27064223 (conflict in mmid.cu), a8fd0643e (ours does it), 866dc60a3.

Fork change: the full-width MTP norm lowers Flash-Next's acceptance (same text, 3.24 -> 3.08 tok/step, 97.7 -> 93.5 t/s),
so it applies only when the MTP block is in the model file (Qwen4); a separate MTP file (Flash-Next) keeps the
per-stream norm. `LLAMA_QWEN4EXP_MTP_HNORM=full|stream` forces one.

Tests: test-chat, test-jinja, test-json-schema, test-chat-peg-parser, test-backend-sched pass; test-backend-ops 23,189 OK
(known MUL_MAT f16 failure); test-llama-archs 602 / 602.

Qwen4 draft depth after the fix (m1 basket, both passes, p_min 0): depth 2 still wins, presets unchanged.

| depth | single :XL:SHQ | dual :HQ:XXL |
|---|---|---|
| 2 | 73.5 t/s, 2.20 tok/step | 90.2 t/s, 2.01 |
| 3 | 68.7, 2.36 | 85.3, 2.11 |
| 4 | 60.8, 2.35 | 78.5, 2.12 |
| 6 | 48.3, 2.40 | 62.6, 2.11 |

## 2026-12-12: Qwen4 MTP weights of 2026-12-07 and release v34

Qwen published new MTP weights (unsloth discussion #66). Both shard-1 files patched in place with unsloth's graft_mtp.py
(validation/v31-scripts/graft_mtp.py, run from /mnt/cache/bench/hfvenv); sha256 after = the current release:
Q6_K 7a514ffe...4d550a, Q8_K_XL 30782cc4...011ee8.

Draft depth on the new weights (m1 basket, both passes, p_min 0, release v33): depth 2 kept.

| depth | single :XL:SHQ | dual :HQ:XXL |
|---|---|---|
| 2 | 76.8 t/s, 2.26 tok/step (old weights 73.5) | 93.7, 2.07 (90.2) |
| 3 | 75.7, 2.55 | 93.8, 2.32 |
| 4 | 75.4, 2.86 (code 90.3 vs 83.5 at depth 2, general 64.7 vs 71.1) | 88.6, 2.40 |
| 5 | 67.7, 3.02 | 81.1, 2.58 |
| 6 | 65.7, 3.17 | 73.8, 2.51 |

v34 = v33 + 8 upstream commits (clean): 666841044 argmax all-neg-inf, 882eca0e0 checkpoint thinning, 218c576c8 fused
QKV in qwen4exp, 5feeada59 rms_norm_mul_rope reuse, 648018d44 int warp_reduce_sum, 6a7b0a01d + 3797e3cf1 jinja,
0a78c1a33 /models/unload?wait=1. Tests: unit tests pass, test-backend-ops 23,192 OK (known failure), archs 602 / 602
on the rerun (mistral4 on Meta 1.05e-04 once).

Checkpoint thinning (c1-ckpt.py, Qwen4 single :XL:SHQ, 14 turns, ~10.4k tokens): forward turns identical (only the new
tokens processed); checkpoints held 11 -> 5 of 24; going back to turn 3 reprocesses 2,565 tokens instead of 80 (1.4 s
instead of 0.4 s), back to turn 7 / 13 unchanged (3,198 / 4,749 on both builds).

Upstream at e3473aa5c also has the row-list QSA attention (d521ac526), the GDN conv-state / prologue fusions (4f9c6e7bf,
98c7da373), hc weight fusion (e4a2ac751), BF16 hc ops (279ba5e94): all conflict with our versions -> second upstream hop.
