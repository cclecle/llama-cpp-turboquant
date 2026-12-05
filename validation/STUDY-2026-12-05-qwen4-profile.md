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
