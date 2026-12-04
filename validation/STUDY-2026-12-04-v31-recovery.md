# v31 (upstream 1579b0254 port): Flash-Next :XL step-cost recovery (2026-12-04)

Goal: Flash-Next :XL with MTP on v31dev back to v30's step cost (pooled <= ~36.3 ms/step, no-spec decode >= ~42 t/s, prefill not worse), Qwen3.5-122B unchanged, VRAM peak <= 31,444 MiB per card.

Start (given): pooled client-like v30 82.6 t/s / 35.6 ms/step / 2.94 tok/step / prefill 1,746; v31dev 71.3 / 41.5 / 2.96 / 1,665. Greedy no-spec v30 1,922 pp / 42.9 tg (23.3 ms/step), v31dev 1,898 / 39.2 (25.5).

## 1. Tools (validation/v31-scripts, copied to /mnt/gguf/r9v/bench)

- `k1-builds.sh <args> <tag> <build>...` : rocprofv3 kernel trace of each build on one args file (32k prompt, 512 tokens, greedy), kernel table side by side (`k1_kernels.py`, fixed for no-spec runs).
- `k2_passes.py <label>=<prof dir>...` : per step, wall / busy / idle / dispatches of the big passes (verify or decode) and of the small ones (drafts), idle between passes; `K2_KERNELS=big|small` lists the kernels of one pass type.
- `k3_seq.py <prof dir> [first] [count]` : the pass sequence (gap before, wall, busy, dispatches).
- `g1-greedy.sh <tag> <build>...` : ab.sh greedy runs, no-spec then MTP, into `g1-<tag>.log`.
- `dp2.sh` : decode-profile.sh with `DP_REPEAT` requests per load (`k1-builds.sh` uses it, `K1_REPEAT=2` analyses the second request).
- `k4_gaps.py` : idle gaps by size and the big passes grouped by dispatch count (long verify batches, slow passes).
- `k5_hipcalls.py` : the host's HIP calls per step (needs `K1_HIP=1`); `k6_apiseq.py` : the HIP call sequence of a mostly idle pass; `k7_bursts.py` : runs of blocking host copies.
- `k8_before.py <prof dir> <kernel>` : what is dispatched before a kernel (which producers feed `quantize_q8_1`).
- `h1-hoststacks.sh`, `h3-statecalls.sh` : gdb on the second request (stack samples; breakpoints on the batched state reads / writes).
- `h2-hosttiming.sh <tag> <build>...` : `LLAMA_HOST_TIMING=1` on the greedy run.

## 2. Where the step time goes (traces of 2026-12-04, first GPU, per step)

Commands: `bash k1-builds.sh fn-xl-final.args mtp v30 v31dev`, `bash k1-builds.sh fn-xl-final-nospec.args nospec v30 v31dev`. Traced numbers carry the rocprofv3 overhead (about +3 us per dispatch).

| MTP step (traced) | v30 | v31dev |
|---|---:|---:|
| wall | 38.3 ms | 47.2 ms |
| kernels | 2,901 | 3,895 |
| GPU busy | 24.8 ms | 28.9 ms |
| verify pass: wall / busy / dispatches | 29.5 / 20.5 / 2,640 | 36.0 / 24.1 / 3,587 |
| MTP state pass (after verify) | 0.8 ms, 37 k | 1.03 ms, 70 k (+ a 3-copy pass) |
| 3 draft passes, each | 1.25 ms, 81 k | 1.42-1.48 ms, 84 k |
| extra copy pass before the verify | - | 0.6 ms wall (11 copies, 49 us busy) |

| no-spec step (traced) | v30 | v31dev |
|---|---:|---:|
| wall | 29.4 ms | 32.2 ms |
| kernels | 2,602 | 3,209 |
| GPU busy | 19.0 ms | 20.3 ms |

Ranked gaps (us per step per GPU, MTP trace; no-spec in brackets):

| # | what | v30 | v31dev | gap |
|---|---|---|---|---|
| 1 | QSA attention of the verify batch | sparse mma (1,16), q8_0 in place: 562 + fixup 87 + lists 30 | dense `flash_attn_tile<256,256,4,4>` on an f16 copy: 2,140 + `dequantize_block_q8_0_f16` 694 + combine 61 | +2.2 ms [no-spec: vec kernel dense 1,221 vs 595: +0.67] |
| 2 | `quantize_q8_1` launches | 167 x, 223 us | 658 x, 812 us | +0.6 ms busy, +491 dispatches (~+1.5 ms of gaps) [+398 x, +0.45] |
| 3 | F32 mat-vec (router, gates, HC) | `mul_mat_vec_f` 215 x 605 + `mul_mat_vec_f32_rows` 48 x 545 | `mul_mat_vec_f<float,float,4,256>` 263 x 1,956 | +0.8 ms [+0.64] |
| 4 | BF16 indexer projections, 4 columns | `mul_mat_vec_f` bf16 24 x 245 | `mul_mat_f` bf16 24 x 1,050 | +0.8 ms [0] |
| 5 | scale / silu chains | `scale_unary_scale` 106 x 145 | `scale_f32` 121 + `unary silu` 108 + gated silu 48: 296 us | +0.15 ms busy, +170 dispatches [+113] |
| 6 | indexer + top-k | sgemm + `top_k_row` + qsa_pool/expand: ~860 us, ~95 x | lightning_indexer + radix (4 select + 4 histogram per layer) + get_rows + top_k_mask: ~950 us, ~200 x | +0.1 ms busy, +100..170 dispatches |
| 7 | RCCL all-reduce | 2,603 | 2,939 | +0.34 ms (wait for the slower GPU, follows the others) |
| 8 | host side of the draft loop | | | about +2 ms traced: draft passes +0.2 ms each, an 11-copy pass before each verify (0.6 ms), state pass +0.25 ms |
| - | norms / rope | 969 us | 501 us (`rms_norm_mul_rope`) | -0.47 ms (v31dev better) |
| - | dense q8_0 mat-vec | 455 x 6,281 us (tall-K, fused GLU variants) | 506 x 6,280 us | 0 busy, +50 dispatches |

The verify pass holds +6.5 ms of the +8.9 ms traced (busy +3.6, idle +2.9 for +950 dispatches); the draft side about +2.2 ms.

Greedy baselines (`bash g1-greedy.sh <tag> <build>`: ab.sh, 2 requests per load; the second MTP request runs with the n-gram drafters primed by the first, so its verify batches are longer and its text differs from the first: compare request 1 with request 1 and request 2 with request 2):

| build | no-spec ms/step (req 1 / 2) | prefill (req 2) | MTP req 1 | MTP req 2 | VRAM MTP |
|---|---|---|---|---|---|
| v30 | 23.45 / 23.22 | 1,916 | 32.65 ms/step, 3.17 tok/step | 34.65, 3.75 | 31,430 |
| v31dev at the start | 25.78 / 25.61 | 1,893 | 37.66, 3.18 | **57.63, 4.11** | 31,123 |

The second request is where most of the pooled gap sits: +23 ms per step against +5 for the first. The single-request traces above do not show it (few n-gram drafts), see 2b.

## 2b. The second request of a load (n-gram drafters primed): where +23 ms per step came from

Commands: `K1_REPEAT=2 K1_TOKENS=1024 bash k1-builds.sh fn-xl-final.args mtp2 v30 v31dev`, `K1_HIP=1 K1_REPEAT=2 bash k1-builds.sh fn-xl-final.args hip2 v31dev v30`, `bash h2-hosttiming.sh base v31dev v30`, `bash h3-statecalls.sh <build>`.

- Traced: v30 41.5 ms/step, v31dev 68.4; GPU busy 26.3 vs 33.5, so 35 ms of each v31dev step is not GPU time (v30: 15).
- `k4_gaps.py`: v31dev has 191 idle gaps of 50-150 us per step (13.8 ms/step), v30 has 11 (0.8 ms). They sit in passes of 1,000-1,440 dispatches that are all `__amd_rocclr_copyBuffer` (wall 64-103 ms, busy 2-3 ms).
- `k7_bursts.py`: runs of 5,617 blocking copies (hipMemcpyAsync + hipStreamSynchronize pairs), 13 per 93 steps, 167-270 ms each. v30: runs of 576, 21-31 ms each.
- `h3-statecalls.sh`: the runs are `common_prompt_checkpoint::update_tgt` (state_seq_get_data, PARTIAL_ONLY) before a draft longer than n_rs_seq = 3 and `load_tgt` after its partial acceptance: 181 tensor ranges per call through `ggml_backend_tensor_get_n` / `set_n`. The meta buffer had no batched entry points, so every piece of every range (about 31 per range: the recurrent state is head-interleaved across the two devices) was one blocking copy. The target context runs with upstream's `rs_replay` recurrent memory (122.9 MiB instead of v30's 450 MiB of snapshot planes, hence the lower VRAM peak), which writes more ranges than v30's layout.
- `LLAMA_HOST_TIMING`, host time between decode calls outside synchronize, per batch call in the second request: v31dev 5.4 / 3.3 / 9.5 ms, v30 0.65 / 0.58 / 0.11 ms.
- Not a kernel matter, and not fixable here: upstream 7df8b876b (#31350) restores the checkpoint after every partially accepted draft longer than n_rs_seq (`n_draft > n_rs_seq`) and replays the accepted prefix as one more batch. v30 restored only when the rollback itself was longer (`n_rollback > n_rs_seq`). So v31dev runs more restores and more replay batches than v30 on n-gram heavy text, by design of an upstream correctness fix.
- Graph capture: both builds re-capture when the verify batch size changes (hipGraphInstantiate 6.5 vs 3.7 per step, hipGraphExecDestroy 6.3 vs 0.1, hipGraphExecUpdate 8.7 vs 7.4, direct hipLaunchKernel 1,415 vs 608 per step, all in the second request). v31dev keys graphs by first node only and updates in place without a bound (v30: one graph per token count, at most 32 in-place updates per instance). Not changed, see the open items. VRAM after the second request: v31dev +6 MiB (31,117 -> 31,123), v30 flat.

## 3. Ports, one at a time

Each line: what, why (measured gap), result. Greedy = `g1-greedy.sh` (ab.sh, second request for no-spec; MTP request 1 / request 2). Text changes move MTP ms/step by about 1 ms, the no-spec run always has 1,024 steps.

| # | port | no-spec ms/step | MTP req 1 | MTP req 2 | notes |
|---|---|---|---|---|---|
| 0 | start | 25.61 | 37.66 ms (3.18 tok/step), 84.4 t/s | 57.63 (4.11), 71.3 t/s | |
| 1 | sparse tile kernel for QSA batches of up to 8 queries on RDNA4 (upstream's HIP sparse tile path was GCN only; selection in `fattn.cu`, the DKQ 256 instance compiled for RDNA4) | 24.94 | 38.34 (3.26) | 46.83 (3.71) | per call: dense tile 167 us -> sparse 31 us + mask compaction 25 us; the f16 copy of the whole q8_0 cache stays (54 us per layer) |
| 2 | meta buffer `get_tensor_n` / `set_tensor_n`: the pieces of a batched state read / write go to each device in one batched call (async copies, one synchronize) | - | 37.81 (3.26) | 43.28 (3.71), 85.6 t/s | a checkpoint or restore: 170-270 ms -> about 35 ms (v30: 21-31 ms with 576 copies); host time between decode calls 5.4-9.5 -> 1.3-2.4 ms per batch call in the second request |
| 3 | BF16 mat-vec up to 5 columns on RDNA4 (indexer projections left `mul_mat_f`); F32 mat-vec: 4 rows per block for many rows, 512 / 1024-thread blocks for fewer rows than CUs (`mul_mat_vec_f32_rows`, in `mmvf.cu`); q8_0 -> f16 conversion of the listed rows only when that converts fewer elements | 24.16 | 35.25 (3.29), 93.3 t/s | 46.63 (5.07), 108.6 t/s | test-backend-ops MUL_MAT: only the known f16 n=2105344 failure; FLASH_ATTN_EXT 4574 OK |

| 4 | q8_1 copies of mat-vec inputs (`q8-1-reuse.cuh`, host side in `mmvq.cu`): a context-owned cache named by root tensor, offset and row layout, so mat-vecs that read one input quantize it once; producers write the copy with their output (gated unary `UNARY -> MUL`, a new fused `SCALE -> SILU` kernel, the vectorized `rms_norm -> mul`, `dsv4_hc_pre`); copies of a tensor that a later node writes into are dropped | 23.16 | 33.95 (3.29), 96.9 t/s | 45.37 (5.07), 111.6 t/s | text md5 identical to row 3 in all three requests (same bytes as `quantize_q8_1`); `quantize_q8_1` 658 -> 180 per step (v30 167), kernels per step 3,895 -> 3,322, GPU busy 24.66 ms (v30 24.79); VRAM +10 MiB |
| 5 | q8_0 gate + up + GLU mat-vec fusion at 2-8 columns (upstream's fused kernel already loops over the columns; launcher and `ggml_cuda_should_fuse_mul_mat_vec_q` opened for q8_0): the shared expert of a verify batch | 23.22 | 33.67 (3.29), 97.7 t/s | 45.13 (5.07), 112.2 t/s | md5 identical; MUL_MAT_FUSION 2010 OK, MUL_MAT_ID_FUSION 15 OK, RMS_NORM 123 OK |

Pooled A/B after row 3 (`P1_BUILD_B=v31dev bash p1-pooled.sh v30 fn-xl-final.args r1204a X=0 X=0`): v30 82.90 t/s, 37.5 ms/step, 3.11 tok/step, prefill 1,747; v31dev 81.04 t/s, 37.1 ms/step, 3.01 tok/step, prefill 1,688; VRAM peak 31,447 vs 31,149 MiB. (v30 itself moved from 35.6 to 37.5 ms/step between two pooled runs: random first words, the pooled ms/step carries about 5% of text noise.)

Trace after row 4 (`bash k1-builds.sh fn-xl-final.args mtpc v31dev`, against the v30 trace of section 2): wall 39.76 vs 38.27 ms/step traced, GPU busy 24.66 vs 24.79, verify pass 31.0 vs 30.65 ms (3,011 vs 2,618 dispatches). What is left in the verify pass: the radix top-k (4 select + 4 histogram kernels per QSA layer against one `top_k_row`, +107 dispatches), `k_get_rows_float` +100, the mask compaction for the sparse lists (296 us per step, 25 us per call). On the draft side every input of every pass is one blocking upload: `ggml_backend_sched_copy_input` -> meta `set_tensor` (h3-statecalls.sh with `H3_BREAKS=ggml_backend_meta_buffer_set_tensor`): an 11-copy pass of 0.57 ms before each verify, the draft passes 1.31-1.37 ms against 1.22 on v30.

