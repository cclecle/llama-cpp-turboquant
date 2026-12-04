# v31 (upstream 1579b0254 port): Flash-Next :XL step-cost recovery (2026-12-04)

Goal: Flash-Next :XL with MTP on v31dev back to v30's step cost (pooled <= ~36.3 ms/step, no-spec decode >= ~42 t/s, prefill not worse), Qwen3.5-122B unchanged, VRAM peak <= 31,444 MiB per card.

Start (given): pooled client-like v30 82.6 t/s / 35.6 ms/step / 2.94 tok/step / prefill 1,746; v31dev 71.3 / 41.5 / 2.96 / 1,665. Greedy no-spec v30 1,922 pp / 42.9 tg (23.3 ms/step), v31dev 1,898 / 39.2 (25.5).

## 1. Tools (validation/v31-scripts, copied to /mnt/gguf/r9v/bench)

- `k1-builds.sh <args> <tag> <build>...` : rocprofv3 kernel trace of each build on one args file (32k prompt, 512 tokens, greedy), kernel table side by side (`k1_kernels.py`, fixed for no-spec runs).
- `k2_passes.py <label>=<prof dir>...` : per step, wall / busy / idle / dispatches of the big passes (verify or decode) and of the small ones (drafts), idle between passes; `K2_KERNELS=big|small` lists the kernels of one pass type.
- `k3_seq.py <prof dir> [first] [count]` : the pass sequence (gap before, wall, busy, dispatches).
- `g1-greedy.sh <tag> <build>...` : ab.sh greedy runs, no-spec then MTP, into `g1-<tag>.log`.
- `g2-determinism.sh <tag> <build> [loads]` : the greedy MTP run over several loads, distinct md5 per request at the end; `G2_STRESS=n` adds n busy loops on the server's cores.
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

## 4. Tried and taken out: async host inputs through the meta backend

- What: upstream's scheduler copies the host inputs of a split with `set_tensor_async` and synchronizes once (`fast_async_host_input`), but excludes the meta backend, so under `-sm tensor` every graph input is a blocking copy per device (the fork's staged uploads addressed the same cost). The change let the meta backend take that path (caps from the devices, `set_tensor_async` falling back to a synchronized blocking write for the layouts it does not queue). Patch: `validation/v31-patches/meta-async-host-inputs.patch`.
- Speed (greedy, same texts): no-spec 23.22 -> 22.64 ms/step (44.1 t/s), prefill 1,903 -> 1,922; MTP request 1 33.67 -> 31.94 ms/step (103.0 t/s), request 2 45.13 -> 43.4 (116.6 t/s).
- Determinism: the first MTP load of that build gave another text (md5 42cb6675 / 6a0089e1 against 14697af4 / 087ec544). The next 16 loads gave the reference text: 1 + 4 + 6 plain loads, 5 loads under `G2_STRESS=6`, 1 load after a no-spec load. Not reproduced, cause not found. The no-spec text never changed.
- No logic error found by reading: the copies are queued on each device's compute stream before the graph, then synchronized; the CPU-computed inputs (per-layer token embeddings) already took an async path of the same kind before. The other change of this session that queues many async copies is row 2 (batched state reads / writes, async copies from / to pageable memory then one synchronize); it had 4 identical MTP loads before this build.
- Decision: taken out of the build (the targets are met without it), kept as a patch. Open: a longer soak of both variants (`g2-determinism.sh`, with and without the patch) before it goes back in.

## 4b. A bug of row 4 found by the full test-backend-ops, fixed

- `MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=4,n_used=2,b=0,m=64,n=16,k=768,...)` failed (ERR 0.47). The fallback path of `ggml_cuda_mul_mat_id` calls the mat-vec once per expert with a temporary src1 tensor on the stack: same tensor address, another data pointer, so the q8_1 cache returned the copy of the previous expert.
- Fix: a mat-vec takes its copy from the cache only when its src1 is the src[1] of a MUL_MAT / MUL_MAT_ID node being computed (`ggml_cuda_q8_1_reuse_applies`), and the data pointer is part of the name. MUL_MAT_ID 1153 OK. Flash-Next texts and speeds unchanged (no-spec 23.10 ms/step md5 23406b06, MTP 33.61 / 45.16 ms/step md5 14697af4 / 087ec544).

## 5. Final state (2026-12-04, build with rows 1-5 and the fix of 4b, async host inputs out)

| | v30 | v31dev at the start | v31dev now |
|---|---|---|---|
| Flash-Next :XL MTP, pooled client-like (`p1-pooled.sh ... r1204b`, run before the fix of 4b) | 81.48 t/s, 37.0 ms/step, 3.01 tok/step, prefill 1,747 | (given) 71.3 t/s, 41.5 ms/step, 2.96, prefill 1,665 | 86.28 t/s, 35.6 ms/step, 3.07 tok/step, prefill 1,685 |
| Flash-Next greedy no-spec (request 2) | 1,916 pp / 43.03 tg, 23.22 ms/step | 1,893 / 39.00, 25.61 | 1,917 / 43.25, 23.10 (md5 23406b06) |
| Flash-Next greedy MTP request 1 | 96.99 t/s, 32.65 ms/step, 3.17 tok/step | 84.35, 37.66, 3.18 | 97.9 t/s, 33.6 ms/step, 3.29 tok/step |
| Flash-Next greedy MTP request 2 | 108.15 t/s, 34.65, 3.75 | 71.29, 57.63, 4.11 | 112.2 t/s, 45.2, 5.07 |
| Flash-Next VRAM peak per card (pooled) | 31,444 MiB | 31,123 | 31,168 |
| Qwen3.5-122B :XL no-spec (`ab.sh v31dev q35-xl-final-nospec.args X=0`) | (given) 2,070 / 42.9 | (given) 2,115 / 41.6 | 2,121 / 43.63, 22.90 ms/step |
| Qwen3.5-122B :XL MTP (`ab.sh v31dev q35-xl-final.args X=0`) | (given) 61.2 t/s | (given) 60.5 | 62.2 / 62.5 t/s, 47.8 ms/step, 2.99 tok/step, VRAM 30,582 |

- Determinism of the final build: 6 MTP loads, one text per request (`g2-determinism.sh a8 v31dev 6`), plus the greedy runs above.
- After the fix of 4b the 122B checks were repeated (`G1_ARGS="q35-xl-final-nospec.args q35-xl-final.args" bash g1-greedy.sh q35b v31dev`): no-spec 2,132 / 43.96 (md5 e19fd889, as before the fix), MTP 62.17 / 62.54 t/s (md5 d09e5b25, as before).
- Tests on the final build (`bash t1-tests.sh v31dev`): test-backend-ops 23,187 OK; failing: the known `MUL_MAT(type_a=f16,...,n=2105344,k=32)`, and `ARGMAX(type_a=q6_K,m=124160,k=2560)` in that run (ERR 0.026). `test-backend-ops -o ARGMAX` alone: 0, 3, 0 FAIL lines in three runs on v31dev, 4, 4, 4 on v30: the coarse argmax head on random data, not stable from run to run. test-llama-archs: 602 executed, 1 failed in that run (`mistral4` on Meta, 1.01e-04); two more runs passed all 602 (same case 3.59e-05 and 4.96e-05; the run before the fix of 4b also passed all 602): the case sits close to its tolerance with random weights.
- VRAM over 6 greedy MTP requests on one load (`AB_REPEAT=6 G1_ARGS=fn-xl-final.args bash g1-greedy.sh vram v31dev v30`): v31dev 31,165 -> 31,173 MiB, v30 31,430 -> 31,433.
- The second pooled run has v30 at 37.0 ms/step again (35.6 in the given figures), so compare the arms of one run only.

## 6. Open items

1. Async host inputs through the meta backend (section 4): about -0.6 ms per no-spec step and -1.7 ms per MTP step, one unexplained different text in 17 loads. Needs a soak with and without the patch.
2. Upstream 7df8b876b restores the speculative checkpoint and replays the accepted prefix after every partially accepted draft longer than n_rs_seq; v30 did so only for rollbacks longer than n_rs_seq. More checkpoint restores and replay batches than v30 on n-gram heavy text. A checkpoint read or restore is now about 35 ms (181 ranges, 5,616 pieces, 123 MiB); folding the interleaved pieces of a range into one strided copy per device would cut the piece count 15x.
3. Graph capture: upstream keys a captured graph by its first node, resets the warm-up on every batch size change (direct launches until two equal calls) and updates instances in place without a bound. The fork's one graph per token count (183f1db72), capture limit (64faa121e) and bounded hipGraphExecUpdate (8754b4362, the guard for the ROCm kernarg leak) are not in. Measured on the second greedy request: hipGraphInstantiate 6.5 per step (v30 3.7), hipGraphExecDestroy 6.3 (0.1), hipGraphExecUpdate 8.7 (7.4), direct launches 1,415 (608). VRAM grows 8 MiB over 6 requests (v30 3). Not touched: it needs a decision and a long-run VRAM watch.
4. Left in the verify pass against v30: radix top-k of the indexer (8 kernels per QSA layer against 1, +107 dispatches per step), `k_get_rows_float` +100 dispatches, the mask compaction that rebuilds the sparse lists from the top-k mask (25 us per call, 0.3 ms per step). Verify batches of more than 8 tokens still run the dense WMMA kernel on an f16 copy of the whole cache.
5. Prefill: pooled 1,685 against 1,747 t/s on v30 (-3.5%); greedy second request 1,903 against 1,916. The fork's sparse masked prefill attention (lists per 8 queries) has an upstream counterpart at (256, 256, 8, 8) that is not enabled on WMMA.
6. Tests that are not stable from run to run on this rig: `ARGMAX(type_a=q6_K,m=124160,k=2560)` and `mistral4` on Meta in test-llama-archs (see section 5).
7. The unexplained text of section 4 is not attributed. The final build gave one text per request on 6 loads plus 3 greedy runs, which does not exclude a rare event: a soak (`g2-determinism.sh`) should precede a deployment.

## 7. Checkpoint reads / writes under -sm tensor: one copy per device slab through pinned memory

- Cause (code + logs). The checkpoint data of qwen35 / qwen35moe / qwen4exp with `n_rs_seq > 0` is the `rs_replay` recurrent state. Its split rules (`llama-model.cpp`, replay branches of `cache_r_l`, `cache_spk/spv/spgb_l`) cut every range into many head-interleaved pieces: r per conv column and q/k/v block, spk / spv per pending token, spgb in 32-byte pieces. v30's snapshot layout had only r and s with 2+hr and hr repeats. Pieces per target checkpoint (1 cell): TurboFable 27B 10,368 (v30 768), Qwen3.5-122B 7,056 (v30 720), Flash-Next 5,616 (v30 576). Row 2 of section 3 batched them, but on HIP `ggml_cuda_get_tensor_n` declines (batch-copy.cu), so each piece stayed one `hipMemcpyAsync` into pageable memory: about 16 us per extra piece on all three models ((218-64)/9,600, (159-60)/6,336, (128-49)/5,040 ms per piece), so the copies stay synchronous inside ROCm. Not affected: plain KV under PARTIAL_ONLY (writes nothing), iSWA (gemma 64 vs 63 ms), mirrored caches, single GPU (no meta buffer).
- Change (`ggml-backend-meta.cpp`, `get_tensor_n` / `set_tensor_n`): the pieces of a batch are collected (strided ones too). On a device a split row is contiguous, so the pieces of one range on one device tile one slab. Each slab is one copy into a 16 MiB pinned staging buffer per meta buffer (rounds of at most 16 MiB, one synchronize per simple buffer per round), then a host memcpy per piece; writes do the reverse. Slabs with gaps keep the old per-piece copies. No async copy into pageable memory is left on this path. Byte format unchanged.
- Measured (`ckpt_times.py` on the server logs; create = restore / superseding line -> created line, restore = checking -> restored):

| profile | create before | create after | v30 | restore before | restore after | v30 |
|---|---:|---:|---:|---:|---:|---:|
| TurboFable 27B :HQ (v7-smoke, 185 MiB) | 217.8 ms | 43.8 (v3 slots: 44.0 / 49.0) | 64.0 | 46.2 | 18.2 (18.2 / 19.0) | 27.2 |
| Qwen3.5-122B :XL (v7-smoke, 169 MiB) | 158.7 | 40.2 | 59.6 | 34.2 | 16.2 | 25.8 |
| Flash-Next :XL MTP (v3 s2, 133 MiB) | 130.4 | 33.2 | (FN-M 49) | 29.8 | 15.0 | (FN-M 21) |
| Flash-Next :XL no-spec (v3 s1, 113 MiB, no replay layout) | 37.1 | 29.4 | | 7.2 | 9.5 | |

- Texts: v7-smoke TurboFable :HQ md5 8bc5f2a5 / 401d6364 / 05b8ef3f and 122B b0179ef2 / 407bcddb / 841d3c26, the same as before the change; TurboFable :XL single GPU 6d614f59 / 356c78a1 / ed883998, unchanged. Slot files (v3-slots.py, Flash-Next :XL s1 no-spec and s2 MTP) bit-identical to the files of the build without the change (md5 c7030cca, c8c20982); restored texts as before (s1 847c4ac8 all SAME; s2 / s4 711ff6e2 new server SAME, same server DIFFERENT as before: the drafters are primed). TurboFable :HQ s2: new server SAME, same server DIFFERENT (same pattern).
- Flash-Next gate (`g1-greedy.sh ckpt v31dev`): no-spec md5 23406b06, 23.52 / 23.32 ms/step; MTP md5 14697af4 / 087ec544, request 1 33.63 ms/step (97.8 t/s), request 2 41.52 ms/step (122.0 t/s, was 45.13 / 112.2); VRAM 31,169 MiB per card.
- Cost: 16 MiB pinned host memory per meta buffer that does state IO, allocated on first use. Left: the restore of the no-spec Flash-Next state (113 MiB, large pieces) is 2.3 ms slower (extra host memcpy); the host memcpy is now the floor (about 185 MiB per TurboFable checkpoint); single `get_tensor` / `set_tensor` (llama_state_seq_save_file, scheduler inputs) unchanged.

## 8. Second pass: the verify-pass leftovers, TurboFable :HQ, prefill (2026-12-04, evening)

Start of this pass (build of section 7, `g1-r8base.log`): Flash-Next :XL MTP request 1 33.52 ms/step, request 2 41.44, no-spec 23.2, VRAM 30,696 MiB; Flash-Next :M 8k request 32.4 ms/step (v30 30.4); TurboFable :HQ greedy 67.1 ms/step (v30 63.1).

New tools (`validation/v31-scripts`, copied to the bench dir): `k10_layer.py <prof dir> <anchor kernel> [occurrence] [count]` (the dispatch sequence of one layer), `k11_longfa.py` (attention cost of the verify passes of more than 8 tokens against the short ones), `k12_prefill.py` (kernel table of the prefill window of a trace), `r8-final.sh` (the closing runs of this section).

Re-trace first (`bash k1-builds.sh fn-xl-final.args r8a v30 v31dev`, v30 again warm as `r8b`). Two things the trace of section 3 had hidden: v30's 4-warp q8_0 mat-vec for verify batches (`mul_mat_vec_q<q8_0, 4, false, false, true>`, 98 calls per step at 8.4 us against 13.8 us for the one-warp kernel) was not in the port, and the fork's `top_k_row` kernel was in the tree but only the argmax head called it.

| # | item | before | after | kept | text md5 |
|---|---|---|---|---|---|
| 1 | Mask compaction for the sparse lists (`flash_attn_mask_to_sparse_indices`, `fattn.cu`): 1,024 threads, each warp owns a contiguous range of columns, counts it, then writes behind the warps before it; no barrier per chunk | 23 us per call, MTP request 1 33.52 ms/step | 10 us per call, 32.93 ms/step | kept | same (same lists) |
| 2 | Tall-K q8_0 mat-vec at 2-8 columns on RDNA4 (v30 d5e2f18c5): 4 warps split the K loop below 2,048 rows and from 128 K blocks (`mmvq.cu`, `GGML_CUDA_MMVQ_TALL_K=0` = one warp) | 13.8 us per call (98 per step), 32.93 ms/step | 8.0 us per call, 31.95 ms/step (3.22 tok/step, another text) | kept | changes: the 4 warps sum the K loop in another order. MTP 14697af4 / 087ec544 -> 9594e813 / ce9152d4; no-spec 23406b06 -> 029b27d6 (the prompt tail is a batch of 2-8 tokens). With `GGML_CUDA_MMVQ_TALL_K=0` the old texts come back |
| 3 | Indexer top-k on HIP through `top_k_row` (one dispatch) in place of the radix select (init + 4 histogram + 4 select + gather), `top-k.cu`, `GGML_CUDA_TOP_K_ROW=0` = radix. Same set, ties take the lowest columns in both | 10 dispatches, about 33 us per QSA layer; 31.95 ms/step | 1 dispatch, 9 us; 31.35 ms/step | kept | same |
| 4 | Staged uploads (v30 695845f26, `ggml-cuda.cu`): writes of up to 4 MB into compute buffers go through a 64 MB pinned ring on one upload stream per device, ordered on the GPU with the graphs by events; every other copy path of the buffer and backend interfaces waits for the uploads (`GGML_CUDA_STAGED_UPLOAD=0` = blocking copies). Not the taken-out async patch of section 4: the source is copied into pinned memory before the call returns | MTP 31.81 / 40.23 ms/step (same build, env off) | 29.93 / 38.51 ms/step; no-spec 23.2 -> 22.3 ms/step with items 1 and 3 | kept | same |
| 5 | Sparse tile kernel for verify batches of more than 8 queries (rule on gathered rows against cache rows) | long passes (6 of 76 in request 2): attention 11.97 ms per pass | 11.15 ms per pass at the widest rule, no change at the rule that never reads more rows than the dense kernel | reverted | - |
| 6 | RDNA4 WMMA verify band (v30 b3797e4c2, selection only): head 256, 5-8 Q heads per K/V head, 2-8 queries run `flash_attn_ext_f16<256, 256, 2, 8>` in place of `flash_attn_tile<256, 256, 8, 2>`, with a fixed number of blocks per output tile (one per CU; `GGML_HIP_FA_BAND_WMMA=0`, `GGML_HIP_FA_BAND_WMMA_SPLIT`). TurboFable 27B :HQ (12 Q heads / 2 K/V heads per card, f16 cache) | tile 408 us per call, 6.8 ms per step; greedy 67.09 ms/step, 50.3 t/s (v30 63.12, 54.6) | 186 us per call (323 us before the fixed block count); greedy 62.31 ms/step, 56.4 t/s; request 2 91.1 t/s (v30 64.7) | kept | TurboFable changes (2456af36 -> 07c66918 / 5acbd94c); Flash-Next and 122B unchanged |
| 7 | `mm_ids_helper` over 8 warps per expert from 512 tokens (v30 60033c411, on upstream's tile_spec output, `mmid.cu`, `GGML_CUDA_MMID_WAVES=0` = one warp) | 414 us per call, 0.97 s per 32k prefill; no-spec prefill 1,921 t/s, MTP 1,527 / 1,703 | (v30: 67 us per call) no-spec 2,016 t/s, MTP 1,592 / 1,786 (v30 1,607 / 1,781) | kept | same |

Notes per item:

- Item 5: at 33k cells a query gathers 4,099 rows, so the per-query gathers beat the dense WMMA kernel only up to about 13 queries, and most long passes of the test carry far more tokens (n-gram drafts). Each long pass costs about 108 ms of wall for 12 ms of attention: the rest is the graph re-capture of section 2b, which is not touched.
- Item 6 is the selection part of the v30 band. Not ported: the native q8_0 K/V read inside the WMMA kernel (a q8_0 cache is still converted to f16 for the batch, as for the tile kernel before) and the round-robin K/V split that gave every width the same summation order. `n_q = 1` keeps the vector kernel.
- v30 measured right after a v31dev load is slow for two to three loads (prefill 706-1,105 t/s, 35.7-42.1 ms/step against 1,607 and 32.65 when it runs alone): `g1-r8v30*.log`. The v30 figures used here are the ones of section 2 and the warm trace `r8b`.
- A CPU job on the rig during a measurement halves the prefill of that run (the first v30 run of this pass). The trace tools were only run between measurements after that.

Trace after items 1-4 (`r8c` against v30 `r8b`, per step, traced): wall 37.55 against 38.83 ms, GPU busy 23.65 against 24.87, verify pass 29.71 ms / 2,833 dispatches against 30.39 / 2,603, draft passes 1.17 against 1.13 ms. A QSA layer's attention block (indexer, top-k, mask, lists, conversion, attention, combine): 89 us in 8 dispatches against 105 us in 7 on v30. A recurrent layer: 54 dispatches, 532 us against 51 and 560.

Prefill trace of the same runs (`k12_prefill.py`, first request): v30 20.4 s, v31dev 22.0 s. Two gaps: `mm_ids_helper<10>` 973 ms against v30's `mm_ids_helper_waves<10, 8>` 155 ms (item 7), and the QSA attention, dense `flash_attn_ext_f16<256, 256, 16, 4>` 1,805 ms against v30's sparse `(8, 8)` lists 691 + 165 ms (left, see below).

Left, with the reason:

- Sparse masked QSA attention at prefill: +0.95 s per 32k prompt against v30 (about 4.5% of the prefill). Needs upstream's wide sparse variant of the mma kernel compiled and validated for WMMA, or the fork's (8, 8) list kernel ported. With item 7 the greedy prefill is at v30's level anyway.
- `k_get_rows_float` (+100 dispatches per step) and the indexer key store of a QSA layer (about 17 small dispatches): upstream's replay layout of the recurrent state and its persistent pooled keys. Layer for layer the cost is at or below v30's, see the trace above.
- `h_nextn_dev_alloc: the device has no events`: upstream's on-device handoff of the hidden rows to the MTP context needs backend events that the meta backend does not have. v30 also went through host memory, so nothing was lost; the draft passes cost the same as on v30.
- `Flash Attention over K/V rows not supported`: the kv_rows attention is NVIDIA only in upstream (`fattn.cu`), on one HIP device as well as on Meta. Not a v30 feature.
- Native q8_0 K/V in the WMMA kernel and the fixed-order K/V split of the band (item 6), the fork's sparse (1, 16) kernel for long verify batches (item 5).
- An unknown file appeared in the worktree during this pass (`validation/v31-scripts/l1-graphleak.py`, also in the bench dir, 19:30 rig time); `sync.sh` committed it with a wip commit. It was not run and not edited here.

State at the end of this pass (the bench dir `/mnt/gguf/r9v` was deleted on the rig while the closing runs were in flight, so the list below separates what was measured from what was not):

| | v30 | start of this pass | end (build with items 1-4, 6, 7) |
|---|---|---|---|
| Flash-Next :XL no-spec (request 2) | 1,916 pp / 23.22 ms/step | 1,928 / 23.2, md5 23406b06 | 2,016 pp / 22.02 ms/step, md5 029b27d6 (`ab-r8-4.log`) |
| Flash-Next :XL MTP request 1 / 2 | 32.65 / 34.65 ms/step (3.17 / 3.75 tok/step) | 33.52 / 41.44 (3.29 / 5.07), md5 14697af4 / 087ec544 | 30.08 / 38.56 (3.22 / 4.81), 106.95 / 124.56 t/s, md5 9594e813 / ce9152d4, prefill 1,592 / 1,786 (`ab-r8-5.log`) |
| Flash-Next VRAM per card (MTP greedy) | 31,430 MiB | 30,696 | 30,646-30,651 |
| Flash-Next :M 8k request (v7-smoke) | 30.5 ms/step, 105.8 t/s | 32.5, 96.2 t/s | 30.1 ms/step, 99.6 t/s, peak 30,692 MiB (build with items 1-4 only) |
| TurboFable 27B :HQ greedy, request 1 / 2 | 63.12 / 63.47 ms/step, 54.6 / 64.7 t/s | 67.09 / 66.96, 50.3 / 59.4 t/s | 62.31 / 65.29 ms/step (3.52 / 5.95 tok/step), 56.4 / 91.1 t/s, VRAM 21,271-21,305 (v30 21,763) |
| Qwen3.5-122B :XL no-spec / MTP | - | 2,132 pp / 43.96 t/s; 62.17 / 62.54 t/s | 2,114 / 43.86, md5 e19fd889; 63.87 / 64.30 t/s, md5 d09e5b25, VRAM 30,153 (build with items 1-4, 6) |

Measured and done:

- Determinism: Flash-Next MTP 4 loads, one text per request (9594e813 / ce9152d4), TurboFable :HQ 4 loads (07c66918 / 5acbd94c), both on the build with items 1-4 and 6. Item 7 kept the Flash-Next texts on one no-spec and one MTP load.
- `test-backend-ops -o MUL_MAT_ID` on both GPUs after item 7: 1,153 OK, 0 FAIL each.

NOT done (the closing chain `r8-final.sh` was cut by the deletion; its logs are gone):

- The full `test-backend-ops` and `test-llama-archs` on the final build, and `-o MUL_MAT`, `TOP_K`, `FLASH_ATTN_EXT`, `TOP_K_MASK` on either GPU after items 1-4 and 6. Items 2, 3, 6 and the staged uploads are covered by the greedy runs only.
- The pooled client-like A/B against v30 (target: pooled prefill not below v30). Only the greedy prefill is known.
- The :M smoke, the 122B check and the determinism soak on the last build (item 7 came after them); 122B prefill with item 7 is not measured.
- Staged uploads on single-GPU rungs and on models other than Flash-Next, TurboFable :HQ and 122B; the band on q8_0 caches and on single-GPU qwen35 rungs (same rule applies there, not measured). TurboFable VRAM rose 34 MiB between request 1 and 2 with the band (21,271 -> 21,305): not followed over more requests.

Re-run after the bench dir was restored at `/mnt/cache/bench` (final build, args rebuilt with `v7-args.sh` and `r8-args.py`, chain `r8-final.sh`):

| run | result |
|---|---|
| Flash-Next :XL no-spec | md5 029b27d6, 22.79 / 22.25 ms/step, prefill 1,718 / 2,015 t/s, VRAM 27,971 MiB |
| Flash-Next :XL MTP | md5 9594e813 / ce9152d4, 30.28 / 38.91 ms/step, 106.26 / 123.44 t/s, prefill 1,591 / 1,785, VRAM 30,646-30,651 |
| Flash-Next :M smoke, 8k request | 99.91 t/s, 200 of 300 tokens from drafts: 30.0 ms/step (v30 30.5), prefill 1,865 t/s (v30 1,722), peak 30,692 MiB, no suspicious log line |
| TurboFable :HQ greedy | md5 07c66918 / 5acbd94c (6th load with these texts), 62.72 / 65.55 ms/step, 56.05 / 90.73 t/s, VRAM 21,270-21,304 |
| Qwen3.5-122B :XL | no-spec md5 e19fd889, 2,172 pp / 44.01 t/s; MTP md5 d09e5b25, 63.60 / 64.25 t/s, 47.03 / 46.56 ms/step, prefill 1,868 / 1,997, VRAM 30,151 |

Tests on the final build (chain `r8-final.sh`), and a crash they found in item 4:

- `test-backend-ops` full, first GPU: 23,188 OK, only the known `MUL_MAT(type_a=f16,...,n=2105344,k=32)` fails. Second GPU: `MUL_MAT` 2,881 OK with the same single failure, `TOP_K` 538 OK, `FLASH_ATTN_EXT` 4,576 OK, `TOP_K_MASK` 40 OK, `MUL_MAT_ID` 1,153 OK.
- `test-llama-archs` segfaulted in `ggml_cuda_staged_upload` (inside libamdhip64, case llama / Meta / MoE). Not a HIP fault: the staged upload kept the streams of destroyed backend contexts in its lists (the streams that ran graphs since the last upload, the uploads each stream has seen) and recorded an event on a freed stream. The test creates and frees many contexts; a server that frees a context (model unload, sleep) would have hit it too. v30 has the same code. Fix: `~ggml_backend_cuda_context` removes its streams from the lists (`ggml_cuda_staged_upload_forget`). With `GGML_CUDA_STAGED_UPLOAD=0` the test passed before the fix; after the fix all 602 pass.

Closing numbers (build with items 1-4, 6, 7 and the stream fix; this supersedes the "NOT done" list above):

- Gate after the fix (`g1-r8fix.log`): no-spec md5 029b27d6, 22.31 / 22.09 ms/step, prefill 1,735 / 2,033 t/s, VRAM 27,968 MiB; MTP md5 9594e813 / ce9152d4, 30.53 / 39.09 ms/step, 105.37 / 122.85 t/s, prefill 1,596 / 1,796, VRAM 30,646-30,650.
- Pooled client-like A/B (`P1_BUILD_B=v31dev bash p1-pooled.sh v30 fn-xl-final.args r1204e X=0 X=0`, 6 requests per arm): v30 80.18 t/s, 37.7 ms/step, 3.03 tok/step, prefill 1,369 t/s, peak 31,444-31,458 MiB; v31dev 95.61 t/s, 31.8 ms/step, 3.04 tok/step, prefill 1,780 t/s, peak 30,639-30,645 MiB. v30's prefill in this run carries its slow-after-v31dev effect (1,747 in the runs of section 3); v31dev is above both figures.
- Still not done: a determinism soak on the very last build (4-load soaks ran before item 7 and the stream fix; since then 3 Flash-Next loads and 1 TurboFable load gave the same texts), staged uploads and the band on single-GPU rungs, a long VRAM watch of the band (TurboFable +34 MiB between request 1 and 2).
- `p1-pooled.sh` needs `openai_bench.py` in the bench dir: it is `scripts/fleet/openai_bench.py` of the tree, copied there by hand after the restore.

## 9. The two v30 attention items still missing: sparse QSA prefill attention, native q8_0 K/V (2026-12-04, night)

Start (build of section 8): Flash-Next no-spec md5 029b27d6, 22.09 ms/step, prefill 2,033 t/s, VRAM 27,968 MiB; MTP md5 9594e813 / ce9152d4, 30.53 / 39.09 ms/step, prefill 1,596 / 1,796, VRAM 30,646-30,650.

New tools (`validation/v31-scripts`, copied to `/mnt/cache/bench`):

- `f9-fill.sh <tag> <build> [env ...]` + `f9_fill.py` : prefill speed against cache fill. One conversation on one load of Flash-Next :XL no-spec (ctx 262144); each turn adds a user message on top of the cached turns; the measured turns add about 8k tokens at fills of 0, 8k, 32k, 100k, 200k tokens (`F9_FILLS`, `F9_CHUNK`). `F9_TRACE=1` runs it under rocprofv3.
- `k13_fill.py <prof dir> <f9 log>` : attention kernel time per turn of such a trace and per ubatch of 2,048 tokens (first GPU, the 12 QSA layers summed). The turns are cut with the CLOCK_MONOTONIC stamps the client prints (the clock of the trace).
- `s9-fatest.sh <tag>` : `test-backend-ops -o FLASH_ATTN_EXT` on each GPU. `s9-final.sh` : the closing runs of this section.

### Item 1: sparse QSA attention for batches of more than 8 queries (kept)

- What v30 had: the lists of 8 queries at `flash_attn_ext_f16<256, 256, 8, 8>` with `use_sparse` (530343d58). It is upstream's own wide sparse variant of the mma kernel, v30 only opened it for WMMA. The port had it compiled but upstream selects it for NVIDIA and MFMA only, so batches of more than 8 queries ran the dense `(16, 4)` kernel over the whole cache.
- Change (`fattn.cu` only, no kernel code): `ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse` has an RDNA4 rule, and `ggml_cuda_flash_attn_ext_mma_f16_get_ncols2` returns 8 when it holds. Rule: head 256, more than 8 queries, more than 4 Q heads per K/V head, a packed mask without head dimension, `n_kv_max > 0`, no bias / K/V rows / LSE / softcap, at least 4,096 K/V rows and K/V rows >= 2.5 x `n_kv_max`. `GGML_CUDA_FA_SPARSE=0` = dense; `GGML_CUDA_FA_SPARSE_MIN_RATIO` = the 2.5 in percent (default 250). The mask compaction (section 8 item 1) and the q8_0 -> f16 conversion are the existing ones.
- Cases: prefill ubatches, verify batches of 9 queries and more (n-gram drafts), unified multi-slot prefill (one stream, the lists of a group of 8 queries may span two slots) and several streams (`K->ne[3] > 1`, test case `nr23 = {12, 2}`, 67 queries). Still dense: batches of more than 8 queries below the break-even fill (under about 10.2k cells on Flash-Next); 5 to 8 queries when the sparse tile rule does not hold (cache under 4,096 rows or `n_kv_max` above a quarter of it); models with 4 or fewer Q heads per K/V head per device. Batches of up to 8 queries keep the sparse tile kernel.
- Break-even (`F9_TRACE=1 bash f9-fill.sh sparse v31dev GGML_CUDA_FA_SPARSE_MIN_RATIO=0` against `... dense v31dev GGML_CUDA_FA_SPARSE=0`): Flash-Next has `n_kv_max` = 4,099 (2,051 window + 2,048 selected). The ubatch at 7-8k cells costs 42 ms sparse against 36 ms dense (the lists of 8 queries hold nearly the whole cache there); the ubatches at 10-17k cells 42 ms against 60 ms. Dense grows by about 5 ms per 1,000 cells, so the lines cross near 9.3k cells = 2.3 x `n_kv_max`; the default is 2.5. A verify batch of 9 queries has the same ratio of sparse to dense tiles as a full ubatch (4 to 3), so one threshold serves both.

Attention kernel time per ubatch of 2,048 tokens (ms, first GPU, 12 QSA layers; kernel + mask compaction + q8_0 -> f16 conversion; traces `prof-f9-sparse`, `prof-f9-dense`, `prof-f9-t-v30`):

| cache fill | v31dev dense (before) | v31dev sparse | v30 |
|---|---:|---:|---:|
| 0 -> 7k | 23.8 | 30.3 (ratio 0: sparse from 4,096 cells; the default keeps this dense) | 28.0 |
| 8k -> 17k | 72.9 | 51.0 | 46.1 |
| 34k -> 41k | 256.9 | 77.7 | 69.3 |
| 101k -> 109k | 652.2 | 120.0 | 103.4 |
| 200k -> 209k | 1,294.3 | 145.5 | 125.1 |

At 200k the 145.5 ms are: kernel 97 (v30 92), mask compaction 37 (it scans 8 mask rows of the whole cache per list; v30's compaction: 22), conversion 7 (v30 8), the decode kernels of the 16 generated tokens 4. The compaction of section 8 item 1 was tuned for one query per list; at 8 queries per list and 200k cells it is slower than v30's (2.5 against 1.3 ms per call). Left: 15 ms of a 1,500 ms ubatch.

Prefill speed of the added chunk (t/s, untraced: `F9_FILLS="0 8192 32768 100000 200000" bash f9-fill.sh u-v31 v31dev`, `... u-dense v31dev GGML_CUDA_FA_SPARSE=0`, `... u-v30 v30`):

| cache fill | new tokens | v31dev before (dense) | v31dev now (default) | v30 |
|---|---:|---:|---:|---:|
| 0 | 7,161 | 1,709 | 1,696 (same path) | 1,617 |
| 8k | 8,708 | 1,808 | 1,834 | 1,686 |
| 34k | 7,089 | 1,489 | 1,717 | 1,529 |
| 41k -> 101k (fill turn) | 60,337 | 1,306 | 1,746 | 1,470 |
| 101k | 7,993 | 1,130 | 1,604 | 1,283 |
| 109k -> 200k (fill turn) | 91,165 | 970 | 1,571 | 1,196 |
| 200k | 8,437 | 774 | 1,369 | 1,013 |

VRAM during the run: 27,974 MiB per card against 27,972 dense (v30 28,570-28,595). The 200k fill was run in full.

Results on the final build (default ratio 250; chain `s9-final.sh`):

| run | before | after |
|---|---|---|
| Flash-Next :XL no-spec (`g1-s9b.log`) | md5 029b27d6, 22.09 ms/step, prefill 1,735 / 2,033 t/s, VRAM 27,968 | md5 ba8f0b4e, 22.35 / 22.10 ms/step, prefill 1,877 / 2,142 t/s (+5.4%), VRAM 27,968-27,970 |
| Flash-Next :XL MTP | md5 9594e813 / ce9152d4, 30.53 / 39.09 ms/step, 105.4 / 122.9 t/s, prefill 1,596 / 1,796, VRAM 30,646-30,650 | md5 0c0f4260 / b32927ec, 30.88 / 35.78 ms/step (3.16 / 4.68 tok/step), 102.2 / 130.6 t/s, prefill 1,676 / 1,897, VRAM 30,648-30,649 |
| Pooled client-like A/B (`P1_BUILD_B=v31dev bash p1-pooled.sh v30 fn-xl-final.args r1205s9 X=0 X=0`) | v31dev 95.61 t/s, 31.8 ms/step, prefill 1,780 (v30 in that run 80.18 t/s, 1,369) | v31dev 94.70 t/s, 31.9 ms/step, 3.02 tok/step, prefill 1,871 t/s, peak 30,642-30,647 MiB; v30 82.80 t/s, 36.7 ms/step, 3.04 tok/step, prefill 1,744, peak 31,444-31,445 |
| Flash-Next :M smoke, 8k request (np 2, unified KV) | 99.91 t/s, 30.0 ms/step, prefill 1,865 | 2 runs: 102.5 t/s (201 of 300 tokens from drafts, 29.6 ms/step), prefill 1,863 / 1,875; the same day with `GGML_CUDA_FA_SPARSE=0`: 100.5 / 101.6 t/s, prefill 1,889 / 1,879. Peak 30,692-30,693 MiB, no suspicious log line. (The first smoke of the chain gave 1,673 t/s prefill, not reproduced in 4 later runs.) |
| TurboFable :HQ greedy (4 loads) | md5 07c66918 / 5acbd94c, 62.72 ms/step | same md5 on 4 loads, 61.8-62.5 / 65.0-65.4 ms/step, VRAM 21,271-21,306 |
| Qwen3.5-122B :XL | no-spec md5 e19fd889, 2,172 pp / 44.01 t/s; MTP md5 d09e5b25, 63.6-64.3 t/s | same md5; 2,098 / 2,181 pp, 44.15 / 44.12 t/s; MTP 63.77 / 64.31 t/s, VRAM 30,151 |

- Text: the Flash-Next texts change (no-spec, MTP, :M). Reason: the sparse kernel sums each query's softmax over its list in list order and splits the K/V blocks between CUDA blocks at other points than the dense kernel, so the prefill hidden states differ in the last bits. With `GGML_CUDA_FA_SPARSE=0` the :M smoke gives the old texts (5c61334f). TurboFable and 122B have no `n_kv_max` hint: same texts.
- Determinism: Flash-Next MTP 4 loads, one text per request (0c0f4260 / b32927ec, `g2-s9fn.log`); the no-spec text twice ba8f0b4e on each of 2 builds of the change.
- Verify batches: the second MTP request (n-gram drafts, long verify batches) goes from 39.09 to 35.78 ms/step at 4.68 tok/step (4.81 before; another text, so about 1 ms of this is text).
- VRAM: unchanged in every run (the lists are at most 8 x `n_kv_max` entries per group of 8 queries, up to 34 MiB of pool memory at ubatch 2,048, freed after the call).
- Tests: `test-backend-ops -o FLASH_ATTN_EXT` 4,576 OK, 0 FAIL on each GPU, before and after the ratio change (the cases of the wide lists were already in the merged test: gqa 12 with 9 / 16 / 32 / 64 / 256 / 1,027 queries, q8_0 and f16, 2 streams with 67 queries; no case added). Full `t1-tests.sh v31dev`: test-backend-ops 23,188 OK, only the known `MUL_MAT(type_a=f16,...,n=2105344,k=32)` fails; test-llama-archs 602 executed, `mistral4` on Meta failed once (1.28e-04, the unstable case of section 5, head 320: not on this path), a second run passed all 602.

### Item 2: native q8_0 K/V read in the WMMA kernels (dropped)

Dropped by the user 2026-12-04: judged not worth the rebase cost; rows-only q8_0 -> f16 conversion kept. Nothing was written or measured for it. For reference, figures seen in the traces of item 1: the conversion costs 0.4 ms per prefill ubatch at 8k cells, 7 ms at 200k (0.5% of the ubatch); upstream's mma kernel already carries K/V type parameters (`T_K`, `T_V`, `flash_attn_load_tile_impl`), so a later port would be one load-tile specialization, not a kernel copy.

### Left after this section

- The mask compaction for lists of 8 queries is slower than v30's at large fills (2.5 against 1.3 ms per call at 200k cells, 37 against 22 ms per ubatch). It scans the 8 mask rows of the whole cache; about 1% of the prefill at 200k, more at 850k cells.
- The sparse kernel itself grows with the fill although the lists do not (67 ms per ubatch at 34k, 97 at 200k; v30 the same: 61 -> 92): probably the gather of each mask value from the full-width mask rows (not profiled). At 850k cells the mask (2,048 x 850k halves = 3.5 GB per ubatch) is the next cost to look at; not measured here (no model at that size on the rig).
- Stream-k splits the work as if every list had the full length (8 x `n_kv_max`), so the blocks of a group are uneven. v30 had the same.
- Under the break-even (about 10.2k cells) batches of more than 8 queries stay dense, as before this section.
