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
