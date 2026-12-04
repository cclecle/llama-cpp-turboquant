# v31dev functional validation against v30 (2026-12-04)

Build under test: `/opt/llamacpp/llama-cpp-mine-v31dev` (worktree `C:\GIT\llama-cpp-v31`, branch `rebase/upstream-20261204`, started at 186b4b88a, plus the fixes of section 2). Reference: `/opt/llamacpp/llama-cpp-mine-v30`. Pure upstream at the pin: `/opt/llamacpp/llama-cpp-mine-vup1204`. All runs on the rig, one GPU job at a time, production units stopped throughout. Logs: `/mnt/gguf/r9v/bench/v31val/` unless another path is given. Tools: `validation/v31-scripts/` (copied to `/mnt/gguf/r9v/bench/`).

Scope note: after the fourth fix the scope was reduced to "finish the runs, no more investigation or engine edits". Failures found after that point are recorded with their repro only.

## 1. Status

| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | Determinism soak, Flash-Next :XL MTP | PASS | 22 loads, 44 requests: 14 plain (`g2-determinism.sh val1 v31dev 14`) + 8 under `G2_STRESS=6` (`val1s`). Request 1 always md5 14697af4, request 2 always 087ec544. Logs `g2-val1.log`, `g2-val1s.log` in the bench dir. Run before the fixes of section 2; the three later `g1-greedy.sh` runs (after each group of fixes) gave the same md5s. |
| 2 | `scripts/fork-regress.sh` | FIXED (2 engine bugs), 2 failures left that v30 has too | Devstral-24B: 8 pass, 1 fail (`fr-devstral2.out`). Mistral-Medium + EAGLE, speculation only: 5 pass, 0 fail (`fr-mm.out`). Qwen3.6-35B-A3B + MTP: CPU-MoE, tensor = layer, `-nckvl`, `-nckvc` pass; every `-sm tensor -nkvo` check aborts, on v30 too (`fr-q36moe.out`, `fr-q36moe2.out`). See 3.1, 3.2, 3.6. |
| 3a | Slot save / restore, Flash-Next | PASS | `v3-slots.py`, 5 scenarios (`v3-all.out`): np1 -> np1 no-spec, np1 -> np1 MTP, np1 -> np2 no-spec, np2 -> np1 MTP, np1 -> np4 unified MTP. Each: 7,467 tokens restored, follow-up processes 33-39 prompt tokens of 7.3k, a checkpoint of the file is restored, text on the restarted server = uninterrupted reference. |
| 3b | Server python unit tests (8 files) | PASS except tests that fail on pure upstream too | Final run on the final build: v31dev 177 passed / 10 failed, vup1204 164 passed / 10 failed, same setup, the same 10 tests fail on both. The first v31dev run had an 11th failure, a stale fork test, fixed. See 3.3. |
| 4a | Multi-slot unified KV, Flash-Next np2 / np4 at ub 1024 | PASS | `slotab.sh` concurrent prompts + n_cmpl=2 on both builds (`sa-all.out`, `sa-all2.out`); `p3-parallel.sh` (`p3-all.out`): np2 85.5-86.9 t/s summed (v30 83.8-84.3), np4 81.0-81.2 (v30 67.2-67.3), no hang. |
| 4b | Flash-Next np4 at ub 2048 (`fn-np4-unified.args`, and the production `:S` rung) | FAIL (VRAM) | Out of memory on v31dev, runs on v30. See 3.4. |
| 4c | `LLAMA_KQ_DERIVED_CHECK=1` | PASS | 0 mismatches: TurboFable :HQ:M np2 tensor (146 two-sequence ubatches), gemma-4-26B-A4B :S:SHQ np4 SWA (2, 3 and 4 sequences), TurboFable :XL single slot. Flash-Next prints no check line on either build (its target context does not use the derived mask). `sa-all3.out`, logs `/root/work-20261204/sa-*.log`. |
| 4d | n_cmpl > 1 on a unified SWA model | FIXED | gemma-4-26B-A4B :S:SHQ did not load on v31dev (3.5); after the fix n_cmpl=2 returns two completions, no HTTP 500. |
| 5 | Host KV offload | PASS for `-nckvc` on the two models tried; `-nckvl` only through perplexity | See 3.6. Low priority per the user; no further runs. |
| 6 | Vision, Flash-Next :XL:VISION | PASS | `v6-vision.py`: correct answer ("red square / yellow circle / blue rectangle"), second identical request processes 4 of 467 prompt tokens. `v3-slots.py ... img=`: save, restore on a restarted server, follow-up processes 199 tokens of 3.6k, text = reference (`v3-vis.out`). Same pattern on v30. Unit tests for the media fingerprint block pass. |
| 7 | Per-architecture smoke, 13 production rungs | 11 PASS, 1 FIXED (Mistral-Medium), 1 FAIL (Flash-Next :S, VRAM) | Section 4. |
| 8 | `test-backend-ops` both devices, `test-llama-archs` | PASS (known failure only) | After the last engine change: ROCm0 23,188 OK, ROCm1 23,188 OK, only `MUL_MAT(type_a=f16,...,n=2105344,k=32)` fails on each. test-llama-archs: all 602 passed. `t1-v31dev.out`, `v31val/t1-dev1.out`. |
| - | Flash-Next gate after the engine changes | PASS | `g1-val3.log`: no-spec md5 23406b06, 23.24 ms/step; MTP 14697af4 / 087ec544, 34.03 / 45.39 ms/step. |
| - | Router on the production presets | PASS | `v7-args.sh v31dev SINGLEGPU|DUALGPU` on a copy of `/opt/llamacpp-config`: 146 and 70 entries parsed, 17 rungs spawned. |

## 2. Fixes made (all in the worktree, built and synced to the rig)

| File | Change | Why |
|---|---|---|
| `ggml/src/ggml-backend-meta.cpp` (`handle_flash_attn_ext`) | Removed `GGML_ASSERT(tensor->src[8] == nullptr \|\| src_ss[8].axis == MIRRORED)`; comment lists the new slots. | Port mistake. In v30 `src[8]` was the sparse K/V list; in v31 the log-sum-exp of `-nckvc` is `src[8]`. The assert fired on every `-nckvc` attention under tensor split. |
| `ggml/src/ggml-backend-meta.cpp` (`GGML_OP_NONE`) | A view with `src[0]` of the same shape takes the split state of `src[0]`, not of `view_src`. | Upstream bug (vup1204 aborts the same way), hit by a fork feature. The scheduler's dependency node of a split input is a full view of the input; upstream a46709b68 gives it the split of the root tensor. With `-sm tensor -nkvo` the input is the reshaped `Kcur` view: `GGML_ASSERT(split_state.ne[j] % div == 0)` on the first decode. |
| `ggml/src/ggml-backend-meta.cpp` | One `[META] split ratio: ...` error line before that assert. | Diagnostic only, printed on the path that aborts. |
| `src/llama-graph.cpp` (`build_attn_inp_kq_derived`) | The KV-shared-layer bailout now needs `n_layer_kv_from_start < n_layer`. | Port mistake. gemma4 sets `n_layer_kv_from_start = n_layer` when `shared_kv_layers = 0` (the production gemma-4-26B file reports 0), so the derived mask was off for gemma-4. |
| `src/llama-kv-cache.cpp` (`init_rotation`) | When the KV buffer of a layer is a host buffer, the rotation matrix goes to the layer's device buffer type. | Upstream now stores the rotation matrices of a quantized KV next to the KV. With `-nkvo` they were host weights, so the scheduler ran the rotations and the attention on the CPU; under tensor split that aborted. |
| `tools/server/tests/unit/test_slot_save.py` | `test_restore_rejects_different_kv_type`: second server uses `-ctk f32` instead of `q8_0`. | Upstream now refuses a quantized K type whose block does not divide the head size (8 on the test model), so the server of the test did not start. |
| `scripts/fork-regress.sh` | `SKIP_TBO=1`, `SKIP_PPL=1`, `SPEC_TYPE=<type>`; new check "positional KV crossing, tensor, 1 seq" (`-b 512`). | No flag or env of the script had disappeared. The switches allow a second model without the 20-minute kernel pass and an MTP draft. The 4-sequence `-nckvc` tensor check fails on v30 too (3.6), the 1-sequence one tests what the server runs. |

Checks after the fixes: Flash-Next md5 and ms/step unchanged (three `g1-greedy.sh` runs), test-backend-ops and test-llama-archs as in the table.

## 3. Failures and findings

### 3.1 `-sm tensor -nkvo` aborted on the first decode (FIXED)

- Repro (before the fix): `bash q1-quick.sh v31dev nkvo /mnt/gguf/Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf -c 8192 -np 1 -sm tensor -nkvo -dev ROCm0,ROCm1` -> `ggml-backend-meta.cpp:1592: GGML_ASSERT(split_state.ne[j] % div == 0)`.
- v30: works (36.9 t/s). vup1204: same abort (`ggml-backend-meta.cpp:1240`).
- After the fix: md5 142deac7 as v30, 37.2 t/s.

### 3.2 `-sm tensor -nkvo` with a quantized KV aborted at warm-up; Mistral-Medium did not load (FIXED)

- Repro (before the fix): the production rung, `python3 v7-smoke.py v31dev v31val/v7-Mistral-Medium-3.5-128B.args Mistral-Medium-3.5-128B 0,1` -> `ggml-backend-meta.cpp:894: unsupported mul_mat split states: node=attn_out-0 ... src1=Meta(ROCm0,ROCm1)# (reshaped)#0 axis=MIRRORED`. Small repro: the Devstral command of 3.1 plus `-ctk q8_0 -ctv q8_0`.
- v30: works. vup1204: not comparable (it stops earlier, at 3.1).
- Measured: reserve splits 242 before, 82 after (Devstral); `LLAMA_ATTN_ROT_DISABLE=1` also made the rung load. After the fix Devstral gives the v30 text at 36.4 t/s (v30 36.3); on one GPU `-nkvo` q8_0 went from 28.0 to 31.9 t/s.
- Mistral-Medium after the fix: section 4.

### 3.3 Server unit tests

- Setup (both builds): `bash pt-run.sh v31dev vup1204`. Port 18080 (8080 belongs to another service on the rig), models downloaded beforehand into `v31val/hfcache` with `huggingface_hub` (the rig builds have no HTTPS), `pt_nopreload.py` skips the session fixture that loads every preset of the suite. Output `pytest-v31dev.out`, `pytest-vup1204.out`.
- Common failures (10, also on vup1204): 8 router tests that download or delete models (`test_router_download_*`, `test_router_delete_*`, `test_router_incomplete_sidecars`, `test_router_remote_preset`: no HTTPS), `test_completion_stream_with_openai_library_stops` (its server dies at load), `test_n_probs_post_backend_sampling` (0.2935 against 0.2828 +/- 0.01).
- Fork-only failure: `test_restore_rejects_different_kv_type`, a stale test (section 2); passes after the change (final full run, `pytest-v31dev.out`).
- Not run: the other test files of `tools/server/tests/unit` (not in the list).

### 3.4 Flash-Next: the target compute buffer grows with the slot count (OPEN, deploy blocker for `:S`)

- Measured (`C1_UNIFIED=1 [C1_UB=1024] bash c1-compute.sh <build> fn-xl-final.args "<np>"`, load only, `-lv 4`; np 2 / np 4 at ub 2048 also from `P3_LOAD_ONLY=1 bash p3-parallel.sh <build> fn "2 4"`):

| unified KV, ctx 262144 | v30 compute (Meta / host) | v31dev compute (Meta / host) | loaded VRAM per card v30 -> v31dev |
|---|---|---|---|
| ub 2048, np 1 | not measured | 2,799 / 360 MiB | - -> 30,377 |
| ub 2048, np 2 | 3,535 / 1,599 | 3,055 / 620 | 30,994 -> 30,694 |
| ub 2048, np 3 | not measured | 3,860 / 880 | - -> 31,562 |
| ub 2048, np 4 | 3,535 / 1,599 | 4,662 / 1,140 | 31,446 -> 32,426 |
| ub 1024, np 1 | 2,027 / 801 | 1,682 / 182 | 29,050 -> 29,051 |
| ub 1024, np 4 | 2,027 / 801 | 2,406 / 577 | 29,728 -> 29,959 |

- Consequence: `fn-np4-unified.args` (ub 2048) aborts on the first concurrent requests (`/root/work-20261204/sa-np4-v31dev-B.log`: `cudaMalloc failed: out of memory`, then `ROCm error: out of memory ... ggml_cuda_q8_1_reuse_get at mmvq.cu:1670`). The production rung `Qwen3.8-Flash-Next:S` (np 4, ub 2048, hot set 32.0g) loads at 32,608 MiB and dies on the 8k request (`v7-Qwen3.8-Flash-Next-S-v31dev.log`: `allocating 200.00 MiB ... out of memory`, `ROCm error: out of memory ... alloc at ggml-cuda.cu:644`). v30 runs both (peak 32,117 MiB on `:S`).
- This is an out-of-memory abort, not a HIP runtime fault.
- Not investigated further. Fact: `LLAMA_KQ_MASK_DERIVED=0` changes only the MTP draft context (934 -> 1,956 MiB), so the Flash-Next target context does not use the derived mask at any np on v31dev. Guess: the growth comes from the upstream per-sequence graph of this architecture that replaced the fork's own.
- At ub 1024 np 4 runs (item 4a), peak 30,494 MiB against 30,262 on v30.
- Not tested: the other np >= 3 Flash-Next rungs (`:S:VISION`, `:S:SHQ`, `:HQ:S`, `:VHQ:S`).

### 3.5 gemma-4: derived mask off, `gemma-4-26B-A4B:S:SHQ` did not load (FIXED)

- Repro (before the fix): `SA_N=4 bash scripts/fleet/slotab.sh v31val/v7-gemma-4-26B-A4B-S-SHQ.args 0 v30 v31dev` -> v31dev: `allocating 3570.19 MiB on device 0: cudaMalloc failed: out of memory`, `failed to allocate compute pp buffers` (`/root/work-20261204/sa-g26-v31dev-B.log`). v30: compute 1,122.6 MiB.
- After the fix: compute 1,146.65 MiB, 4 concurrent prompts and n_cmpl=2 answer, self-check 0 mismatches (`/root/work-20261204/sa-g26b-v31dev-B.log`).

### 3.6 Host KV offload (recorded, no further runs)

- `bash k9-hostkv.sh v31dev v30` (ctx 65536, `--n-cpu-kv-cells 49152`, the 32k prompt crosses at 16k). Logs `k9-v31dev.log`, `k9-v30.log` in the bench dir.

| | v31dev base | v31dev `-nckvc` | v30 base | v30 `-nckvc` |
|---|---|---|---|---|
| TurboFable :HQ (tensor, MTP), request 1 | md5 2456af36, 67.7 ms/step, pp 1,850 | 6a6019f5, 90.5 ms/step, pp 1,491 | 1efa1716, 63.4, pp 1,935 | 6a6019f5, 88.0, pp 1,508 |
| Qwen3.5-122B :XL no-spec | e19fd889, 23.0 ms/step, pp 2,037-2,118 | 975033fb, 32.0, pp 1,577-1,615 | 5c524565, 23.4, pp 2,009-2,059 | 5c52dce6, 35.5, pp 1,559-1,584 |

- The offloaded text differs from the non-offloaded one on both builds. The TurboFable offloaded text is the same on v30 and v31dev.
- `-nckvl` is ignored with a warning for hybrid memory (qwen35, qwen35moe, qwen4exp) on both builds; it was only exercised by the perplexity check on Devstral (drift 0.000%).
- Flash-Next refuses `-nckvc` on both builds (`n_cpu_kv_cells (-nckvc) is not supported for qwen4exp`), so `fn-m128k-h40-kv.args` loads on neither (`v31val/k9-fn-*.log`).
- Open, same on v30: `llama-perplexity ... -sm tensor --n-cpu-kv-cells 256` with 4 sequences per batch aborts in `handle_flash_attn_ext` (`unsupported split: Q=2 K=1 V=1`, `ppl-nckvc-*.log`); with `-b 512` (one sequence) it passes on both.
- Open, same on v30: Qwen3.6-35B-A3B with `-sm tensor -nkvo` aborts at `GGML_ASSERT(src_ss[5].axis == ...)` in the meta backend (`q1-q36nkvo-*.log`).

### 3.7 Smaller observations (not failures)

- With MTP + n-gram drafters, a request repeated on the same server after a restore gives another text than the first time (acceptance 148/210 against 137/185); the restore on a fresh server gives the reference. Same on v30 in the vision run. It is the primed n-gram state, already described in the recovery study.
- Flash-Next np2 unified, n_cmpl=2: the two completions are identical on v30 and differ on v31dev; both are valid texts. On TurboFable :HQ:M and gemma they differ on both builds.
- Vision, same image request twice at temperature 0: v31dev lists the three shapes in another order the second time, v30 repeats the same text.
- Dense qwen35 contexts reserve more on v31dev: TurboFable :XL one context 1,826 MiB + 322 host against 1,666 + 162; :HQ:M 2,275 + 643 against 1,955 + 323. Peak VRAM of these rungs is still at or below v30 (section 4).
- v30 itself: Qwen3.5-122B no-spec with `-nckvl 8` (ignored) gave md5 5c524565 then 91b50c2d on two requests of one load.

## 4. Per-architecture smoke (production rung flags from the router, `/v1/chat/completions`, temperature 0)

Command: `python3 v7-smoke.py <build> v31val/v7-<rung>.args <rung> <devices>`; output `v31val/v7-all.out`, table `python3 v7-table.py v31val/v7-all.out`, server logs `v31val/v7-<rung>-<build>.log`. One run each. Three requests: a short question, an ~8k-token prompt, a follow-up turn. Every answer read was on topic. The texts differ between builds, so decode t/s compares different token paths.

| Rung | v31dev | Follow-up prompt tokens processed (of ~7.3-8k) | 8k prefill t/s v30 -> v31dev | 8k decode t/s v30 -> v31dev | Peak VRAM per card v30 -> v31dev |
|---|---|---|---|---|---|
| Qwen3.8-27B-TurboFable:XL (1 GPU) | PASS | 30 | 1,198 -> 1,239 (+3.5%) | 39.6 -> 39.4 (-0.5%) | 30,430 -> 29,852 |
| Qwen3.6-35B-A3B:XL (1 GPU) | PASS | 29 | 3,671 -> 3,952 (+7.6%) | 90.5 -> 83.7 (**-7.5%**) | 30,306 -> 30,325 |
| GLM-4.7-Flash-30B-A3B:XL (1 GPU) | PASS | 18 | 3,093 -> 3,189 (+3.1%) | 72.7 -> 71.7 (-1.4%) | 31,520 -> 31,508 |
| Devstral-Small-2-24B:XL (1 GPU) | PASS | 18 | 1,390 -> 1,407 (+1.2%) | 33.5 -> 33.7 (+0.7%) | 31,463 -> 31,534 |
| gemma-4-31B:XL (1 GPU, MTP) | PASS | 185 | 863 -> 949 (+9.9%) | 46.4 -> 53.0 (+14.1%) | 29,959 -> 29,935 |
| Magistral-Small:XL (1 GPU) | PASS | 18 | 1,368 -> 1,385 (+1.2%) | 31.7 -> 31.6 (-0.2%) | 28,759 -> 28,855 |
| gemma-4-31B:HQ (tensor, MTP) | PASS | 25 | 1,462 -> 1,523 (+4.2%) | 44.1 -> 42.7 (-3.2%) | 32,172 -> 31,885 |
| Qwen3.8-27B-TurboFable:HQ (tensor, MTP) | PASS | 33 | 2,014 -> 1,989 (-1.2%) | 66.0 -> 66.5 (+0.8%) | 28,186 -> 28,149 |
| Qwen3.8-Flash-Next:S (np 4) | **FAIL**: out of memory on the 8k request (3.4) | - | - | - | 32,117 -> 32,608 |
| Qwen3.8-Flash-Next:M (np 2) | PASS | 139 | 1,722 -> 1,671 (-3.0%) | 105.8 -> 96.2 (**-9.1%**) | 31,665 -> 31,467 |
| Qwen3.5-122B-A10B:XL | PASS | 33 | 1,934 -> 1,892 (-2.1%) | 69.5 -> 69.3 (-0.2%) | 30,970 -> 30,669 |
| Mistral-Medium-3.5-128B (tensor, `-nkvo`, EAGLE) | FIXED (3.2), then PASS | 89 | 375 -> 376 | 14.4 -> 14.6 (+1.3%) | 32,148 / 32,177 -> 32,324 / 32,324 |
| Mistral-Small-4-119B-A6B:XL (tensor, EAGLE, MoE hybrid) | PASS | 41 | 249 -> 246 (-1.4%) | 25.8 -> 24.0 (**-6.8%**) | 31,800 -> 31,920 |

gemma-4-31B:HQ and Mistral-Medium rows of v31dev are from the re-run after the last fix (`v7-g31hq2.out`, `v7-mm2.out`); the other v31dev rows are from the run before the rotation-matrix fix and after the gemma fix. Those rungs keep their KV on the device, which the rotation fix does not change, but they were not re-run after it.

More than 5% slower on v31dev, to look at later:

- Qwen3.6-35B-A3B:XL decode on the 8k request, -7.5% (the follow-up was +3.9%, the short request +2.3%).
- Qwen3.8-Flash-Next:M decode on the 8k request, -9.1% (follow-up +3.7%).
- Mistral-Small-4:XL decode -6.8% on the 8k request, and 9.6 against 13.2 t/s on the short first request.
- TurboFable :HQ follow-up turn 49.5 against 63.7 t/s (230 tokens), and in the greedy run of 3.6 (ctx 65536, 32k prompt): 67.7 against 63.4 ms/step on request 1, 70.6 against 63.5 on request 2, prefill 1,850-1,901 against 1,935-1,944.
- Mistral-Medium peak VRAM +147 to +176 MiB per card: 300 MiB free on v31dev.

Load times of this table are not comparable: v31dev always ran first and paid the page-cache read.

Not in the table: no GGUF with "qwen4" in its name exists under `/mnt/gguf` (Flash-Next is the qwen4exp model and is covered); no deepseek2-family preset besides GLM-4.7-Flash.

## 5. Not run, and why

- Flash-Next rungs with np >= 3 other than `:S` (3.4), and every VISION rung other than Flash-Next :XL:VISION.
- Slot save / restore on architectures other than Flash-Next, beyond the tiny-model unit tests and the round trip of `fork-regress.sh` (Devstral, Mistral-Medium, Qwen3.6-35B).
- `-nckvl` on a real plain-KV server run (perplexity only), and anything more on host KV offload (scope change).
- A determinism soak after the fixes of section 2: the 22-load soak ran on the build before them; after them only the three two-request greedy runs.
- The long soak of the async-host-inputs patch (open item 1 of the recovery study): the patch is not in the build.
- Server unit test files outside the list of item 3.
- A second smoke run per rung: every perf number of section 4 is one run.

## 6. What a deploy needs to know

- The tree on the rig equals the worktree HEAD (`refs/synced/v31dev`) for everything outside `validation/`; it builds with 0 errors. Engine changes of this pass: the four of section 2, plus one diagnostic log line.
- Slot files are not compatible with v30 (state version, as in the port notes): every slot cache has to be re-primed.
- `Qwen3.8-Flash-Next:S` does not run as sized (3.4). Other np >= 3 Flash-Next rungs are untested and should be assumed to have less margin than on v30.
- `--slot-save-path` must exist: the router refuses to start on a missing directory.
- Open on v30 as well, so not new: `-nckvc` with several sequences per batch under tensor split, `-sm tensor -nkvo` on the qwen35 family.
- No HIP / ROCm runtime fault (segfault, hang, driver error, leak) was seen in any run. The two ROCm errors recorded are plain out-of-memory.
