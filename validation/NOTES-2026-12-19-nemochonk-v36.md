# NemoChonk-Nano-95B-A7B bring-up, dev tree v36 (2026-12-18 / 19)

Not deployed, not pushed. Rig tree `/opt/llamacpp/llama-cpp-mine-v36` = branch `rebase/upstream-20261217` at the commit of
this file. Production units still point at v35 and were stopped for the whole work.

## The model
- 40 layers: 32 delta-product (GDP) recurrent layers (24 groups, 3 Householder steps) + 8 attention layers with ONE K/V
  head (16 Q heads) and an indexer (top-k 2048). 28 MoE layers, 512 experts (10 used), MXFP4, 44.6 GiB. 3 hyper-connection
  streams. Non-expert weights BF16: 9.4 GB read per token (Flash-Next: 6.3 GB), so decode is bandwidth bound.
- Files: main GGUF (2 shards, 58 GB), `mtp-...-Q8_0.gguf` (draft block), `mmproj-BF16-...gguf` (pixtral). Weights are used
  as shipped: no requantization.

## Fixes and features (oldest first)
- rocBLAS 7.2 SGEMM returns wrong results for very many columns with a tiny k (m = 1 / 5, k = 3, n >= 600,000): garbage
  above 2,048 tokens at ubatch >= 256, also on pure upstream. Split over columns (2^18). New: `GGML_CUDA_DISABLE_OPS`.
- MTP draft: null indexer cache (a qwen4exp rule applied to every arch); tensor split of a draft GGUF (its block maps to
  the last attention layer with experts, caches mirrored).
- Flash attention sizing under tensor split: the size came from the global Q head count, a device runs its share, the
  WMMA band kernel then wrote its F16 K/V copies past the buffer on 2-8 token batches. Sized for every share; no band on
  one quantized K/V head. This was also the "illegal memory access" seen with the expert cache.
- Meta: read of a tensor of partial sums; split dim hint for VIEW / RESHAPE / CONT (`ggml_set_split_dim_hint`).
- Tensor split rules for the arch. Attention: K/V cache and K/V weights mirrored (one head), Q and output split. GDP
  layers split by groups (2 groups per unit, 128-channel conv kernel), caches included: -1.9 GB per card and 22.2 -> 19.4
  ms/step. `LLAMA_NEMOCHONK_GDP_SPLIT=0` mirrors them again.
- Upstream PR #35025 (open) cherry-picked: recurrent replay for the GDP layers, so a rejected draft no longer restores a
  checkpoint (MTP depth 3: 32 -> 65 t/s). Replay caches mirrored / split like the rest. `LLAMA_RS_ROLLBACK=0` turns it off.
- Hyper-connection ops: a tiny-weight matmul kernel (weight at most 8 x 8, >= 1,024 columns) instead of the GEMM library,
  and the write (two matmuls + add) fused in one kernel (`GGML_CUDA_HC_FUSE` bit 3). Base 19.14 -> 18.52 ms/step, prefill
  1,950 -> 2,590 t/s. The text changes (other rounding order than rocBLAS).

## The 262k rung (candidate, `v31val/q-rung.args`)
Tensor split, c 262144, ub 512, q8_0 KV, experts in `ROCm0_TIERED` with hot set `hot-nc-43.4g.txt` (99.7% of the census
routes, no cache slots), MTP `--spec-draft-n-max 2 --draft-p-min 0 --spec-draft-ubatch-size 128`, mmproj on the CPU
(`--no-mmproj-offload`), `--mtmd-checkpoints`.

| | no drafts (all experts in VRAM) | rung (MTP depth 2) |
|---|---|---|
| decode, 32k prompt greedy | 54.0 t/s, 18.5 ms/step | 81.2 t/s, 26.3 ms/step, 2.13 tok/step |
| prefill, 32k prompt | 2,530 - 2,650 t/s | 2,180 - 2,280 t/s |
| VRAM per card | 30.0 GB | 31.45 GB peak (1.17 GB free) |

- Draft grid, 6-prompt basket, both passes pooled: depth 2 = 77.6 t/s (code 82.7, general 73.1), depth 3 = 72.4,
  depth 4 = 65.6. Any p-min > 0 loses (42-46 t/s, measured before the GDP split).
- `nc-quick.py`: passphrase found at 243,342 prompt tokens (prefill 1,180 t/s on average, decode 60 t/s), tool calls
  10 / 10, image answer correct (CPU vision, 145 t/s prompt).
- `nc-soak.py` (chat turns on the prompt cache, 32k prompts, tool calls, images, slot save / restore): 20 minutes, 211
  requests, 0 failed; again 10 minutes on the final build, 115 requests, 0 failed. Peak VRAM 31,463 MiB.

## Where a decode step goes (per card, no drafts)
BF16 matvec 9.1 ms (isolated kernel 600-630 GB/s = bandwidth), cross-card reductions 2.1 ms (100 per step), about 1,700
other small kernels. A draft step adds the 3-token verify (+3 ms) and 3 draft passes (+3 ms).

## Tests
- `test-llama-archs -a nemochonk`: OK on ROCm0, ROCm1, CPU, Meta (4-group test model, draft rollback at depth 2 and 4).
- `test-moe-tiered`: 126 / 126 on one card and under Meta (`TIERED_META`, NMSE 1e-4).
- `test-backend-ops -o MUL_MAT`: 3,021 / 3,022, the failure is the old f16 n = 2,105,344 case (also on v34 / v35).

## Other models, v35 -> v36 (`v35-ab.sh v36 v35`, `v36-fatp.sh v36 v35`: greedy, 32k prompt, 1,024 tokens)
The greedy text md5 is identical on v36 in every arm below.
- Flash-Next :XL: no drafts 21.0-21.4 -> 21.0-21.1 ms/step; drafts 34.2-35.2 -> 34.4-35.9 ms/step (arms overlap).
- Qwen4 :XL:SHQ (one card): no drafts 16.6 ms/step both; drafts 31.8-32.2 / 34.1-34.5 -> 31.7 / 34.0 ms/step.
- Qwen4 :HQ:XXL: no drafts 14.2 ms/step both; drafts 22.5 / 23.6 -> 22.3 / 23.3 ms/step.
- 27B TurboFable :HQ: no drafts 32.5 ms/step both, prefill 1,953-1,976 -> 1,970-1,977; drafts 61.2-61.7 -> 60.9-61.2 ms/step.
- Mistral-Medium-3.5-128B: no drafts 211.7 ms/step both. With drafts: not run (stopped by the user).
- Full `test-backend-ops` on ROCm0: only the old MUL_MAT f16 n = 2,105,344 failure. `test-llama-archs`: 618 run, 1 failed
  (mistral4 under Meta, NMSE 1.06e-4): seed noise, seeds 1-6 give the same 3.5e-5 .. 9.5e-5 on v35 and v36.

## Deployed rungs (2026-12-19, `/opt/llamacpp-config` 530fdcb, `DUALGPU/NemoChonk-Nano-95B-A7B.ini`)
All three: c 262144, hot set 43.4 GiB (99.7% of held-out routes), MTP depth 2, mmproj on the CPU, exclusive in the proxy.
The multi-slot rungs use a unified K/V. `nc-slots.sh`: 2 rounds, every slot busy on a 32k prompt, 1,024 tokens each.

| rung | slots | peak VRAM / card (of 32,624 MiB) | summed decode | per request |
|---|---|---|---|---|
| :XL:VISION | 1 | 31,450 | 81 t/s | 81 |
| :M:VISION | 2 | 31,424 | 80-82 t/s | 50 + 31 |
| :S:VISION | 4 | 31,557 | 68 t/s | 9-28, a round takes 119-139 s |

- First multi-slot values (c 242144 / hot 42g, c 222144 / hot 41g) peaked at 30,495 / 29,918 MiB: too cautious.
- Not tested: a full 262k pool on the multi-slot rungs (on :XL a 243k prompt adds about 60 MiB over a 32k one).
- llamacpp-ha 0.266.0: a family with only vision rungs serves text on them (the family name gave a 404 before).

## Open
- Deferred catch-up of the draft context (one draft decode less per step, about 1 ms): touches the server checkpoint paths.
- Fusing the small GDP kernels around the delta-product kernel (about 15 per layer).
- 1M context rung and a position-split K/V cache: later.
- rocBLAS bug report; the f16 many-columns GEMM path is not split.
