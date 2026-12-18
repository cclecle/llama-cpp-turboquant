# Rebase onto upstream 4fd791031 (2026-12-17): v35, deployed 2026-12-18

Branch `rebase/upstream-20261217`, tag `v35-2026-12-18`. Base: upstream 4fd791031, plus upstream #35028 (Mistral NemoChonk),
#34995 (jinja `in` with an array), #34927 (autoparser string tool arguments), #34436 (pixtral BF16 accumulation).
Production units run `/opt/llamacpp/llama-cpp-mine-v35` since 2026-12-18 08:54 UTC. Scripts: `validation/v31-scripts/v35-*`.
Logs on the rig: `/mnt/cache/bench/v31val`.

## Fixes made during the rebase
- mmvk, moe-tiered: a negative expert id (upstream skipped slots) is skipped (test-backend-ops MUL_MAT_ID aborted).
- Draft encoder width check only for drafts with target layers: the qwen4exp MTP and EAGLE-1 drafts did not load.
- Staged weight upload rewritten: two pinned buffers on two streams, no host callbacks, from 1 MiB. Upstream's version hung
  3 loads of 4 on a tensor split (HIP queue full of callbacks). Also fixes the 2026-12-08 production hang: v34 hangs in
  `ggml_backend_cuda_buffer_set_tensor` when Flash-Next :HQ:S loads with the Qwen4 files locked in RAM (2 hangs of 2), v35 loads it 11 / 11.
- No compute buffer sharing between a draft and its parent with a tensor split: the meta buffer keeps per-graph state, so each
  context made the other rebuild its graph at every step (Qwen4 :HQ:XXL with MTP 23 -> 36 ms/step). Single-card sharing stays (-1 GB VRAM).

## Results, v34 -> v35 (32k prompt, prompt cache on)
- Flash-Next :XL: no drafts 46.8-47.1 -> 47.4 t/s, prefill 1,422 -> 1,499; drafts pooled 85.3 -> 86.6 t/s (35.0 -> 33.7 ms/step).
- Qwen4 :XL:SHQ: drafts pooled 71.6 -> 76.8 t/s, VRAM -1 GB. Qwen4 :HQ:XXL: drafts pooled ~96 -> ~98 t/s.
- Multi-slot, wall time of a 4-request round: Flash-Next :S 144.7 -> 141.3 s, Qwen4 :S:SHQ ~92 -> ~89 s. The "summed decode"
  figure of par_bench drops (77 -> 70) only because prefill is faster; one request on the :S args decodes 81.0 -> 85.3 t/s.
- Loads: 30 / 30 Qwen4 :HQ:XXL, 10 / 10 Flash-Next :XL, 10 / 10 Qwen4 :XL:SHQ, all with identical greedy md5.
- v34 slot files restored by v35, 10 tool calls and an image on both VISION rungs: OK. All 153 + 71 presets parse.
- Tests: test-llama-archs 626 / 0, test-backend-ops 25,125 OK + the old MUL_MAT f16 n=2105344 failure (also on v34).

## Not taken from upstream 4fd791031..80ca635e1
- 0c4e8c850 k-pool reserve of a unified cache: the fork has its own sizing (with a partial pool per sequence); conflicts.
- 1c22f13f1 qwen35moe merged qkv_gate / beta_alpha: used only by GGUFs converted with the merge (our 122B UD-Q5_K_M is
  not), no gain with our files. Comes with the next rebase.
- The rest: other backends, CI, NVIDIA-only kernels, upstream MoE cache options, other models.

## FA tensor-split hint (2026-12-18): measured, removed
- `ggml_set_fa_tensor_parallel` never fired: it tested `model.n_devices() > 1` (one Meta device), and its reader in fattn.cu
  (RDNA takes the generic wider ncols2 under -sm tensor) was lost in the v31 rebase. So no release since v30 used it.
- Fixed both in a candidate tree (count from `get_split_state_ud.n_devices`), A/B v35 / v36 / v36 / v35 with
  `v36-fatp.sh` (ab.sh greedy, 32k prompt, 1,024 tokens). Only rungs with a GQA ratio that is not a power of two change
  (`gqa-census.py`): the 27B qwen35 family (6), Flash-Next and Mistral-Medium-3.5 (12).
  - 27B TurboFable :HQ: prefill 1,953 -> 1,928 t/s (-1.3%) without drafts, 1,905 -> 1,864 (-2.2%) with drafts;
    with drafts the text changes and acceptance drops (3.59 -> 3.45 tok/step), decode 58.5 -> 56.1 t/s.
  - Flash-Next :XL: neutral, md5 identical with and without drafts (ms/step within 0.3%).
  - Mistral-Medium-3.5-128B: prefill +1.5%, decode identical; with drafts 337.4 -> 341.4 ms/step (+1.2%).
- The 2026-09-14 gain (+6% prefill on 27B) predates the verify band and the sparse paths. Not a win today: the hint
  (ggml.h / ggml.c / llama-context.cpp) is removed, no behaviour change.

## Open
- The 4-7 min Flash-Next :HQ:S loads exist only in v35-locked.sh, which keeps the Qwen4 files locked on purpose. In
  production the proxy releases the single-GPU lock before an exclusive load. Unverified: on 2026-12-08 the pre-unload KV
  save timed out (120 s) and the lock seemed still held; check that the proxy drops it after such a timeout.
