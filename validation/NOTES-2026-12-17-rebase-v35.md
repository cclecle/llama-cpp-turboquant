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
- 1c22f13f1 qwen35moe merged qkv_gate / beta_alpha: changes the 122B tensor layout used by its hot sets; needs its own test.
- The rest: other backends, CI, NVIDIA-only kernels, upstream MoE cache options, other models.

## Open
- `ggml_set_fa_tensor_parallel` (llama-context.cpp) tests `model.n_devices() > 1`, but a tensor split model has one Meta device:
  the HIP FA chooser never sees the split (also in v34). Fixing it changes kernel choices: measure first.
- Flash-Next :HQ:S loads take 4-7 min while the Qwen4 files are locked (page cache too small, weights read from disk).
