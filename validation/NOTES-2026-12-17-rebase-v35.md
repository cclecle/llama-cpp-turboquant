# Rebase onto upstream 4fd791031 (2026-12-17): state and what to test

Branch `rebase/upstream-20261217`, from v34 + tooling (`rebase/upstream-20261204`, 429dce891). 435 upstream commits,
27 files with conflicts. Prepared locally: full HIP build with the rig's ROCm 7.2.4 compiler in a container (0 errors),
unit tests and test-llama-archs on the CPU (162 / 162). NOTHING RUN ON A GPU YET: no speed, VRAM or output check.

## Taken from upstream, ours dropped
- SIGMOID -> SCALE -> DSV4_HC_POST fusion (ours kept only its allocation dependency); conversion of the listed K/V rows only.
- The v33 / v34 cherry-picks, now part of the base. Chat media handling (tokenize_chat_prompt).

## Both kept, to compare on the rig
- q8_1 copies: upstream's graph scratch for RMS_NORM*w first, else our reuse cache (hc_pre, SiLU, GLU, norm).
- qwen4exp attention: upstream passes K/V row lists (ggml_flash_attn_ext_rows). Our RDNA4 sparse kernels need the mask and
  do not run then. `LLAMA_KV_ROWS_DISABLE=1` goes back to the mask path. MOST IMPORTANT SPEED CHECK (Qwen4, Flash-Next:
  decode, verify batches, prefill at 8k / 34k / 100k / 200k of fill).
- Weight uploads: ours up to 4 MiB, upstream's staged upload from 128 MiB (the 2026-12-08 hang); between the two the copy
  still goes straight to hipMemcpyAsync.
- Plan cache (GGML_GALLOCR_PLAN_CACHE) with upstream's compute buffers shared by the target and draft contexts: check that
  the decode loop does not re-plan (GGML_SCHED_TIMING=1), and the VRAM it frees.
- mm_ids_helper with 8 warps: ported to the skipped slots (id -1) and the new tile layout (GGML_CUDA_MMID_WAVES=0 to compare).
- GDN conv state / prologue fusions (upstream) with our GDN kernel; our small hc fusions (GGML_CUDA_HC_FUSE).

## Fixed on the way (older fork bugs)
- llama_model::dev_layer for a model without loaded tensors (test-kv-cache aborted); argument order of --spec-draft-kv-offload.

## Tests still to run, in order
1. test-backend-ops on both GPUs (MUL_MAT_ID, FLASH_ATTN_EXT, MUL_MAT, GATED_DELTA_NET, SSM_CONV, DSV4_HC_*), test-llama-archs with Meta.
2. Flash-Next :XL and Qwen4 :XL:SHQ / :HQ:XXL against v34: no drafts, drafts (pooled), VRAM, determinism.
3. Slot files: a v34 file restored by this build (STATE_SEQ), c1-ckpt.py, vision, tool calls.
4. The 2026-12-08 situation: Flash-Next :HQ:S load with the Qwen4 files locked in RAM.
