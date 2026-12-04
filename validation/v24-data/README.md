# v24 :XL campaign bench inputs (2026-10-10/11)

Copies of what the runners in `validation/v24-scripts/` (and v19/v20 ones) read from the rig's bench directory
`/mnt/gguf/r9v/bench`, so they survive a wiped box. Restore with
`pscp -r args/*.args census/*.txt prompt-32k.txt root@<rig>:/mnt/gguf/r9v/bench/`.

- `args/`: llama-server argument files, one token per line (`mapfile -t A < file`). The :XL references:
  `q35-xl-vram.args` (Qwen3.5-122B :XL, all KV in VRAM, 40 GiB census hot set + 8 slots) and `fn-xl-final.args`
  (Flash-Next :XL as in the preset: ub 2048, 32.0 GiB census hot set + 48 slots, chat template). Names with a `-pollN`,
  `-hNNsMM`, `-ubNNNN` suffix are the variants the A/B runners generated.
- `census/`: decode route censuses (`llama-server --moe-census`, two request sets A and B each, AB = merged), the
  input of `scripts/fleet/moe_hotset.py --counts`. `census-*` = Qwen3.5-122B, `census-fn-*` = Flash-Next. The hot sets
  built from them live in the config store (`/opt/llamacpp-config/DUALGPU/hot/`, its own git repo).
- `prompt-32k.txt`: the 32k-token bench prompt (`validation/v19-scripts/mkprompt.sh` makes it).
- `k1-table.txt`: the per-step kernel lists of both :XL profiles side by side (`k1-kernels.sh`).
