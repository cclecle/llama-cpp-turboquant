#!/bin/bash
# c1-q35-cachetrade.sh [build, default v25] : Qwen3.5-122B :XL (q35-xl-vram.args, all KV in VRAM, 262k), hot experts
# traded for expert cache slots at equal VRAM: one slot = one expert in each of the 49 layers = 0.316 GiB over both
# cards, so 1 GiB of hot set ~ 3 slots: 40 GiB + 8 (the baseline), 38 + 14, 36 + 20, 34 + 27 (census hot sets).
# Placement is exact (one copy per expert, the cache holds copies of cold experts), so every arm must give the same
# md5 and ms/step compares exactly (ab.sh, greedy, 2 loads per arm). Then one load each of 40+8 and 34+27 with
# GGML_CUDA_MOE_CACHE_STATS (needs graphs off: not timed) for the hot / cache-hit / cold route split per layer.
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
b=${1:-v25}
H=/opt/llamacpp-config/DUALGPU/hot/Qwen3.5-122B-A10B
for c in 40:8 38:14 36:20 34:27; do
  g=${c%%:*}; s=${c#*:}; a=q35-xl-h${g}s${s}.args
  sed -e "s#$H-40g-census.txt#$H-${g}g-census.txt#" q35-xl-vram.args |
    awk -v s=$s 'p { $0 = s; p = 0 } /^--moe-cache-slots$/ { p = 1 } 1' > $a
  echo "### hot $g GiB + $s slots ($a: $(grep -c -- "-${g}g-census" $a) hot file, slots $(grep -A1 -- --moe-cache-slots $a | tail -1))"
  bash ab.sh $b $a X=0 2>&1 | grep -E 'md5|died'
done
for c in 40:8 34:27; do
  g=${c%%:*}; s=${c#*:}
  echo "### stats hot $g GiB + $s slots"
  AB_REPEAT=1 bash ab.sh $b q35-xl-h${g}s${s}.args "GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_MOE_CACHE_STATS=400" 2>&1 | grep -E 'md5|died' | head -1
  python3 - <<'PY'
import re
last = {}  # the last totals line per layer (first GPU)
for l in open('ab.log', errors='ignore'):
    m = re.search(r'moe cache: layer (\d+) on ROCm0.*hot ([0-9.]+)%, cache hits ([0-9.]+)%, cold ([0-9.]+)%; \d+ fills \(([0-9.]+)/step\)', l)
    if m:
        last[int(m.group(1))] = [float(x) for x in m.groups()[1:]]
if last:
    n = len(last); avg = [sum(v[i] for v in last.values()) / n for i in range(4)]
    print('  %d layers: routes hot %.1f%%, cache hits %.1f%%, cold %.1f%%; fills %.2f per layer-step' % (n, *avg))
PY
done
echo C1_DONE
