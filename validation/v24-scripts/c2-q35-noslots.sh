#!/bin/bash
# c2-q35-noslots.sh [build, default v25] : Qwen3.5-122B :XL, the 8 cache slots (2.5 GiB) given back to the hot set:
# 42 GiB census hot set + 0 slots, equal VRAM to 40 GiB + 8 (q35-xl-vram.args, measured by c1: 49.75-50.00 ms/step,
# prefill 1,820-1,841, md5 b26f202c), 2 loads (ab.sh greedy: placement is exact, the md5 must match). Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
H=/opt/llamacpp-config/DUALGPU/hot/Qwen3.5-122B-A10B
sed -e "s#$H-40g-census.txt#$H-42g-census.txt#" q35-xl-vram.args |
  awk 'p { $0 = 0; p = 0 } /^--moe-cache-slots$/ { p = 1 } 1' > q35-xl-h42s0.args
echo "### 42 GiB + 0 (q35-xl-h42s0.args: $(grep -c -- -42g-census q35-xl-h42s0.args) hot file, slots $(grep -A1 -- --moe-cache-slots q35-xl-h42s0.args | tail -1))"
bash ab.sh ${1:-v25} q35-xl-h42s0.args X=0 2>&1 | grep -E 'md5|died'
echo C2_DONE
