#!/bin/bash
# f5-fnub-pooled.sh [build, default v25] : Flash-Next :XL, a larger ubatch paid for with hot set at equal VRAM, against
# the :XL preset (fn-xl-h34c.args: ub 1408, 34.3 GiB census hot set, 31,472 MiB/card after a 32k request). f4-fnub.sh
# measured the ub cost per card: 2048 +1,181 MiB, 3072 +3,073 MiB (4096 does not load), so ub 2048 gets a 32.0 GiB hot
# set and 3072 a 28.3 GiB one (greedy, from the same census as 34.3: census-fn-AB.txt). The text changes with ub, so
# p1-pooled.sh (sampled, client-like, A B B A, pooled decode and prefill).
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
b=${1:-v25}
M=/mnt/gguf/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf
for c in 2048:32.0 3072:28.3; do
  ub=${c%%:*}; g=${c#*:}; hot=/mnt/gguf/r9v/bench/hot-fn-${g}g-census-AB.txt; a=fn-xl-ub$ub-h$g.args
  /root/venv/bin/python3 /opt/llamacpp/llama-cpp-mine-$b/scripts/fleet/moe_hotset.py --model $M --counts census-fn-AB.txt \
    --budget-gib $g --policy greedy -o $hot 2>&1 | tail -1
  awk -v ub=$ub -v hot=$hot 'p == 1 { $0 = ub } p == 2 { $0 = hot } { p = 0 } /^--ubatch-size$/ { p = 1 } /^--moe-hot-experts$/ { p = 2 } 1' \
    fn-xl-h34c.args > $a
  echo "### ub $ub + hot $g GiB ($a) vs ub 1408 + hot 34.3 GiB (fn-xl-h34c.args)"
  P1_ARGS_B=$a bash p1-pooled.sh $b fn-xl-h34c.args ub$ub X=0 X=0 2>&1 | grep -E 'arm|died|memory'
done
echo F5_DONE
