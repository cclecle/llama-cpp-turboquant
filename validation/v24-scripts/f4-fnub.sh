#!/bin/bash
# f4-fnub.sh [build, default v25] [hot GiB file, default the 30.6 GiB uniform set] [ub list, default 1408 2048 3072 4096] :
# Flash-Next :XL (fn-xl-h34c.args, 262k) prefill and VRAM per ubatch, with a hot set small enough for every ub to fit:
# ab.sh per ub (the greedy 32k request, 2 loads), prefill t/s and MiB per card after the request. The VRAM growth from
# ub 1408 tells how much hot set each ub costs (the v25 indexer works in query groups of 256, so it no longer grows
# with ub). Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
b=${1:-v25}; hot=${2:-/opt/llamacpp-config/DUALGPU/hot/Qwen3.8-Flash-Next-30.6g-uniform.txt}
for ub in ${3:-1408 2048 3072 4096}; do
  a=fn-xl-ub$ub.args
  awk -v ub=$ub -v hot=$hot 'p == 1 { $0 = ub } p == 2 { $0 = hot } { p = 0 } /^--ubatch-size$/ { p = 1 } /^--moe-hot-experts$/ { p = 2 } 1' \
    fn-xl-h34c.args > $a
  echo "### ub $ub ($a: ub $(grep -A1 -- --ubatch-size $a | tail -1), hot $(grep -A1 -- --moe-hot-experts $a | tail -1 | xargs basename))"
  bash ab.sh $b $a X=0 2>&1 | grep -E 'md5|died'
done
echo F4_DONE
