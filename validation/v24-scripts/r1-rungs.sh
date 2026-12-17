#!/bin/bash
# r1-rungs.sh <build> <:XL args> <tag> <name:ctx:np[:hot file]> ... : the VRAM of the smaller rungs derived from an :XL
# profile (same engine settings, only --ctx-size / --parallel and optionally the hot set change): per rung an args file
# r1-<tag>-<name>.args, one load, the greedy 32k request in one slot (ab.sh AB_NOREV=1 AB_REPEAT=1): prefill, decode,
# MiB per card. The :XL keeps ~1.1-1.4 GiB free per card; a rung that uses more than its :XL pays with hot set
# (Qwen3.5-122B 0.316 GiB per 1-expert-per-layer slot, Flash-Next 0.108). Give the rungs from the smallest VRAM up:
# ab.sh stops at the first server that dies. Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
b=$1; in=$2; tag=$3; shift 3
arms=()
for r in "$@"; do
  IFS=: read -r name ctx np hot <<< "$r"
  a=r1-$tag-$name.args
  awk -v ctx=$ctx -v np=$np -v hot="$hot" \
      'p == 1 { $0 = ctx } p == 2 { $0 = np } p == 3 && hot != "" { $0 = hot } { p = 0 }
       /^--ctx-size$/ { p = 1 } /^--parallel$/ { p = 2 } /^--moe-hot-experts$/ { p = 3 } 1' $in > $a
  echo "$name: ctx $(grep -A1 -- --ctx-size $a | tail -1), np $(grep -A1 -- --parallel $a | tail -1), hot $(grep -A1 -- --moe-hot-experts $a | tail -1 | xargs basename)"
  arms+=("ARGS=$a")
done
AB_NOREV=1 AB_REPEAT=1 bash ab.sh $b $in "${arms[@]}" 2>&1 | grep -E 'md5|died'
echo R1_DONE
