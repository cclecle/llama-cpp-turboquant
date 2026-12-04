#!/bin/bash
# p2-poll.sh [build, default v25] [122B args, default q35-xl-vram.args] [Flash-Next args, default fn-xl-h34c.args] :
# --poll 100 (the CPU threads busy-wait for work) against the default 50, on each :XL profile. Timing only (the math is
# the same): ab.sh greedy, A B B A, the md5 must match and ms/step compares exactly. Flash-Next runs a CPU op every
# step (per_layer_token_embd=CPU), the 122B none. Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
b=${1:-v25}
for a in ${2:-q35-xl-vram.args} ${3:-fn-xl-h34c.args}; do
  awk 'p { p = 0; next } /^--poll$/ { p = 1; next } 1' $a > ${a%.args}-poll50.args
  { cat ${a%.args}-poll50.args; printf -- '--poll\n100\n'; } > ${a%.args}-poll100.args
  echo "### $a: poll 50 (default) vs 100"
  bash ab.sh $b $a ARGS=${a%.args}-poll50.args ARGS=${a%.args}-poll100.args 2>&1 | grep -E 'md5|died'
done
echo P2_DONE
