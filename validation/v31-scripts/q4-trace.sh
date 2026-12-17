#!/bin/bash
# q4-trace.sh <build> <name>... : kernel trace (dp2.sh: 32k prompt, 512 tokens, greedy) of the Qwen4 profiling arg files
# v31val/q4-<name>.args (q4args.py), then the side-by-side tables: kernels per decode step (k1), passes (k2), idle gaps (k4),
# prefill kernels (k12). Output v31val/q4-trace-{k1,k2,k4,k12}.txt. One GPU job at a time; production must be stopped.
cd /mnt/cache/bench
b=$1; shift
cols=()
for n in "$@"; do
  pgrep -a llama-server && { echo "a llama-server is running"; exit 1; }
  a=v31val/q4-$n.args
  ctx=$(grep -A1 -- '--ctx-size' $a | tail -1)
  echo "### $n"
  DP_CTX=$ctx DP_ARGS=$a DP_PROMPT=prompt-32k.txt DP_TOKENS=512 DP_TAG=-q4-$n DP_REPEAT=1 bash dp2.sh $b 2>&1 | grep -E 'timings|died|timeout'
  cols+=("$n=prof-decode-$b-q4-$n")
done
python3 k1_kernels.py "${cols[@]}" > v31val/q4-trace-k1.txt 2>&1
python3 k2_passes.py "${cols[@]}" > v31val/q4-trace-k2.txt 2>&1
python3 k4_gaps.py "${cols[@]}" > v31val/q4-trace-k4.txt 2>&1
python3 k12_prefill.py "${cols[@]}" > v31val/q4-trace-k12.txt 2>&1
echo Q4TRACE_DONE
