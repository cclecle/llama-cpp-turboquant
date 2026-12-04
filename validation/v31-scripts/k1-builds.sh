#!/bin/bash
# k1-builds.sh <args file> <tag> <build> [build ...] : the kernel list per decode step of several builds on one args file at its own context (the 32k prompt, K1_TOKENS tokens, default 512, greedy), side by side (k1_kernels.py). Kernel trace only; K1_HIP=1 adds the host HIP call trace. K1_REPEAT=n: n requests per load, the last one is analysed (dp2.sh). One GPU job at a time; production must already be stopped.
cd /mnt/gguf/r9v/bench
args=$1; tag=$2; shift 2
ctx=$(grep -A1 -- '--ctx-size' $args | tail -1)
cols=()
for b in "$@"; do
  pgrep -a llama-server && { echo "a llama-server is running"; exit 1; }
  DP_CTX=$ctx DP_ARGS=$args DP_PROMPT=prompt-32k.txt DP_TOKENS=${K1_TOKENS:-512} DP_TAG=-k1-$tag DP_HIP=${K1_HIP:-} DP_REPEAT=${K1_REPEAT:-1} \
    bash dp2.sh $b 2>&1 | grep -E 'timings|died|timeout'
  cols+=("$b=prof-decode-$b-k1-$tag")
done
python3 k1_kernels.py "${cols[@]}" > k1-$tag.txt
head -3 k1-$tag.txt
echo K1_DONE
