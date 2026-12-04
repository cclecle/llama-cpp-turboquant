#!/bin/bash
# g1-greedy.sh <tag> <build> [build ...] : the greedy ab.sh run (32k prompt, 1,024 tokens, 2 requests per load) of each build on Flash-Next :XL, first without speculation then with MTP; output in g1-<tag>.log. G1_ARGS: other args files (space separated). One GPU job at a time; production must already be stopped.
cd /mnt/gguf/r9v/bench
tag=$1; shift
for a in ${G1_ARGS:-fn-xl-final-nospec.args fn-xl-final.args}; do
  for b in "$@"; do
    pgrep -a llama-server && { echo "a llama-server is running"; exit 1; }
    echo "### $b $a"
    AB_NOREV=1 bash ab.sh $b $a X=0 2>&1 | grep -v AB_DONE
  done
done > g1-$tag.log 2>&1
echo G1_DONE >> g1-$tag.log
