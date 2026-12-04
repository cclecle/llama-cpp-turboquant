#!/bin/bash
# h2-hosttiming.sh <tag> <build> [build ...] : LLAMA_HOST_TIMING=1 on the greedy ab.sh run (2 requests per load) of each build, Flash-Next :XL with MTP (H2_ARGS: another args file); the server log of each build is kept as h2-<tag>-<build>.log and its host timing lines are printed. One GPU job at a time; production must already be stopped.
cd /mnt/gguf/r9v/bench
tag=$1; shift
for b in "$@"; do
  pgrep -a llama-server && { echo "a llama-server is running"; exit 1; }
  echo "### $b"
  AB_NOREV=1 bash ab.sh $b ${H2_ARGS:-fn-xl-final.args} LLAMA_HOST_TIMING=1 2>&1 | grep -v AB_DONE
  cp ab.log h2-$tag-$b.log
  grep -a -i 'host timing\|host_timing' h2-$tag-$b.log | tail -12
done > h2-$tag.out 2>&1
echo H2_DONE >> h2-$tag.out
