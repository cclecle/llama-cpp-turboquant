#!/bin/bash
# g2-determinism.sh <tag> <build> [loads, default 4] : the greedy MTP ab.sh run (2 requests per load) repeated over several loads of one build; the md5 of each request must be the same on every load. G2_ARGS: another args file. G2_STRESS=n: n busy loops on the server's first cores during each load, to move the host timing (a race shows more often). Output in g2-<tag>.log, the distinct (request, md5) pairs at the end. One GPU job at a time; production must already be stopped.
cd /mnt/gguf/r9v/bench
tag=$1; b=$2; n=${3:-4}
for i in $(seq 1 $n); do
  pgrep -a llama-server && { echo "a llama-server is running"; exit 1; }
  pids=()
  for s in $(seq 1 ${G2_STRESS:-0}); do
    taskset -c $((s - 1)) timeout 400 sh -c 'while :; do :; done' &
    pids+=($!)
  done
  AB_NOREV=1 bash ab.sh $b ${G2_ARGS:-fn-xl-final.args} X=0 2>&1 | grep -v AB_DONE | awk '{print "req" NR, $0}'
  for p in "${pids[@]}"; do kill $p 2>/dev/null; done
  wait 2>/dev/null
done > g2-$tag.log 2>&1
grep -o '^req[0-9]* .*md5 [0-9a-f]*' g2-$tag.log | awk '{print $1, $NF}' | sort | uniq -c >> g2-$tag.log
echo G2_DONE >> g2-$tag.log
