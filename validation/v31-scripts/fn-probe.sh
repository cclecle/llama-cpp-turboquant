#!/bin/bash
# fn-probe.sh <build> <rung id>... : peak VRAM of Flash-Next rungs under a real request (the 32k prompt, 1,024 tokens,
# one request per load), with the rung's production args (v7-args.sh on a copy of /opt/llamacpp-config).
# Prints one line per rung: prefill, decode, peak per card, free MiB on the fuller card. One GPU job at a time.
cd /mnt/cache/bench
b=$1; shift
bash v7-args.sh $b DUALGPU "$@" > /dev/null 2>&1
for id in "$@"; do
  a=v31val/v7-$(echo "$id" | tr : -).args
  r=$(AB_NOREV=1 AB_REPEAT=1 bash ab.sh $b $a X=0 2>&1 | grep -v AB_DONE | tail -1)
  err=$(grep -aE 'out of memory|GGML_ASSERT' ab.log | head -1 | cut -c1-120)
  echo "$id | $(echo "$r" | sed 's/^X=0 *//') | free $(echo "$r" | awk '{n=split($0,x," "); a=x[n-2]; b=x[n-1]; m=(a>b)?a:b; print 32624-m}') $err"
done
