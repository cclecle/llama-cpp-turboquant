#!/bin/bash
# u2-probe.sh <build> <fork args> <tag> <override-tensor or -> <N:MIB> ... : which upstream-master expert placements fit
# at the profile's own 262k context: per point an args file (u1-mkargs.sh: --n-cpu-moe N, --moe-cache-mib MIB), one load,
# the greedy 32k request (ab.sh AB_NOREV=1 AB_REPEAT=1): prefill, decode, MiB per card. Give the points from the
# smallest VRAM up: ab.sh stops at the first server that dies (out of memory). Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
b=$1; in=$2; tag=$3; ot=$4; shift 4
arms=()
for pt in "$@"; do
  n=${pt%%:*}; mib=${pt#*:}; a=u-$tag-n$n-c$mib.args
  bash u1-mkargs.sh $in $a $n $mib "$( [ "$ot" != - ] && echo "$ot" )"
  arms+=("ARGS=$a")
done
AB_NOREV=1 AB_REPEAT=1 bash ab.sh $b $in "${arms[@]}" 2>&1 | grep -E 'md5|died|error|unknown|invalid' | head -20
tail -3 ab.log | cut -c1-200
echo U2_DONE
