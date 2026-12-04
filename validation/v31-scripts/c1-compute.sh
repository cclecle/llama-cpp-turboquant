#!/bin/bash
# c1-compute.sh <build> <args file> "<np list>" [env ...] : load-only probe of the buffer sizes of one args file per
# --parallel value and per environment setting (X=0 for none): KV / RS / compute buffer lines of a -lv 4 load and the
# loaded VRAM per card. C1_UNIFIED=1: --kv-unified instead of the file's setting. C1_UB=n: ubatch and batch size.
# One GPU job at a time; production must be stopped.
cd /mnt/gguf/r9v/bench
b=$1; args=$2; nps=$3; shift 3
B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin
for np in $nps; do
  for e in "${@:-X=0}"; do
    pgrep -x llama-server > /dev/null && { echo "a llama-server is running"; exit 1; }
    python3 - $args v31val/c1.args $np "${C1_UNIFIED:-0}" "${C1_UB:-}" <<'PY'
import sys
src, out, np, uni, ub = sys.argv[1:6]
a = [x for x in open(src).read().split('\n') if x.strip()]
a[a.index('--parallel') + 1] = np
if uni == '1':
    a = ['--kv-unified' if x == '--no-kv-unified' else x for x in a]
if ub:
    a[a.index('--ubatch-size') + 1] = ub
    a[a.index('--batch-size') + 1] = ub
open(out, 'w').write('\n'.join(a) + '\n')
PY
    mapfile -t A < v31val/c1.args
    env $e HIP_VISIBLE_DEVICES=0,1 setsid $B/llama-server "${A[@]}" -lv 4 --host 127.0.0.1 --port 8090 > v31val/c1.log 2>&1 &
    S=$!
    until curl -sf -o /dev/null http://127.0.0.1:8090/health; do kill -0 $S 2>/dev/null || break; sleep 2; done
    sleep 2
    echo "### $b np $np $e: $(kill -0 $S 2>/dev/null && echo loaded || echo DIED) VRAM $(( $(cat /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used) >> 20 )) / $(( $(cat /sys/bus/pci/devices/0000:07:00.0/mem_info_vram_used) >> 20 )) MiB"
    grep -E 'compute buffer size|RS buffer size|KV buffer size|out of memory' v31val/c1.log | sed 's/^[0-9.]* . //' | awk '{printf "   %s\n", $0}' | cut -c1-120 | tr '\n' ';'; echo
    kill -TERM -- -$S 2>/dev/null; for i in $(seq 1 30); do kill -0 $S 2>/dev/null || break; sleep 1; done; kill -KILL -- -$S 2>/dev/null; sleep 3
  done
done
echo C1_DONE
