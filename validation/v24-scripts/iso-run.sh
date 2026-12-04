#!/bin/bash
# iso-run.sh [build, default v27] [args files, default the np 4 ub 1024 rungs of both models] : iso_bench.py (slot
# isolation of the unified multi-slot KV: 4 different documents at once, each must get its own secret code back) on
# each args file, ISO_ROUNDS rounds (default 3). hangwatch.sh must run. Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v27}; B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin
for a in ${2:-q35-np4-ub1024-unified.args fn-np4-ub1024-unified.args}; do
  np=$(grep -A1 -- '--parallel' $a | tail -1)
  mapfile -t A < $a
  HIP_VISIBLE_DEVICES=0,1 setsid $B/llama-server "${A[@]}" --host 127.0.0.1 --port 8090 > iso-$a.log 2>&1 &
  SRV=$!
  until curl -sf -o /dev/null http://127.0.0.1:8090/health; do kill -0 $SRV 2>/dev/null || { echo "$a: server died"; continue 2; }; sleep 2; done
  echo "### $a (np $np)"
  python3 iso_bench.py http://127.0.0.1:8090 $np ${ISO_ROUNDS:-3} prompt-32k.txt
  kill -TERM -- -$SRV; sleep 10; kill -KILL -- -$SRV 2>/dev/null; sleep 3
done
echo ISO_DONE
