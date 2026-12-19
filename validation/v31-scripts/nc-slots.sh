#!/bin/bash
# nc-slots.sh <build> <args file> <n concurrent> [rounds 2] [max_tokens 1024] : a multi-slot rung under full load on a fresh
# server (port 8090): par_bench rounds of n requests at once on the 32k prompt, the peak VRAM per card sampled every
# second. Production must be stopped.
cd /mnt/cache/bench
b=$1; args=$2; n=$3; rounds=${4:-2}; tok=${5:-1024}
pgrep -x llama-server > /dev/null && { echo "a llama-server is running"; exit 1; }
mapfile -t A < $args
HIP_VISIBLE_DEVICES=0,1 setsid /opt/llamacpp/llama-cpp-mine-$b/build3/bin/llama-server "${A[@]}" --host 127.0.0.1 --port 8090 > v31val/nc-slots.log 2>&1 &
SRV=$!
( while kill -0 $SRV 2>/dev/null; do echo "$(( $(cat /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used) >> 20 )) $(( $(cat /sys/bus/pci/devices/0000:07:00.0/mem_info_vram_used) >> 20 ))"; sleep 1; done > v31val/nc-slots.vram ) &
until curl -sf -o /dev/null http://127.0.0.1:8090/health; do kill -0 $SRV 2>/dev/null || { echo "server died"; tail -5 v31val/nc-slots.log; exit 1; }; sleep 2; done
echo "loaded, vram $(tail -1 v31val/nc-slots.vram)"
rm -f v31val/nc-slots.jsonl
python3 par_bench.py http://127.0.0.1:8090 $n $rounds prompt-32k.txt nc-$n v31val/nc-slots.jsonl $tok
kill -0 $SRV 2>/dev/null && echo "server alive" || echo "SERVER DIED"
kill -TERM -- -$SRV; sleep 10; kill -KILL -- -$SRV 2>/dev/null
sort -n v31val/nc-slots.vram | tail -1 | sed "s/^/peak vram card0 (sorted by card0): /"; sort -k2 -n v31val/nc-slots.vram | tail -1 | sed "s/^/peak vram (sorted by card1): /"
echo NCSLOTS_DONE
