#!/bin/bash
# a1-vram.sh [build, default v24dev] [args file, default fn-prod-xl.args] [ctx, default 262144] : where the VRAM of a rung
# goes, per card. Loads the server with -lv 4 (the buffer sizes are info-level), prints every buffer line (model,
# KV, recurrent state, compute, draft model, tiered experts, cache), the VRAM per card after the load, then one short
# request and the VRAM again. A1_ENV: server env (GGML_ALLOC_PEAK=N: the biggest tensors at each compute buffer peak). Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v24dev}; a=${2:-fn-prod-xl.args}; ctx=${3:-262144}
B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin
mapfile -t A < $a
for i in "${!A[@]}"; do [ "${A[$i]}" = --ctx-size ] && A[$((i + 1))]=$ctx; done
log=a1-$(basename $a .args).log
vram() { for c in 0000:03:00.0 0000:07:00.0; do printf "%s %d MiB  " $c $(( $(cat /sys/bus/pci/devices/$c/mem_info_vram_used) >> 20 )); done; echo; }
echo "idle: $(vram)"
env ${A1_ENV:-X=0} HIP_VISIBLE_DEVICES=0,1 setsid $B/llama-server "${A[@]}" -lv 4 --host 127.0.0.1 --port 8098 > $log 2>&1 &
SRV=$!
until curl -sf -o /dev/null http://127.0.0.1:8098/health; do
  kill -0 $SRV 2>/dev/null || { echo "server died"; tail -20 $log; exit 1; }; sleep 2
done
echo "loaded: $(vram)"
grep -aE "buffer size|tiered experts|moe cache|KV buffer|RS buffer|compute buffer|graph splits|model size|n_ctx|draft" $log \
  | grep -avE "load:   |^\s*$" | sed -E 's/^[0-9.]+ [A-Z] //' | sort -u | head -60
curl -s http://127.0.0.1:8098/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":16,"temperature":0}' > /dev/null
echo "after a request: $(vram)"
kill -TERM -- -$SRV; sleep 10; kill -KILL -- -$SRV 2>/dev/null
echo A1_DONE
