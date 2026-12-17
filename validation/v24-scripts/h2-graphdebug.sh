#!/bin/bash
# h2-graphdebug.sh [build, default v23] [args file, default rung-ub4096-h40.args] [extra env] : why the 122B decode
# re-instantiates its HIP graphs ~34 times per step (h1). GGML_CUDA_GRAPH_DEBUG=1 logs the first changed node of every
# re-capture; one request (the 32k prompt, 256 tokens, greedy), then the reasons grouped by (graph size, node, what).
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v24dev}; a=${2:-q35-xl.args}
B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin
mapfile -t A < $a
# the args' own context (production :XL: 262k)
env GGML_CUDA_GRAPH_DEBUG=1 GGML_CUDA_MOE_CACHE_SLOTS=8 ${3:-X=0} HIP_VISIBLE_DEVICES=0,1 setsid $B/llama-server "${A[@]}" \
  --host 127.0.0.1 --port 8094 > h2-$b.log 2>&1 &
SRV=$!
until curl -sf -o /dev/null http://127.0.0.1:8094/health; do
  kill -0 $SRV 2>/dev/null || { echo "server died"; tail -20 h2-$b.log; exit 1; }; sleep 2
done
n0=$(grep -c 'cuda graph' h2-$b.log)
python3 - <<'PY'
import json, urllib.request
text = open('prompt-32k.txt', errors='ignore').read()
req = {'messages': [{'role': 'user', 'content': text}], 'max_tokens': 256, 'temperature': 0, 'cache_prompt': False}
r = json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8094/v1/chat/completions',
    json.dumps(req).encode(), {'Content-Type': 'application/json'}), timeout=900))
t = r['timings']; print('timings', {k: t.get(k) for k in ('prompt_n', 'predicted_n', 'predicted_per_second', 'draft_n', 'draft_n_accepted')})
PY
kill -TERM -- -$SRV; sleep 10; kill -KILL -- -$SRV 2>/dev/null
echo "re-capture lines: $(grep -c 'cuda graph' h2-$b.log) ($n0 before the request)"
grep -a 'cuda graph' h2-$b.log | sed -E 's/.*cuda graph 0x[0-9a-f]+ \(([0-9]+) nodes\): node [0-9]+ (.*) changed: (.*)/\1 nodes | \2 | \3/' | sort | uniq -c | sort -rn | head -40
echo H2_DONE
