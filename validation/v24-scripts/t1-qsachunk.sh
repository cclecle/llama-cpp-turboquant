#!/bin/bash
# t1-qsachunk.sh [build, default v24dev] [args, default f1-h30.6s48.args] : the prefill indexer in query groups
# (LLAMA_QSA_CHUNK, default 256) vs one group (0). Flash-Next :XL as now shipped (30.6 GiB + 48 cache slots, 262k ctx,
# ub 1408): the compute buffer per card (-lv 4), then the 32k prompt greedy, 512 tokens: prefill t/s and the text md5,
# which must be identical. Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v24dev}; a=${2:-f1-h30.6s48.args}
B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin
mapfile -t A < $a
for C in 0 256; do
  log=t1-c$C.log
  env LLAMA_QSA_CHUNK=$C HIP_VISIBLE_DEVICES=0,1 setsid $B/llama-server "${A[@]}" -lv 4 --host 127.0.0.1 --port 8099 > $log 2>&1 &
  SRV=$!
  until curl -sf -o /dev/null http://127.0.0.1:8099/health; do
    kill -0 $SRV 2>/dev/null || { echo "server died"; tail -20 $log; exit 1; }; sleep 2
  done
  echo "### LLAMA_QSA_CHUNK=$C"
  grep -aE "compute buffer size" $log | sed -E 's/^[0-9.]+ [A-Z] //' | sort -u
  for c in 0000:03:00.0 0000:07:00.0; do printf "  vram %s %d MiB\n" $c $(( $(cat /sys/bus/pci/devices/$c/mem_info_vram_used) >> 20 )); done
  python3 - <<'PY'
import hashlib, json, urllib.request
text = open('prompt-32k.txt', errors='ignore').read()
req = {'messages': [{'role': 'user', 'content': text}], 'max_tokens': 512, 'temperature': 0, 'cache_prompt': False}
r = json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8099/v1/chat/completions',
    json.dumps(req).encode(), {'Content-Type': 'application/json'}), timeout=900))
t = r['timings']; m = r['choices'][0]['message']
txt = (m.get('reasoning_content') or '') + '|' + (m.get('content') or '')
print('  prefill %.0f t/s (%d tokens), decode %.1f t/s, text md5 %s' % (t['prompt_per_second'], t['prompt_n'],
      t['predicted_per_second'], hashlib.md5(txt.encode()).hexdigest()))
PY
  kill -TERM -- -$SRV; sleep 10; kill -KILL -- -$SRV 2>/dev/null
done
echo T1_DONE
