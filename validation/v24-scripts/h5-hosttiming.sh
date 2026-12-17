#!/bin/bash
# h5-hosttiming.sh [build, default v24dev] : host time per decode call (LLAMA_HOST_TIMING=1: between calls / in sync,
# batch prep, memory apply, graph build, scheduler alloc, input upload, submit, output) for Qwen3.5-122B (g2-P.args,
# production :XL + 8 cache slots) and Flash-Next (fn-prod-xl.args), 65k ctx, one short prompt, 1,024 tokens, greedy.
# Flash-Next runs its verify pass as one unbroken GPU sequence, the 122B's is chopped: where does the 122B host time go?
# H5_CTX: context size (default 65536; keep the args' own n-cpu-kv-cells in mind: at 65536 with 65536 host cells the KV is all on the host); H5_MODELS: "tag:args ..." to run instead; H5_ENV: more server env (GGML_META_TIMING=N: the meta backend's host time). Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v24dev}
B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin
for m in ${H5_MODELS:-q35:g2-P.args fn:fn-prod-xl.args}; do
  tag=${m%%:*}; a=${m#*:}
  mapfile -t A < $a
  for i in "${!A[@]}"; do [ "${A[$i]}" = --ctx-size ] && A[$((i + 1))]=${H5_CTX:-65536}; done
  env LLAMA_HOST_TIMING=1 GGML_CUDA_MOE_CACHE_SLOTS=8 ${H5_ENV:-} HIP_VISIBLE_DEVICES=0,1 setsid $B/llama-server "${A[@]}" \
    --host 127.0.0.1 --port 8097 > h5-$tag.log 2>&1 &
  SRV=$!
  until curl -sf -o /dev/null http://127.0.0.1:8097/health; do
    kill -0 $SRV 2>/dev/null || { echo "server died"; tail -20 h5-$tag.log; exit 1; }; sleep 2
  done
  python3 - <<'PY'
import json, urllib.request
req = {'messages': [{'role': 'user', 'content': 'Write a long, detailed essay about the history of the printing press.'}],
       'max_tokens': 1024, 'temperature': 0, 'cache_prompt': False}
r = json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8097/v1/chat/completions',
    json.dumps(req).encode(), {'Content-Type': 'application/json'}), timeout=900))
t = r['timings']; s = t['predicted_n'] - t['draft_n_accepted']
m = r['choices'][0]['message']; import hashlib
txt = (m.get('reasoning_content') or '') + '|' + (m.get('content') or '')
print('timings %.1f t/s, %d steps, %.1f ms/step, %.2f tok/step, text md5 %s' % (t['predicted_per_second'], s, t['predicted_ms']/s, t['predicted_n']/s, hashlib.md5(txt.encode()).hexdigest()))
PY
  kill -TERM -- -$SRV; sleep 10; kill -KILL -- -$SRV 2>/dev/null
  echo "== $tag"; grep -aE "host timing|meta timing" h5-$tag.log | tail -6 | sed -E 's/^.*host timing/host timing/' | cut -c1-260
done
echo H5_DONE
