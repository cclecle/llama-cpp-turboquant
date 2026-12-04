#!/bin/bash
# h13-probe.sh [build, default v26] [args, default q35-xl-final-with-ngram.args] [max requests, default 9] : one server
# load of the failing Qwen3.5-122B :XL profile; client-like 32k requests (random first word, prompt cache on, the
# preset's sampling, 2,048 tokens) until one turns to garbage (decode > 150 t/s); then, on the same server: a short
# unrelated prompt (temperature 0, 32 tokens) and the same with the top-5 token probabilities (NaN?). Tells whether the
# damage outlives the conversation (weights / cache / state buffers) and what the logits look like. hangwatch.sh must run.
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v26}; a=${2:-q35-xl-final-with-ngram.args}
mapfile -t A < $a
HIP_VISIBLE_DEVICES=0,1 setsid /opt/llamacpp/llama-cpp-mine-$b/build3/bin/llama-server "${A[@]}" --host 127.0.0.1 --port 8090 > h13.srv.log 2>&1 &
SRV=$!
until curl -sf -o /dev/null http://127.0.0.1:8090/health; do kill -0 $SRV 2>/dev/null || { echo "server died"; exit 1; }; sleep 2; done
python3 - ${3:-9} <<'PY'
import binascii, json, os, sys, time, urllib.request
def req(body):
    r = urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8090/v1/chat/completions', json.dumps(body).encode(),
        {'Content-Type': 'application/json'}), timeout=1800)
    return json.load(r)
text = open('prompt-32k.txt', errors='ignore').read()
for i in range(int(sys.argv[1])):
    d = req({'messages': [{'role': 'user', 'content': 'w%s %s' % (binascii.hexlify(os.urandom(4)).decode(), text)}],
             'max_tokens': 2048, 'cache_prompt': True})
    t = d['timings']; m = d['choices'][0]['message']; out = (m.get('reasoning_content') or '') + (m.get('content') or '')
    print('request %d: decode %.0f t/s, %s ... %r' % (i + 1, t['predicted_per_second'], t['predicted_n'], out[:60]), flush=True)
    if t['predicted_per_second'] > 150:
        break
else:
    print('no garbage in %s requests' % sys.argv[1]); sys.exit(0)
d = req({'messages': [{'role': 'user', 'content': 'What is the capital of France? Answer in one sentence.'}],
         'max_tokens': 32, 'temperature': 0, 'cache_prompt': False})
m = d['choices'][0]['message']
print('short probe:', repr(((m.get('reasoning_content') or '') + (m.get('content') or ''))[:120]), flush=True)
d = req({'messages': [{'role': 'user', 'content': 'What is the capital of France? Answer in one sentence.'}],
         'max_tokens': 4, 'temperature': 0, 'cache_prompt': False, 'logprobs': True, 'top_logprobs': 5})
for c in (d['choices'][0].get('logprobs') or {}).get('content', [])[:4]:
    print('  token %r logprob %s top %s' % (c.get('token'), c.get('logprob'), [(x.get('token'), x.get('logprob')) for x in c.get('top_logprobs', [])]))
PY
kill -TERM -- -$SRV; sleep 10; kill -KILL -- -$SRV 2>/dev/null
echo H13_DONE
