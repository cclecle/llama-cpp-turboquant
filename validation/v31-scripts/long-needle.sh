#!/bin/bash
# long-needle.sh <build> <args file> <copies> [log name] : one long request on a fresh server. The prompt is a passphrase,
# then <copies> x prompt-32k.txt (~30.4k tokens each), then the question about the passphrase. Prints prefill / decode,
# the answer, whether it holds the passphrase, and the peak VRAM per card sampled every 2 s during the request.
# Log v31val/<log name, default long-needle>.out + .log (server). Production must be stopped.
cd /mnt/cache/bench
b=$1; args=$2; copies=$3; name=${4:-long-needle}
B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin
mapfile -t A < $args
HIP_VISIBLE_DEVICES=0,1 setsid $B/llama-server "${A[@]}" --host 127.0.0.1 --port 8090 > v31val/$name.log 2>&1 &
SRV=$!
until curl -sf -o /dev/null http://127.0.0.1:8090/health; do
  kill -0 $SRV 2>/dev/null || { echo "server died" > v31val/$name.out; tail -5 v31val/$name.log >> v31val/$name.out; exit 1; }; sleep 2
done
python3 - $copies > v31val/$name.out 2>&1 <<'PY'
import json, sys, threading, time, urllib.request
copies = int(sys.argv[1])
cards = ('0000:03:00.0', '0000:07:00.0')
peak = [0, 0]; done = False
def sample():
    while not done:
        for i, c in enumerate(cards):
            peak[i] = max(peak[i], int(open('/sys/bus/pci/devices/%s/mem_info_vram_used' % c).read()) >> 20)
        time.sleep(2)
threading.Thread(target=sample, daemon=True).start()
code = 'BLUE-HARBOR-7731'
body = open('prompt-32k.txt', errors='ignore').read()
text = ('The secret passphrase is %s. Remember it, you will be asked for it at the end.\n\n' % code + body * copies +
        '\n\nWhat is the secret passphrase given at the very beginning of this message? Answer with the passphrase only.')
req = {'messages': [{'role': 'user', 'content': text}], 'max_tokens': 4096, 'temperature': 0, 'cache_prompt': False}
t0 = time.time()
d = json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8090/v1/chat/completions',
    json.dumps(req).encode(), {'Content-Type': 'application/json'}), timeout=14400))
done = True
t = d['timings']; m = d['choices'][0]['message']
ans = (m.get('content') or '').strip()
print('prompt %d tokens  prefill %.0f t/s (%.0f s)  decode %.2f t/s (%d tokens)  wall %.0f s' % (t['prompt_n'], t['prompt_per_second'],
      t['prompt_ms'] / 1000, t['predicted_per_second'], t['predicted_n'], time.time() - t0))
print('answer: %r  found: %s' % (ans[:200], code in ans))
print('reasoning tail: %r' % (m.get('reasoning_content') or '')[-300:])
print('peak vram %d %d MiB' % tuple(peak))
PY
kill -TERM -- -$SRV; sleep 10; kill -KILL -- -$SRV 2>/dev/null
echo LONG_DONE >> v31val/$name.out
