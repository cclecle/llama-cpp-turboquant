#!/bin/bash
# ab.sh <build> <args file> <env A> <env B> [more envs] : decode/prefill A/B of engine changes that keep the output
# (bit-identical): the same greedy request in every arm (the 32k prompt, 1,024 tokens), so the token trajectory and
# the acceptance are the same and ms/step compares exactly; the text md5 must match across arms. The args' own
# context (the :XL profiles: 262k) is kept. Order A B ... B A (drift cancels); AB_REPEAT requests per load (default 2).
# AB_PROMPT: another prompt file. Use X=0 for "no extra env"; a setting with ARGS=<file> loads that args file instead
# (a flag that has no env, e.g. --poll). AB_NOREV=1: no reverse pass (a quick probe, e.g. what fits in VRAM).
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=$1; args=$2; shift 2
settings=("$@"); order=()
for ((i = 0; i < ${#settings[@]}; i++)); do order+=("${settings[$i]}"); done
[ -z "${AB_NOREV:-}" ] && for ((i = ${#settings[@]} - 1; i >= 0; i--)); do order+=("${settings[$i]}"); done
B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin
for e in "${order[@]}"; do
  a=$args; for w in $e; do case $w in ARGS=*) a=${w#ARGS=};; esac; done
  mapfile -t A < $a
  env $e HIP_VISIBLE_DEVICES=0,1 setsid $B/llama-server "${A[@]}" --host 127.0.0.1 --port 8090 > ab.log 2>&1 &
  SRV=$!
  until curl -sf -o /dev/null http://127.0.0.1:8090/health; do
    kill -0 $SRV 2>/dev/null || { echo "server died ($e)"; tail -5 ab.log; exit 1; }; sleep 2
  done
  python3 - "$e" ${AB_REPEAT:-2} ${AB_PROMPT:-prompt-32k.txt} <<'PY'
import hashlib, json, sys, urllib.request
e, rep, pf = sys.argv[1], int(sys.argv[2]), sys.argv[3]
text = open(pf, errors='ignore').read()
for r in range(rep):
    req = {'messages': [{'role': 'user', 'content': text}], 'max_tokens': 1024, 'temperature': 0, 'cache_prompt': False}
    d = json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8090/v1/chat/completions',
        json.dumps(req).encode(), {'Content-Type': 'application/json'}), timeout=1800))
    t = d['timings']; m = d['choices'][0]['message']
    steps = t['predicted_n'] - t.get('draft_n_accepted', 0)
    md5 = hashlib.md5(((m.get('reasoning_content') or '') + '|' + (m.get('content') or '')).encode()).hexdigest()[:8]
    vram = ' '.join('%d' % (int(open('/sys/bus/pci/devices/%s/mem_info_vram_used' % c).read()) >> 20)
                    for c in ('0000:03:00.0', '0000:07:00.0'))
    print('%-40s prefill %6.0f t/s  decode %6.2f t/s  %5.2f ms/step  %.2f tok/step  md5 %s  vram %s MiB' % (
        e[:40], t['prompt_per_second'], t['predicted_per_second'], t['predicted_ms'] / steps, t['predicted_n'] / steps, md5,
        vram), flush=True)
PY
  kill -TERM -- -$SRV; sleep 10; kill -KILL -- -$SRV 2>/dev/null; sleep 3
done
echo AB_DONE
