#!/bin/bash
# q1-quick.sh <build> <log tag> <model> [server args...] : one server load on port 20099 (both cards), one greedy
# /completion of 128 tokens (the count-to-40 prompt, or Q1_PROMPT), then the text head, its md5, the timings and the
# abort / assert lines of the log (v31val/q1-<tag>-<build>.log). Q1_ENV="K=V ...": extra environment.
# One GPU job at a time; production must be stopped.
cd /mnt/gguf/r9v/bench/v31val
b=$1; tag=$2; M=$3; shift 3
pgrep -x llama-server > /dev/null && { echo "a llama-server is running"; exit 1; }
L=q1-$tag-$b.log
env ${Q1_ENV:-X=0} HIP_VISIBLE_DEVICES=${Q1_DEV:-0,1} setsid /opt/llamacpp/llama-cpp-mine-$b/build3/bin/llama-server -m $M -ngl 99 -fa on -fit off \
  --host 127.0.0.1 --port 20099 "$@" > $L 2>&1 &
S=$!
for i in $(seq 1 300); do curl -sf -o /dev/null http://127.0.0.1:20099/health && break; kill -0 $S 2>/dev/null || break; sleep 2; done
python3 - "$b $tag" <<'PY'
import hashlib, json, os, sys, urllib.request
p = os.environ.get('Q1_PROMPT', '[INST]Count from 1 to 40. Output only the numbers separated by commas, nothing else.[/INST]')
try:
    d = json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:20099/completion', json.dumps(
        {'prompt': p, 'n_predict': int(os.environ.get('Q1_N', 128)), 'temperature': 0, 'cache_prompt': False}).encode(),
        {'Content-Type': 'application/json'}), timeout=900))
    t = d['timings']
    print('%s: md5 %s pp %.0f tg %.1f draft %s/%s | %s' % (sys.argv[1], hashlib.md5(d['content'].encode()).hexdigest()[:8],
          t['prompt_per_second'], t['predicted_per_second'], t.get('draft_n_accepted', '-'), t.get('draft_n', '-'), d['content'].replace('\n', ' ')[:110]))
except Exception as e:
    print('%s: FAILED %s' % (sys.argv[1], e))
PY
grep -E 'GGML_ASSERT|GGML_ABORT|ggml-backend-meta.cpp:[0-9]+:|\.cpp:[0-9]+: |terminate' $L | cut -c1-240 | head -4
kill -TERM -- -$S 2>/dev/null; for i in $(seq 1 30); do kill -0 $S 2>/dev/null || break; sleep 1; done; kill -KILL -- -$S 2>/dev/null; sleep 2
