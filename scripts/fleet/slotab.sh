#!/bin/bash
# slotab.sh <child-args-file> <HIP devices> <release-a> <release-b> : a multi-slot rung on two arms, N prompts sent AT
# ONCE (so prefill ubatches hold several sequences), greedy; per prompt the md5 of the answer (bit-identity check, see
# the determinism note: decode is deterministic), prompt_n and pp/tg; per arm the compute buffer sizes from the log.
# Then one n_cmpl = 2 request: the second slot gets the first one's KV by seq_cp (shared cells, the case where the
# derived kq mask falls back to the packed one).
# The args file is the child command line the router prints after "spawning server instance with args:" (rungargs.py).
# Production must be stopped by the caller. Logs: /root/work-<date>/sa-<SA_TAG>-<release>-<arm>.log
# LLAMA_KQ_DERIVED_CHECK=1 in an arm's env: the per-ubatch derived-vs-packed mask check lines are summed up.
# SA_ENV_A / SA_ENV_B: extra env assignments per arm (e.g. "LLAMA_KQ_MASK_DERIVED=0"); arms are picked by position,
# so one build can be A/B'd against itself. SA_N: prompts at once (default 2), SA_CHARS: corpus characters per prompt
# (default 12000, about 3.5k tokens), SA_TOKENS: max_tokens (default 256).
set -u; PORT=20097; ARGSFILE=${1:?args file}; DEV=${2:?HIP_VISIBLE_DEVICES}; RA=${3:?release a, e.g. v27}; RB=${4:?release b}
W=/root/work-$(date +%Y%m%d); mkdir -p $W
mapfile -t ARGS < "$ARGSFILE"
for ARM in A B; do
  if [ "$ARM" = A ]; then V=$RA; XENV=${SA_ENV_A:-}; else V=$RB; XENV=${SA_ENV_B:-}; fi
  BIN=/opt/llamacpp/llama-cpp-mine-$V/build3/bin; LOG=$W/sa-${SA_TAG:-run}-$V-$ARM.log
  env $XENV HIP_VISIBLE_DEVICES=$DEV LD_LIBRARY_PATH=$BIN $BIN/llama-server "${ARGS[@]}" --host 127.0.0.1 --port $PORT > $LOG 2>&1 &
  P=$!
  for i in $(seq 1 600); do curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1 && break; kill -0 $P 2>/dev/null || break; sleep 1; done
  echo "== $V-$ARM ${XENV:-}"
  grep -E 'compute buffer size' $LOG | sed 's/^.*: *//' | sort | uniq -c
  python3 - "$V-$ARM" "$PORT" "${SA_N:-2}" "${SA_CHARS:-12000}" "${SA_TOKENS:-256}" <<'PY'
import hashlib, json, re, sys, threading, urllib.request
tag, port, n, chars, ntok = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
corpus = open('/root/ppl.txt', errors='ignore').read()
tasks = ['Summarise the code above in five bullet points, then write a four-line poem about it.',
         'Explain what this code does to a junior developer, step by step.',
         'List every function defined above with a one-line description each.',
         'Rewrite the most complex function above in Python.',
         'What are three possible bugs or risks in this code? Be specific.',
         'Write unit test ideas for the code above.']
def ask(body):
    r = urllib.request.Request('http://127.0.0.1:%s/v1/chat/completions' % port, data=json.dumps(body).encode(),
                               headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=3600))
def text(ch):
    m = ch['message']
    return (m.get('reasoning_content') or '') + '\x00' + (m.get('content') or '')
def body(k, **kw):
    off = 20000 + k*(chars + 1000)
    return dict({'messages': [{'role': 'user', 'content': corpus[off:off + chars] + '\n\n' + tasks[k % len(tasks)]}],
                 'max_tokens': ntok, 'temperature': 0}, **kw)
res = [None]*n
def run(k):
    try:
        res[k] = ask(body(k))
    except Exception as e:
        res[k] = e
th = [threading.Thread(target=run, args=(k,)) for k in range(n)]
[t.start() for t in th]; [t.join() for t in th]
for k, j in enumerate(res):
    if isinstance(j, Exception):
        print('%s p%d FAIL %s' % (tag, k, j)); continue
    tm, t = j['timings'], text(j['choices'][0])
    print('%s p%d md5 %s prompt_n %5d pp %6.0f t/s tg %5.1f t/s | %s' % (tag, k, hashlib.md5(t.encode()).hexdigest(),
          tm['prompt_n'], tm['prompt_per_second'], tm['predicted_per_second'], re.sub(r'\s+', ' ', t)[:80]))
try:
    j = ask(body(n, n_cmpl=2))
    print('%s n_cmpl=2 md5 %s' % (tag, ' '.join(hashlib.md5(text(c).encode()).hexdigest() for c in j['choices'])))
except Exception as e:
    print('%s n_cmpl=2 FAIL %s' % (tag, e))
PY
  grep -E 'packed mask|sequence band|share KV cells' $LOG | sed 's/^.*: *//' | sort | uniq -c
  grep -oE 'check n_seqs = [0-9]+, n_tokens = [0-9]+, n_kv = [0-9]+: [0-9]+ mismatches' $LOG |
    awk '{n[$4]++; b[$4]+=$11} END {for (s in n) printf "derived check: n_seqs %s %d ubatches, %d mismatches\n", s, n[s], b[s]}'
  kill -TERM $P; for i in $(seq 1 60); do kill -0 $P 2>/dev/null || break; sleep 1; done; kill -9 $P 2>/dev/null; sleep 2
done
echo SA_ALL_DONE
