#!/bin/bash
# v35-prof.sh <args file> <tag> <build>... : decode kernel profile (rocprofv3 kernel trace) of one request per build.
# Request 1 fills the 32k prompt, then 5 s idle, request 2 (same prompt, cache hit) decodes 512 tokens greedy. The kernels
# after the last idle gap (> 4 s) are summed per name. Env PROF_ENV: extra env for the server. Log v31val/prof-<tag>.log, ends with
# V35PROF_DONE. Production must be stopped.
cd /mnt/cache/bench
W=/mnt/cache/bench/v31val; args=$1; tag=$2; shift 2
{
  for b in "$@"; do
    echo "### $b ${PROF_ENV:-}"
    D=$W/prof-$tag-$b; rm -rf $D
    mapfile -t A < <(sed 's#v31val/slots-router#v31val/slots-smoke#' $args)
    env ${PROF_ENV:-X=0} HIP_VISIBLE_DEVICES=0,1 LD_LIBRARY_PATH=/opt/llamacpp/llama-cpp-mine-$b/build3/bin setsid /opt/rocm-7.2.4/bin/rocprofv3 --kernel-trace -f csv -d $D -o run -- \
      /opt/llamacpp/llama-cpp-mine-$b/build3/bin/llama-server "${A[@]}" --host 127.0.0.1 --port 8098 > $W/prof-$tag-$b.srv 2>&1 &
    P=$!
    until curl -sf -o /dev/null http://127.0.0.1:8098/health; do kill -0 $P 2>/dev/null || { echo died; break; }; sleep 2; done
    python3 - <<'PY'
import json, time, urllib.request
p = open('/mnt/cache/bench/prompt-32k.txt').read()
def req(n):
    body = json.dumps({'prompt': p, 'n_predict': n, 'temperature': 0, 'cache_prompt': True, 'id_slot': 0, 'ignore_eos': True}).encode()
    r = urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8098/completion', body, {'Content-Type': 'application/json'}))
    return json.load(r)
req(1); time.sleep(5)
t = req(512)['timings']
print('decode %.2f t/s, %d tokens, %.1f ms, draft acc %s' % (t['predicted_per_second'], t['predicted_n'], t['predicted_ms'], t.get('draft_n_accepted')))
PY
    kill -TERM $(pgrep -P $P -x llama-server) 2>/dev/null; kill -TERM $(pgrep -x llama-server) 2>/dev/null
    for i in $(seq 1 60); do kill -0 $P 2>/dev/null || break; sleep 2; done
    kill -KILL -- -$P 2>/dev/null; sleep 3
    python3 - $D <<'PY'
import collections, csv, glob, sys
f = glob.glob(sys.argv[1] + '/**/*kernel_trace.csv', recursive=True)
if not f:
    print('no trace'); sys.exit()
rows = sorted(((int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Kernel_Name']) for r in csv.DictReader(open(f[0]))))
gaps = [(rows[i + 1][0] - rows[i][1], i + 1) for i in range(len(rows) - 1)]
g, i0 = [x for x in gaps if x[0] > 4e9][-1]  # the idle time between the two requests
dec = rows[i0:]
tot = collections.defaultdict(lambda: [0, 0])
for s, e, n in dec:
    k = n.split('(')[0][:90]; tot[k][0] += 1; tot[k][1] += e - s
busy = sum(v[1] for v in tot.values()); span = dec[-1][1] - dec[0][0]
print('gap %.1f s, %d decode kernels, busy %.1f ms, span %.1f ms' % (g / 1e9, len(dec), busy / 1e6, span / 1e6))
for k, (c, ns) in sorted(tot.items(), key=lambda x: -x[1][1])[:40]:
    print('%9.2f ms %7d  %s' % (ns / 1e6, c, k))
PY
  done
  echo V35PROF_DONE
} > $W/prof-$tag.log 2>&1
