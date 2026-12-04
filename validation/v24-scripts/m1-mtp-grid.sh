#!/bin/bash
# m1-mtp-grid.sh <build> <args file> <tag> <n_max:p_min> ... : MTP draft depth x confidence grid (the old characterize.sh
# combo sweep, rebuilt in git). One server load per point (the draft settings are fixed at load), the point's
# --spec-draft-n-max / --draft-p-min replace the args' own; the basket (m1_basket.py: 3 code + 3 general prompts, the
# preset's sampling, prompt caching on, a random first word per request, M1_REP repeats, M1_TOKENS tokens) pooled per
# category. Points in the order given, then again in reverse (drift cancels); results in m1-<tag>.jsonl.
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=$1; args=$2; tag=$3; shift 3
pts=("$@"); order=("${pts[@]}")
for ((i = ${#pts[@]} - 1; i >= 0; i--)); do order+=("${pts[$i]}"); done
B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin
for pt in "${order[@]}"; do
  n=${pt%%:*}; p=${pt#*:}
  awk 'skip { skip = 0; next } /^--(spec-draft-n-max|draft-p-min|spec-draft-p-min)$/ { skip = 1; next } 1' $args > m1-cur.args
  printf -- '--spec-draft-n-max\n%s\n--draft-p-min\n%s\n' $n $p >> m1-cur.args
  mapfile -t A < m1-cur.args
  HIP_VISIBLE_DEVICES=0,1 setsid $B/llama-server "${A[@]}" --host 127.0.0.1 --port 8090 > m1.log 2>&1 &
  SRV=$!
  until curl -sf -o /dev/null http://127.0.0.1:8090/health; do
    kill -0 $SRV 2>/dev/null || { echo "server died (n $n p $p)"; tail -5 m1.log; exit 1; }; sleep 2
  done
  python3 m1_basket.py http://127.0.0.1:8090 n$n-p$p m1-$tag.jsonl ${M1_REP:-2} ${M1_TOKENS:-768}
  kill -TERM -- -$SRV; sleep 10; kill -KILL -- -$SRV 2>/dev/null; sleep 3
done
python3 - m1-$tag.jsonl <<'PY'
import collections, json, sys
agg = collections.defaultdict(lambda: [0, 0.0, 0])
for l in open(sys.argv[1]):
    d = json.loads(l); t = d['timings']
    for k in (d['cat'], 'all'):
        a = agg[(d['label'], k)]; a[0] += t['predicted_n']; a[1] += t['predicted_ms']; a[2] += t['predicted_n'] - t.get('draft_n_accepted', 0)
print('pooled over both passes:')
for lab in sorted({k[0] for k in agg}):
    print('  %-10s' % lab + '  '.join('%s %6.2f t/s %.2f tok/step' % (c, 1000 * agg[(lab, c)][0] / agg[(lab, c)][1],
          agg[(lab, c)][0] / max(agg[(lab, c)][2], 1)) for c in ('all', 'code', 'general')))
PY
echo M1_DONE
