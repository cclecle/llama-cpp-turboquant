#!/bin/bash
# h4-splits.sh [build, default v24dev] [args file, default g2-P.args] : the scheduler splits of the 122B decode graphs
# (h3: the host waits in ggml_backend_sched's mid-graph synchronize, i.e. at split boundaries). GGML_SCHED_DEBUG=1 with
# debug logging, one request of a few tokens; prints the split sequence of the last few graphs (backend + inputs).
# H4_LEVEL=2: every node with its backend, and the CPU-assigned nodes counted. Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v24dev}; a=${2:-g2-P.args}
B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin
mapfile -t A < $a
for i in "${!A[@]}"; do [ "${A[$i]}" = --ctx-size ] && A[$((i + 1))]=65536; done
env GGML_SCHED_DEBUG=${H4_LEVEL:-1} GGML_CUDA_MOE_CACHE_SLOTS=8 HIP_VISIBLE_DEVICES=0,1 setsid $B/llama-server "${A[@]}" -v \
  --host 127.0.0.1 --port 8096 > h4-$b.log 2>&1 &
SRV=$!
until curl -sf -o /dev/null http://127.0.0.1:8096/health; do
  kill -0 $SRV 2>/dev/null || { echo "server died"; tail -20 h4-$b.log; exit 1; }; sleep 2
done
L0=$(wc -l < h4-$b.log)
curl -s http://127.0.0.1:8096/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Count from one to twenty in words."}],"max_tokens":40,"temperature":0,"cache_prompt":false}' > /dev/null
kill -TERM -- -$SRV; sleep 10; kill -KILL -- -$SRV 2>/dev/null
tail -n +$L0 h4-$b.log | grep -a '## SPLIT' > h4-$b.splits
echo "split lines during the request: $(wc -l < h4-$b.splits)"
echo "backends of the splits:"; sed -E 's/.*## SPLIT #[0-9]+: ([^ ]+) .*/\1/' h4-$b.splits | sort | uniq -c
echo "split #0..60 of the last graph that has more than 20 splits:"
python3 - h4-$b.splits <<'PY'
import re, sys
graphs, cur = [], []
for l in open(sys.argv[1], errors='ignore'):
    m = re.search(r'## SPLIT #(\d+): (\S+) # (\d+) inputs(.*)', l)
    if not m: continue
    if m.group(1) == '0' and cur:
        graphs.append(cur); cur = []
    cur.append((m.group(2), m.group(3), m.group(4).strip()[:230]))
graphs.append(cur)
print('graphs: %d, split counts: %s' % (len(graphs), sorted(set(len(g) for g in graphs))))
big = [g for g in graphs if len(g) > 20]
for s in (big[-1] if big else graphs[-1])[:60]:
    print('  %-8s %3s inputs %s' % s)
PY
if [ "${H4_LEVEL:-1}" = 2 ]; then
  echo "nodes assigned to CPU during the request (op, name; counted):"
  tail -n +$L0 h4-$b.log | grep -a 'node #' | grep -a '\[  CPU' | sed -E 's/.*node # *[0-9]+ \( *([^)]*)\): +([^ ]+).*/ /' | sed -E 's/-[0-9]+$//' | sort | uniq -c | sort -rn | head -30
fi
echo H4_DONE
