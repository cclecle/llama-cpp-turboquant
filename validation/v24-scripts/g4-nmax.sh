#!/bin/bash
# g4-nmax.sh [build, default v24dev] [n-max values, default "2 3 4"] : Qwen3.5-122B MTP draft depth. A draft token costs
# ~4 ms of GPU here (Flash-Next ~0.6 ms: the 122B's MTP layer reads 8 experts, some cold over PCIe, plus a 0.8 GB head),
# so fewer drafts may beat the higher acceptance. Production :XL (rung-ub4096-h40.args, ub 4096, 8 cache slots, 262k),
# measured like a client (flashnext.sh: prompt caching, a random first word per request, the preset's sampling, the 32k
# prompt, 2,048 tokens), 3 requests pooled per value. Decode t/s is the metric (tok/step changes with n-max).
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v24dev}
for n in ${2:-2 3 4}; do
  python3 - $n <<'PY'
import sys
a = open('rung-ub4096-h40.args').read().split('\n'); out, i = [], 0
while i < len(a):
    if a[i] == '--spec-draft-n-max':
        out += [a[i], sys.argv[1]]; i += 2; continue
    out.append(a[i]); i += 1
open('g4-n%s.args' % sys.argv[1], 'w').write('\n'.join(x for x in out if x) + '\n')
PY
  echo "### n-max $n loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
  BENCH_RUNS=3 BENCH_NONCE=1 BENCH_CACHE_PROMPT=1 BENCH_SERVER_SAMPLING=1 FN_CTX=262144 FN_UB=4096 \
    FN_ENV="GGML_CUDA_MOE_CACHE_SLOTS=8" FN_ARGS=g4-n$n.args FN_TAG=-g4-n$n bash flashnext.sh $b 2>&1 | grep -E 'load:|died|memory:'
done
python3 - $b <<'PY'
import collections, json, sys
agg = collections.defaultdict(lambda: [0, 0.0, 0, 0])
for line in open('results.jsonl'):
    d = json.loads(line)
    if not d.get('label', '').startswith(sys.argv[1] + '-g4-n'):
        continue
    s = d['server']; k = d['label'].split('-g4-')[1]
    a = agg[k]; a[0] += s['predicted_n']; a[1] += s['predicted_ms']; a[2] += s['predicted_n'] - s['draft_n_accepted']; a[3] += 1
for k, (n, ms, steps, runs) in sorted(agg.items()):
    print('%-4s %d runs: decode %.2f t/s pooled, %.2f tok/step, %.1f ms/step' % (k, runs, 1000 * n / ms, n / steps, ms / steps))
PY
echo G4_DONE
