#!/bin/bash
# b1-rocm.sh : ROCm 7.2.4 (v22) vs ROCm 10.1 (v23), the same source, on both :XL profiles, A B B A per model, measured
# like a client (flashnext.sh: prompt caching, a random first word per request, the preset's sampling, the 32k prompt,
# 2,048 tokens). The 122B looked ~10% slower at prefill on the 10.1 builds (1,650 vs 1,830 t/s on v20).
#   Qwen3.5-122B :XL: rung-ub4096-h40.args (census 40 GiB, ub 4096) + 8 cache slots, 262k
#   Flash-Next :XL:   f1-h30.6s48.args (the deployed :XL: 30.6 GiB + 48 slots), 262k
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
run() { # <model tag> <args> <build> <n> <env> [ub]
  echo "### $1 $3 #$4 loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
  env BENCH_NONCE=1 BENCH_CACHE_PROMPT=1 BENCH_SERVER_SAMPLING=1 FN_CTX=262144 ${6:+FN_UB=$6} FN_ENV="$5" FN_ARGS=$2 \
    FN_TAG=-b1-$1-$4 bash flashnext.sh $3 2>&1 | grep -E 'load:|died|memory:'
}
n=0; for b in v22 v23 v23 v22; do n=$((n + 1)); run q35 rung-ub4096-h40.args $b $n GGML_CUDA_MOE_CACHE_SLOTS=8 4096; done
n=0; for b in v22 v23 v23 v22; do n=$((n + 1)); run fn f1-h30.6s48.args $b $n X=0; done
python3 - <<'PY'
import collections, json
agg = collections.defaultdict(lambda: [0, 0.0, 0, 0, 0.0])
for line in open('results.jsonl'):
    d = json.loads(line); lab = d.get('label', '')
    if '-b1-' not in lab or not lab.startswith(('v22-', 'v23-')):
        continue
    b = lab.split('-')[0]; m = lab.split('-b1-')[1].split('-')[0]
    s = d['server']; a = agg[(m, b)]
    a[0] += s['predicted_n']; a[1] += s['predicted_ms']; a[2] += s['predicted_n'] - s['draft_n_accepted']; a[3] += 1; a[4] += d['prefill_tps']
for (m, b), (n, ms, steps, runs, pp) in sorted(agg.items()):
    print('%-4s %s %d runs: prefill %.0f t/s, decode %.2f t/s pooled, %.1f ms/step, %.2f tok/step' % (
        m, b, runs, pp / runs, 1000 * n / ms, ms / steps, n / steps))
PY
echo B1_DONE
