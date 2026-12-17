#!/bin/bash
# h11-caches.sh [N_LOADS, default 3] : the Qwen3.5-122B :XL garbage is present from the first prefill of a later request
# (prefill ~12% faster, from token 0: wrong state, not a resumed checkpoint), so it is state that outlives a request.
# Suspects: the v24 host caches keyed by graph shape: the allocator plan cache (22b78ed1a, GGML_GALLOCR_PLAN_CACHE=0 off)
# and the meta split-state variant cache (6bc026907, GGML_META_SS_VARIANTS=1 = one variant, as before); control: v22
# (before both; it has no --spec-draft-ubatch-size). Each with the failing profile (MTP n-max 3 / p-min 0 + n-gram
# drafters), N loads of 3 client-like requests; garbage = decode > 150 t/s. hangwatch.sh must run.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
awk 'skip { skip = 0; next } /^--spec-draft-ubatch-size$/ { skip = 1; next } 1' q35-xl-final-with-ngram.args > q35-xl-final-with-ngram-nodub.args
n=0
for s in "v26|GGML_GALLOCR_PLAN_CACHE=0|q35-xl-final-with-ngram.args" "v26|GGML_META_SS_VARIANTS=1|q35-xl-final-with-ngram.args" \
         "v22|X=0|q35-xl-final-with-ngram-nodub.args"; do
  IFS='|' read -r b e args <<< "$s"
  ctx=$(grep -A1 -- '--ctx-size' $args | tail -1); ub=$(grep -A1 -- '--ubatch-size' $args | tail -1)
  for l in $(seq 1 ${1:-3}); do
    n=$((n + 1)); h0=$(grep -c HANG hangwatch.log 2>/dev/null || echo 0)
    env BENCH_RUNS=3 BENCH_NONCE=1 BENCH_CACHE_PROMPT=1 BENCH_SERVER_SAMPLING=1 FN_CTX=$ctx FN_UB=$ub FN_ENV="$e" \
      FN_ARGS=$args FN_TAG=-h11-$n bash flashnext.sh $b > h11-$n.out 2>&1
    h1=$(grep -c HANG hangwatch.log 2>/dev/null || echo 0)
    tps=$(python3 -c "
import json
r = [json.loads(l) for l in open('results.jsonl') if '\"$b-h11-$n-r' in l]
print(' '.join('%.0f' % d['decode_tps'] if d.get('decode_tps') is not None else 'x' for d in r[-3:]))")
    echo "load $n: $b $e $args: $([ "$h1" -gt "$h0" ] && echo HANG || echo no-hang), decode t/s: $tps"
  done
done
echo H11_DONE
