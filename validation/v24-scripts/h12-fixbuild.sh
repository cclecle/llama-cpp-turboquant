#!/bin/bash
# h12-fixbuild.sh [build, default v24dev] [N_LOADS, default 3] [args, default q35-xl-final-with-ngram.args] : the failing
# Qwen3.5-122B :XL profile (MTP n-max 3 / p-min 0 + the n-gram drafters) on a candidate fix build, N loads of 3
# client-like requests; garbage = decode > 150 t/s, HANG = hangwatch.sh killed the server (it must run).
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v24dev}; args=${3:-q35-xl-final-with-ngram.args}
ctx=$(grep -A1 -- '--ctx-size' $args | tail -1); ub=$(grep -A1 -- '--ubatch-size' $args | tail -1)
tag=h12$(date +%H%M)
for n in $(seq 1 ${2:-3}); do
  h0=$(grep -c HANG hangwatch.log 2>/dev/null || echo 0)
  env BENCH_RUNS=3 BENCH_NONCE=1 BENCH_CACHE_PROMPT=1 BENCH_SERVER_SAMPLING=1 FN_CTX=$ctx FN_UB=$ub \
    FN_ARGS=$args FN_TAG=-$tag-$n bash flashnext.sh $b > $tag-$n.out 2>&1
  h1=$(grep -c HANG hangwatch.log 2>/dev/null || echo 0)
  tps=$(python3 -c "
import json
r = [json.loads(l) for l in open('results.jsonl') if '\"$b-$tag-$n-r' in l]
print(' '.join('%.0f' % d['decode_tps'] if d.get('decode_tps') is not None else 'x' for d in r[-3:]))")
  echo "load $n: $b $args: $([ "$h1" -gt "$h0" ] && echo HANG || echo no-hang), decode t/s: $tps"
done
echo H12_DONE
