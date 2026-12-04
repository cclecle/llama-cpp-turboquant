#!/bin/bash
# h10-trace.sh [build, default v26] [max loads, default 4] : reproduce the Qwen3.5-122B :XL garbage (MTP n-max 3 / p-min 0
# with the n-gram drafters, q35-xl-final-with-ngram.args) with the server's speculative trace on (LLAMA_TRACE=1: every
# verify step, "accepted a/b draft tokens" and "(restore checkpoint)"), loads of 3 client-like requests until one answer
# turns to garbage (decode > 150 t/s); the server log of that load (v26-h10-N.log) has the steps around the first bad
# request. hangwatch.sh must run. Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v26}; args=q35-xl-final-with-ngram.args
ctx=$(grep -A1 -- '--ctx-size' $args | tail -1); ub=$(grep -A1 -- '--ubatch-size' $args | tail -1)
for n in $(seq 1 ${2:-4}); do
  env BENCH_RUNS=3 BENCH_NONCE=1 BENCH_CACHE_PROMPT=1 BENCH_SERVER_SAMPLING=1 FN_CTX=$ctx FN_UB=$ub FN_ENV="LLAMA_TRACE=1" \
    FN_ARGS=$args FN_TAG=-h10-$n bash flashnext.sh $b > h10-$n.out 2>&1
  tps=$(python3 -c "
import json
r = [json.loads(l) for l in open('results.jsonl') if '\"$b-h10-$n-r' in l]
print(' '.join('%.0f' % d['decode_tps'] if d.get('decode_tps') is not None else 'x' for d in r[-3:]))")
  echo "load $n: decode t/s: $tps"
  case " $tps " in *" "[1-9][5-9][0-9]" "*|*" "[2-9][0-9][0-9]" "*) echo "GARBAGE in load $n: $b-h10-$n.log"; break;; esac
done
echo H10_DONE
