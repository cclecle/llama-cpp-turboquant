#!/bin/bash
# v1-vision.sh [build, default v27] [models, default "q35 fn"] : the :XL:VISION rungs = the current :XL preset + the
# mmproj (+ mtmd-checkpoints, both models are hybrid) and nothing else. The bench args are the :XL ones
# (q35-xl-final.args, fn-xl-final.args) with --no-mmproj-auto replaced by --mmproj <file> --mtmd-checkpoints. One load
# per model like a client (3 x the 32k prompt, 2,048 tokens), then a 1344x1344 image request (FN_IMAGE=1: the encoder's
# peak, the mmproj lives on card 0). Prints peak VRAM per card: the rule is >= 1 GB free per card.
# V1_HOT="q35=<file> fn=<file>": another hot-set file for that model (sizing the rung). hangwatch.sh must run.
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
b=${1:-v27}
declare -A BASE=([q35]=q35-xl-final.args [fn]=fn-xl-final.args)
declare -A MMPROJ=([q35]=/mnt/gguf/mmproj-Qwen3.5-122B-A10B-BF16.gguf [fn]=/mnt/gguf/mmproj-Qwen3.8-Flash-Next.gguf)
declare -A HOT=(); for kv in ${V1_HOT:-}; do HOT[${kv%%=*}]=${kv#*=}; done
for m in ${2:-q35 fn}; do
  out=$m-xl-vision${V1_TAG:-}.args
  python3 - ${BASE[$m]} $out ${MMPROJ[$m]} "${HOT[$m]:-}" <<'PY'
import sys
src, out, mmproj, hot = sys.argv[1:5]
a = open(src).read().split('\n')
a = [x for x in a if x.strip()]
a = [x for x in a if x != '--no-mmproj-auto']
if hot:
    i = a.index('--moe-hot-experts'); a[i + 1] = hot
a += ['--mmproj', mmproj, '--mtmd-checkpoints']
open(out, 'w').write('\n'.join(a) + '\n')
PY
  ctx=$(grep -A1 -- '--ctx-size' $out | tail -1); ub=$(grep -A1 -- '--ubatch-size' $out | tail -1)
  echo "### $m :XL:VISION ($out, hot $(grep -A1 -- '--moe-hot-experts' $out | tail -1 | xargs basename))"
  env BENCH_RUNS=3 BENCH_NONCE=1 BENCH_CACHE_PROMPT=1 BENCH_SERVER_SAMPLING=1 FN_CTX=$ctx FN_UB=$ub FN_IMAGE=1 \
    FN_ARGS=$out FN_TAG=-v1${V1_TAG:-}-$m bash flashnext.sh $b 2>&1 | grep -E 'load:|died|memory:|image|error'
  python3 - $b-v1${V1_TAG:-}-$m <<'PY'
import json, sys
r = [json.loads(l) for l in open('results.jsonl') if json.loads(l).get('label', '').startswith(sys.argv[1] + '-r')]
for d in r:
    print('  %s decode %.1f t/s prefill %.0f t/s tokens %s chars %s' % (d['label'][-3:], d['decode_tps'] or 0,
        d['prefill_tps'] or 0, d['completion_tokens'], d['chars']))
PY
done
echo V1_DONE
