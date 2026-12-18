#!/bin/bash
# v35-ab.sh [new build, default v35] [reference build, default v34] : the first GPU check of an upstream rebase.
# The unit tests + t1-tests.sh on the new build, then the greedy ab.sh run (32k prompt, 1,024 tokens, 2 requests per load)
# of Flash-Next :XL, Qwen4 :XL:SHQ (one card) and Qwen4 :HQ:XXL, without and with drafts, in the order: reference, new,
# new with LLAMA_KV_ROWS_DISABLE=1, reference. Args from v7-args.sh with the reference build. V35_SKIP_TESTS=1: A/B only.
# V35_RUNGS / V35_MODES: a subset of the rungs / of "nospec spec". V35_ENV: another env for the third run.
# Log v31val/v35-ab.log (V35_LOG: another name), ends with V35AB_DONE. Production must be stopped.
cd /mnt/cache/bench
new=${1:-v35}; ref=${2:-v34}
{
  bash v7-args.sh $ref SINGLEGPU Qwen4-35B-A3B:XL:SHQ
  bash v7-args.sh $ref DUALGPU Qwen4-35B-A3B:HQ:XXL Qwen3.8-Flash-Next:XL
  if [ -z "${V35_SKIP_TESTS:-}" ]; then
    bash v34-tests.sh $new; cp v31val/v34-tests.log v31val/$new-tests.log; cat v31val/$new-tests.log
    grep FAIL t1-$new.out | cut -c1-250
  fi
  for r in ${V35_RUNGS:-Qwen3.8-Flash-Next-XL Qwen4-35B-A3B-XL-SHQ Qwen4-35B-A3B-HQ-XXL}; do
    python3 - v31val/v7-$r.args v31val/ab35-$r <<'PY'
import re, sys
a = [x for x in open(sys.argv[1]).read().split('\n') if x.strip()]
a[a.index('--slot-save-path') + 1] = '/mnt/cache/bench/v31val/slots-smoke'
if 'SHQ' in sys.argv[1]: # single-card rung: its unit shows one card only, ab.sh shows both
    a += ['--device', 'ROCm0']
open(sys.argv[2] + '-spec.args', 'w').write('\n'.join(a) + '\n')
out, skip = [], False
for x in a:
    if skip:
        skip = False; continue
    if re.match(r'--(spec-|model-draft|draft-|n-gpu-layers-draft|cache-type-[kv]-draft)', x):
        skip = True; continue
    out.append(x)
open(sys.argv[2] + '-nospec.args', 'w').write('\n'.join(out) + '\n')
PY
    for m in ${V35_MODES:-nospec spec}; do
      for pt in "$ref X=0" "$new X=0" "$new ${V35_ENV:-LLAMA_KV_ROWS_DISABLE=1}" "$ref X=0"; do
        set -- $pt
        echo "### $r $m $1 $2"
        AB_NOREV=1 bash ab.sh $1 v31val/ab35-$r-$m.args $2 2>&1 | grep -v AB_DONE
        cp ab.log v31val/ab35-$r-$m-$1-${2%%=*}.log
      done
    done
  done
  echo V35AB_DONE
} > v31val/${V35_LOG:-v35-ab}.log 2>&1
