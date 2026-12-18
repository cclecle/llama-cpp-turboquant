#!/bin/bash
# v36-fatp.sh [new build, default v36] [reference build, default v35] : A/B of the FA tensor-split hint (wider ncols2 on RDNA
# under -sm tensor). The greedy ab.sh run (32k prompt, 1,024 tokens, 2 requests per load) of the DUALGPU rungs whose GQA ratio
# is not a power of two, without and with drafts, in the order: reference, new, new, reference. Args from v7-args.sh with the
# reference build. FATP_RUNGS: other rung ids. Log v31val/v36-fatp.log (FATP_LOG: another name), ends with FATP_DONE.
# Production must be stopped.
cd /mnt/cache/bench
new=${1:-v36}; ref=${2:-v35}
rungs=${FATP_RUNGS:-Qwen3.8-27B-TurboFable:HQ Qwen3.8-Flash-Next:XL Mistral-Medium-3.5-128B}
{
  bash v7-args.sh $ref DUALGPU $rungs
  for id in $rungs; do
    r=${id//:/-}
    python3 - v31val/v7-$r.args v31val/fatp-$r <<'PY'
import re, sys
a = [x for x in open(sys.argv[1]).read().split('\n') if x.strip()]
if '--slot-save-path' in a:
    a[a.index('--slot-save-path') + 1] = '/mnt/cache/bench/v31val/slots-smoke'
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
    modes="nospec spec"
    cmp -s v31val/fatp-$r-spec.args v31val/fatp-$r-nospec.args && modes=nospec
    for m in $modes; do
      for b in $ref $new $new $ref; do
        echo "### $r $m $b"
        AB_NOREV=1 bash ab.sh $b v31val/fatp-$r-$m.args X=0 2>&1 | grep -v AB_DONE
        cp ab.log v31val/fatp-$r-$m-$b.log
      done
    done
  done
  echo FATP_DONE
} > v31val/${FATP_LOG:-v36-fatp}.log 2>&1
