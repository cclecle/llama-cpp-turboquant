#!/bin/bash
# k9-hostkv.sh <build>... : host KV offload against the same run without it, greedy (ab.sh: the 32k prompt, 1,024
# tokens, 2 requests per load), each args file of K9_BASES (default: TurboFable :HQ and Qwen3.5-122B no-spec; Flash-Next
# refuses -nckvc and ignores -nckvl, on v30 too) at ctx 65536:
#   base  = no offload            kvc = --n-cpu-kv-cells 49152 (cells 16384.. on the host: the prompt crosses at 16k)
#   kvl   = -nckvl 8 (K9_KVL)
# Same text md5 as base = exact; else compare with the same pair on the reference build. Output k9-<build>.log.
# One GPU job at a time; production must be stopped.
cd /mnt/gguf/r9v/bench
BASES=${K9_BASES:-v31val/v7-Qwen3.8-27B-TurboFable-HQ.args q35-xl-final-nospec.args}
for f in $BASES; do
  src=$(basename $f .args)
  python3 - $f v31val/k9-$src <<'PY'
import os, sys
src, out = sys.argv[1:3]
a = [x for x in open(src).read().split('\n') if x.strip()]
a[a.index('--ctx-size') + 1] = '65536'
if '--n-cpu-kv-cells' in a:
    i = a.index('--n-cpu-kv-cells'); del a[i:i + 2]
if '--slot-save-path' in a:
    a[a.index('--slot-save-path') + 1] = '/mnt/gguf/r9v/bench/v31val/slots-smoke'
open(out + '-base.args', 'w').write('\n'.join(a) + '\n')
open(out + '-kvc.args', 'w').write('\n'.join(a + ['--n-cpu-kv-cells', '49152']) + '\n')
open(out + '-kvl.args', 'w').write('\n'.join(a + ['-nckvl', os.environ.get('K9_KVL', '8')]) + '\n')
PY
done
for b in "$@"; do
  for f in $BASES; do
    src=$(basename $f .args)
    for v in ${K9_VARIANTS:-base kvc kvl}; do
      echo "### $b $src $v"
      AB_NOREV=1 bash ab.sh $b v31val/k9-$src-$v.args X=0 2>&1 | grep -v AB_DONE
      grep -E 'GGML_ASSERT|GGML_ABORT|ROCm error|host cells|cpu-kv|n_cpu_kv' ab.log | cut -c1-200 | sort | uniq -c | head -4
    done
  done > k9-$b.log 2>&1
done
echo K9_DONE >> k9-$b.log
