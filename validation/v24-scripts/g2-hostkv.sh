#!/bin/bash
# g2-hostkv.sh [build, default v24dev] : is the chopped 122B verify pass (h1: 337 host syncs per step, Flash-Next runs
# its verify as one unbroken sequence) caused by the host KV options Flash-Next does not use? One client-like run each
# (flashnext.sh, the 32k prompt, 2,048 tokens), production :XL (rung-ub4096-h40.args, ub 4096 as shipped, 8 cache slots,
# 262k ctx), GGML_CUDA_GRAPH_STATS on:
#   P = production (--n-cpu-kv-cells 65536, --spec-draft-cpu-kv-cells on)
#   K = --n-cpu-kv-cells 0
#   D = --spec-draft-cpu-kv-cells off
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v24dev}
python3 - <<'PY'
a = open('rung-ub4096-h40.args').read().split('\n')
def variant(name, sets):
    out, i = [], 0
    while i < len(a):
        if a[i] in sets:
            out += [a[i], sets[a[i]]]; i += 2; continue
        out.append(a[i]); i += 1
    open('g2-%s.args' % name, 'w').write('\n'.join(x for x in out if x != '') + '\n')
variant('P', {})
variant('K', {'--n-cpu-kv-cells': '0'})
variant('D', {'--spec-draft-cpu-kv-cells': 'off'})
PY
for v in P K D; do
  echo "### $v loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
  BENCH_NONCE=1 BENCH_CACHE_PROMPT=1 BENCH_SERVER_SAMPLING=1 FN_CTX=262144 FN_UB=4096 \
    FN_ENV="GGML_CUDA_MOE_CACHE_SLOTS=8 GGML_CUDA_GRAPH_STATS=20000" FN_ARGS=g2-$v.args FN_TAG=-g2-$v \
    bash flashnext.sh $b 2>&1 | grep -E 'load:|died|memory:'
  grep -a -A12 'cuda graph stats ROCm0' $b-g2-$v.log | tail -13 | cut -c1-200
done
python3 step_ms.py $b-g2- results.jsonl
echo G2_DONE
