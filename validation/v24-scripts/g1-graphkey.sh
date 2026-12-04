#!/bin/bash
# g1-graphkey.sh [build, default v24dev] : one cached graph per (first node, token count) vs per first node
# (GGML_CUDA_GRAPH_KEY_TOKENS=0), A B B A per model, measured like a client (flashnext.sh: prompt caching on, a random
# first word per request, the preset's sampling, the 32k prompt, 2,048 tokens), production :XL rungs:
#   Qwen3.5-122B: rung-ub4096-h40.args (the shipped :XL: census 40 GiB, ub 4096) + 8 cache slots, 262k ctx
#   Flash-Next:   fn-prod-xl.args (the router's :XL spawn: MTP n-max 3 + n-gram drafters), 262k ctx
# A = key by first node (before), B = by token count. step_ms.py per model; loadavg per run.
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v24dev}
run() { # <model tag> <args> <arm> <n> <extra env>
  E="X=0"; [ $3 = A ] && E="GGML_CUDA_GRAPH_KEY_TOKENS=0"
  echo "### $1 $3$4 loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
  BENCH_NONCE=1 BENCH_CACHE_PROMPT=1 BENCH_SERVER_SAMPLING=1 FN_CTX=262144 FN_ENV="$E $5" FN_ARGS=$2 FN_TAG=-g1-$1-$3$4 \
    bash flashnext.sh $b 2>&1 | grep -E 'load:|died|memory:'
}
n=0; for arm in A B B A; do n=$((n + 1)); run q35 rung-ub4096-h40.args $arm $n GGML_CUDA_MOE_CACHE_SLOTS=8; done
n=0; for arm in A B B A; do n=$((n + 1)); run fn fn-prod-xl.args $arm $n; done
python3 step_ms.py $b-g1-q35- results.jsonl
python3 step_ms.py $b-g1-fn- results.jsonl
echo G1_DONE
