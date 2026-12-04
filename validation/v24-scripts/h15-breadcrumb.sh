#!/bin/bash
# h15-breadcrumb.sh [build, default v24dev] [max loads, default 8] : the Qwen3.5-122B :XL GPU hang (failing profile: MTP
# n-max 3 / p-min 0 + n-gram drafters) with GGML_CUDA_BREADCRUMB=1 GGML_CUDA_DISABLE_GRAPHS=1: the stream marks every
# node, the server prints "BREADCRUMB: device d stuck ... at graph g node i: <name> (<op>, shape)" after 60 s without
# progress (hangwatch.sh kills at 150 s). Loads of 3 client-like requests until the first hang, then those lines.
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v24dev}; args=q35-xl-final-with-ngram.args
ctx=$(grep -A1 -- '--ctx-size' $args | tail -1); ub=$(grep -A1 -- '--ubatch-size' $args | tail -1)
tag=h15$(date +%H%M)
for n in $(seq 1 ${2:-8}); do
  h0=$(grep -c HANG hangwatch.log 2>/dev/null || echo 0)
  env BENCH_RUNS=3 BENCH_NONCE=1 BENCH_CACHE_PROMPT=1 BENCH_SERVER_SAMPLING=1 FN_CTX=$ctx FN_UB=$ub \
    FN_ENV="GGML_CUDA_BREADCRUMB=1 GGML_CUDA_DISABLE_GRAPHS=1" FN_ARGS=$args FN_TAG=-$tag-$n bash flashnext.sh $b > $tag-$n.out 2>&1
  h1=$(grep -c HANG hangwatch.log 2>/dev/null || echo 0)
  echo "load $n: $([ "$h1" -gt "$h0" ] && echo HANG || echo no-hang)"
  if [ "$h1" -gt "$h0" ]; then
    grep -h 'BREADCRUMB' $b-$tag-$n.log
    break
  fi
done
echo H15_DONE
