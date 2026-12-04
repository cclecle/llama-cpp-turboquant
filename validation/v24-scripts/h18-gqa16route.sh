#!/bin/bash
# h18-gqa16route.sh [build, default v24dev] [N_LOADS, default 6] : the GPU hang is a 4-query GQA-16 FLASH_ATTN_EXT (<4,8> stream-k) that never ends in the full system (alone it never hangs, even replaying the captured inputs with peer writes); route those verify batches to the (1,16) kernel (GGML_HIP_FA_GQA16_MAX_Q=8).
# (v24dev = v26 + FILL instead of SCALE-by-0 for the meta all-reduce's idle slices and the recurrent zero cell): the
# failing profile (MTP n-max 3 / p-min 0 + n-gram drafters) still hangs a GPU queue mid-decode in ~1 load of 3, both
# GPUs 100% busy, rocgdb cannot even suspend the queue. Per setting N loads of 3 client-like requests, hangwatch.sh
# running: (1) GGML_CUDA_ALLREDUCE=internal (our P2P all-reduce instead of RCCL), (2) no expert cache slots,
# (3) GGML_CUDA_DISABLE_GRAPHS=1. Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v24dev}; base=q35-xl-final-with-ngram.args
awk 'p { $0 = 0; p = 0 } /^--moe-cache-slots$/ { p = 1 } 1' $base > $base.noslots
ctx=$(grep -A1 -- '--ctx-size' $base | tail -1); ub=$(grep -A1 -- '--ubatch-size' $base | tail -1)
tag=h18$(date +%H%M); n=0
for s in "GGML_HIP_FA_GQA16_MAX_Q=8|$base"; do
  e=${s%%|*}; args=${s#*|}
  for l in $(seq 1 ${2:-6}); do
    n=$((n + 1)); h0=$(grep -c HANG hangwatch.log 2>/dev/null || echo 0)
    env BENCH_RUNS=3 BENCH_NONCE=1 BENCH_CACHE_PROMPT=1 BENCH_SERVER_SAMPLING=1 FN_CTX=$ctx FN_UB=$ub FN_ENV="$e" \
      FN_ARGS=$args FN_TAG=-$tag-$n bash flashnext.sh $b > $tag-$n.out 2>&1
    h1=$(grep -c HANG hangwatch.log 2>/dev/null || echo 0)
    tps=$(python3 -c "
import json
r = [json.loads(l) for l in open('results.jsonl') if '\"$b-$tag-$n-r' in l]
print(' '.join('%.0f' % d['decode_tps'] if d.get('decode_tps') is not None else 'x' for d in r[-3:]))")
    echo "load $n: $e $args: $([ "$h1" -gt "$h0" ] && echo HANG || echo no-hang), decode t/s: $tps"
  done
done
echo H18_DONE
