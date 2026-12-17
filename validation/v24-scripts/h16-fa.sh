#!/bin/bash
# h16-fa.sh [build, default v24dev] [N_LOADS, default 6] : the GPU hang is a FLASH_ATTN_EXT launch that never ends on one card (h15 breadcrumb: head 256, 16 q heads per card, a 4-token verify, n_kv 34048, q8_0 KV; the other card waits in the all-reduce). Fork-specific suspects on that path: the native q8_0 K/V read in the mma kernel (GGML_CUDA_FA_KV_NATIVE=0: convert to f16 first) and the derived kq mask (LLAMA_KQ_MASK_DERIVED=0).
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
tag=h16$(date +%H%M); n=0
for s in "GGML_CUDA_FA_KV_NATIVE=0|$base" "LLAMA_KQ_MASK_DERIVED=0|$base"; do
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
echo H16_DONE
