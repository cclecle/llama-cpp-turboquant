#!/bin/bash
# h7-hangbisect.sh [build, default v26] : which component the Qwen3.5-122B :XL GPU hang needs (2026-10-11: with MTP
# n-max 3 / p-min 0, the 32k prompt and 2,048-token answers, a GPU kernel never completes mid-decode, both GPUs ~90%
# busy, on v25 and v26, 3 of 4 loads). Per setting N_LOADS loads (default 2) of 3 client-like requests (flashnext.sh,
# like p1-pooled.sh), with hangwatch.sh running (it kills a hung server after 150 s idle and logs HANG to hangwatch.log):
# a setting without HANG lines while the baseline hangs points at the component it switches off.
# Stops production, leaves it stopped. Needs: systemd-run --unit=hangwatch bash hangwatch.sh
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v26}; a=q35-xl-final.args
awk 'p { $0 = 0; p = 0 } /^--moe-cache-slots$/ { p = 1 } 1' $a > q35-xl-final-noslots.args
ctx=$(grep -A1 -- '--ctx-size' $a | tail -1); ub=$(grep -A1 -- '--ubatch-size' $a | tail -1)
n=0
for s in "X=0|$a" "GGML_CUDA_ALLREDUCE=internal|$a" "GGML_CUDA_DISABLE_GRAPHS=1|$a" "GGML_CUDA_COARSE_HEAD=0|$a" "X=0|q35-xl-final-noslots.args"; do
  e=${s%%|*}; args=${s#*|}
  for l in $(seq 1 ${N_LOADS:-2}); do
    n=$((n + 1)); h0=$(grep -c HANG hangwatch.log 2>/dev/null || echo 0)
    env BENCH_RUNS=3 BENCH_NONCE=1 BENCH_CACHE_PROMPT=1 BENCH_SERVER_SAMPLING=1 FN_CTX=$ctx FN_UB=$ub FN_ENV="$e" \
      FN_ARGS=$args FN_TAG=-h7-$n bash flashnext.sh $b > h7-$n.out 2>&1
    h1=$(grep -c HANG hangwatch.log 2>/dev/null || echo 0)
    echo "load $n: $e $args: $([ "$h1" -gt "$h0" ] && echo HANG || echo ok), $(grep -c "\"$b-h7-$n\"" results.jsonl) requests done"
  done
done
echo H7_DONE
