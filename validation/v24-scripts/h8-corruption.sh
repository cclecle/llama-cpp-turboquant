#!/bin/bash
# h8-corruption.sh [build, default v26] : Qwen3.5-122B :XL corruption / GPU hang (2026-10-11): with MTP n-max 3 / p-min 0
# and the 32k prompt (q35-xl-final.args) some loads answer 2,048 '/' (md5 38b11fab, ~300 t/s: the n-gram drafts accept
# the garbage) or hang a GPU kernel; the same settings on short prompts (m1 grid) and n-max 4 / p-min 0.8 on 32k prompts
# (q35-xl-vram.args, all campaign) never did. Controls, N_LOADS loads each (default 2), 3 client-like requests per load,
# hangwatch.sh running: (1) q35-xl-vram.args, the old MTP settings; (2) q35-xl-final.args without --spec-draft-ubatch-size
# (the draft context then takes the 32k prompt in 4096-token ubatches, not 32 x 1024). Per load: decode t/s of each
# request (> 150 = garbage), HANG if the watchdog killed it. Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v26}
awk 'skip { skip = 0; next } /^--spec-draft-ubatch-size$/ { skip = 1; next } 1' q35-xl-final.args > q35-xl-final-nodub.args
n=0
for args in q35-xl-vram.args q35-xl-final-nodub.args; do
  ctx=$(grep -A1 -- '--ctx-size' $args | tail -1); ub=$(grep -A1 -- '--ubatch-size' $args | tail -1)
  for l in $(seq 1 ${N_LOADS:-2}); do
    n=$((n + 1)); h0=$(grep -c HANG hangwatch.log 2>/dev/null || echo 0)
    env BENCH_RUNS=3 BENCH_NONCE=1 BENCH_CACHE_PROMPT=1 BENCH_SERVER_SAMPLING=1 FN_CTX=$ctx FN_UB=$ub \
      FN_ARGS=$args FN_TAG=-h8-$n bash flashnext.sh $b > h8-$n.out 2>&1
    h1=$(grep -c HANG hangwatch.log 2>/dev/null || echo 0)
    tps=$(python3 -c "
import json
print(' '.join('%.0f' % json.loads(l)['decode_tps'] for l in open('results.jsonl') if '\"$b-h8-$n-r' in l))")
    echo "load $n: $args: $([ "$h1" -gt "$h0" ] && echo HANG || echo no-hang), decode t/s: $tps"
  done
done
echo H8_DONE
