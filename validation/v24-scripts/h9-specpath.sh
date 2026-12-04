#!/bin/bash
# h9-specpath.sh [build, default v26] : h8 showed the Qwen3.5-122B :XL garbage ('/' x 2,048, md5 38b11fab) / GPU hang needs
# MTP n-max 3 / p-min 0 on the 32k prompt (n-max 4 / p-min 0.8 clean). A draft longer than n_rs_seq (= MTP n-max: the
# delta-net rollback snapshots) takes the server's full speculative checkpoint path (save / restore the partial state)
# instead of the snapshot rollback; the n-gram drafters (ngram-mod up to 64 tokens, ngram-map-k4v 12) make such drafts.
# (1) n-max 3 / p-min 0 MTP only (no n-gram drafters); (2) n-max 4 / p-min 0 with them. N_LOADS loads each (default 2),
# 3 client-like requests per load, hangwatch.sh running. Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v26}
awk 'p { $0 = "draft-mtp"; p = 0 } /^--spec-type$/ { p = 1 } 1' q35-xl-final.args > q35-xl-final-mtponly.args
awk 'p { $0 = 4; p = 0 } /^--spec-draft-n-max$/ { p = 1 } 1' q35-xl-final.args > q35-xl-final-n4p0.args
n=0
for args in q35-xl-final-mtponly.args q35-xl-final-n4p0.args; do
  ctx=$(grep -A1 -- '--ctx-size' $args | tail -1); ub=$(grep -A1 -- '--ubatch-size' $args | tail -1)
  for l in $(seq 1 ${N_LOADS:-2}); do
    n=$((n + 1)); h0=$(grep -c HANG hangwatch.log 2>/dev/null || echo 0)
    env BENCH_RUNS=3 BENCH_NONCE=1 BENCH_CACHE_PROMPT=1 BENCH_SERVER_SAMPLING=1 FN_CTX=$ctx FN_UB=$ub \
      FN_ARGS=$args FN_TAG=-h9-$n bash flashnext.sh $b > h9-$n.out 2>&1
    h1=$(grep -c HANG hangwatch.log 2>/dev/null || echo 0)
    tps=$(python3 -c "
import json
r = [json.loads(l) for l in open('results.jsonl') if '\"$b-h9-$n-r' in l]
print(' '.join('%.0f' % d['decode_tps'] if d.get('decode_tps') is not None else 'x' for d in r[-3:]))")
    echo "load $n: $args: $([ "$h1" -gt "$h0" ] && echo HANG || echo no-hang), decode t/s: $tps, last text md5 $(md5sum < $b-h9-$n.answer.txt 2>/dev/null | cut -c1-8)"
  done
done
echo H9_DONE
