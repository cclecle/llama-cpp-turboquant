#!/bin/bash
# f1-fncache.sh [build, default v24dev] : the expert cache in the Flash-Next presets. A slot holds one expert per layer,
# ~116 MB (0.108 GiB) over both cards, so at the rung's VRAM the slots are paid for out of the hot set:
#   h36s0 = production :XL (36 GiB, no cache), h35s8, h34.3s16, h32.5s32, h30.6s48, h28.8s64 (experts moved to RAM pay the slots)
# :XL args from the router (fn-prod-xl.args: 262k, ub 1408, MTP n-max 3 + n-gram drafters), hot set files made from
# R9V's catalog (as the 36 GiB one), cache via --moe-cache-slots. Measured like a client (flashnext.sh: prompt caching,
# a random first word per request, the preset's sampling, the 32k prompt, 2,048 tokens), 2 requests pooled each, peak
# VRAM per card. F1_HOT / F1_ARMS ("GiB:slots[:census] ...") / F1_TAG: other hot sets, arms and label. Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v24dev}
T=/opt/llamacpp/llama-cpp-mine-$b/scripts/fleet/moe_hotset.py
M=/mnt/gguf/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf
CAT=/mnt/gguf/r9v/src/packages/placements/qwen38-flash-next/ud-iq4-xs/dual-r9700/wmma-prefill-r2/qualified-128k-r9/catalog.json
H=/opt/llamacpp-config/DUALGPU/hot
for G in ${F1_HOT:-34.3 32.5 30.6 28.8}; do
  [ -f $H/Qwen3.8-Flash-Next-${G}g-uniform.txt ] || /root/venv/bin/python $T --model $M --counts $CAT --eval heldout:$CAT \
    --budget-gib $G --policy uniform -o $H/Qwen3.8-Flash-Next-${G}g-uniform.txt 2>&1 | tail -1
done
for c in ${F1_ARMS:-36:0 35:8 34.3:16 32.5:32 30.6:48 28.8:64}; do
  # an arm is GiB:slots[:kind], kind = uniform (R9V's catalog, default) or census (census-fn-AB.txt, greedy; made here)
  G=${c%%:*}; rest=${c#*:}; S=${rest%%:*}; K=uniform; [ "$rest" != "$S" ] && K=${rest#*:}
  tag=h${G}s$S; [ $K != uniform ] && tag=$tag$K
  if [ $K = census ] && [ ! -f $H/Qwen3.8-Flash-Next-${G}g-census.txt ]; then
    cat census-fn-A.txt census-fn-B.txt > census-fn-AB.txt
    /root/venv/bin/python $T --model $M --counts census-fn-AB.txt --budget-gib $G --policy greedy       -o $H/Qwen3.8-Flash-Next-${G}g-census.txt 2>&1 | tail -1
  fi
  python3 - $H/Qwen3.8-Flash-Next-${G}g-$K.txt $S $tag <<'PY'
import sys
hot, slots, tag = sys.argv[1:4]
a = open('fn-prod-xl.args').read().split('\n'); out, i = [], 0
while i < len(a):
    if a[i] == '--moe-hot-experts':
        out += [a[i], hot]; i += 2; continue
    if a[i] == '--moe-cache-slots':
        i += 2; continue
    out.append(a[i]); i += 1
if slots != '0':
    out += ['--moe-cache-slots', slots]
open('f1-%s.args' % tag, 'w').write('\n'.join(x for x in out if x) + '\n')
PY
  echo "### $tag loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
  BENCH_RUNS=2 BENCH_NONCE=1 BENCH_CACHE_PROMPT=1 BENCH_SERVER_SAMPLING=1 FN_CTX=262144 \
    FN_ARGS=f1-$tag.args FN_TAG=-f1${F1_TAG:-}-$tag bash flashnext.sh $b 2>&1 | grep -E 'load:|died|memory:'
done
python3 - $b "${F1_TAG:-}" <<'PY'
import collections, json, sys
agg = collections.defaultdict(lambda: [0, 0.0, 0, 0, 0.0])
for line in open('results.jsonl'):
    d = json.loads(line)
    if not d.get('label', '').startswith(sys.argv[1] + "-f1" + sys.argv[2] + "-"):
        continue
    s = d['server']; k = d['label'].split('-f1' + sys.argv[2] + '-')[1].rsplit('-r', 1)[0]
    a = agg[k]; a[0] += s['predicted_n']; a[1] += s['predicted_ms']; a[2] += s['predicted_n'] - s['draft_n_accepted']; a[3] += 1
    a[4] += d['prefill_tps']
for k, (n, ms, steps, runs, pp) in agg.items():
    print('%-10s %d runs: decode %.2f t/s pooled, %.2f tok/step, %.1f ms/step, prefill %.0f' % (k, runs, 1000 * n / ms, n / steps, ms / steps, pp / runs))
PY
echo F1_DONE
