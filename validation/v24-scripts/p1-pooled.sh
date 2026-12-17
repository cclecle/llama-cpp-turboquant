#!/bin/bash
# p1-pooled.sh <build> <args file> <tag> <env A> <env B> : A/B of a change that alters the text (draft decisions,
# rounding), measured like a client (flashnext.sh: prompt caching, a random first word per request, the preset's
# sampling, the 32k prompt, 2,048 tokens), P1_RUNS requests per load (default 3), loads A B B A, pooled per arm:
# decode t/s (pooled tokens / pooled time), ms/step and tok/step. The args' own context and ubatch are kept.
# Use X=0 for "no extra env". P1_ARGS_B / P1_BUILD_B: another args file / build for arm B. The pooling matches
# "-p1-<tag>-" in the labels of results.jsonl whatever the build, so use a tag no earlier run used.
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=$1; args=$2; tag=$3; envA=$4; envB=$5
argsB=${P1_ARGS_B:-$args} # P1_ARGS_B: another args file for arm B (a profile change)
bB=${P1_BUILD_B:-$b}       # P1_BUILD_B: another build for arm B (e.g. upstream master)
n=0
for arm in A B B A; do
  n=$((n + 1)); e=$envA; a=$args; bb=$b; [ $arm = B ] && e=$envB && a=$argsB && bb=$bB
  ctx=$(grep -A1 -- '--ctx-size' $a | tail -1); ub=$(grep -A1 -- '--ubatch-size' $a | tail -1)
  echo "### $arm ($e, $a) #$n loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
  env BENCH_RUNS=${P1_RUNS:-3} BENCH_NONCE=1 BENCH_CACHE_PROMPT=1 BENCH_SERVER_SAMPLING=1 FN_CTX=$ctx FN_UB=$ub FN_ENV="$e" \
    FN_ARGS=$a FN_TAG=-p1-$tag-$arm$n bash flashnext.sh $bb 2>&1 | grep -E 'load:|died|memory:'
done
python3 - -p1-$tag- <<'PY'
import collections, json, sys
pre = sys.argv[1]
agg = collections.defaultdict(lambda: [0, 0.0, 0, 0, 0.0])
for line in open('results.jsonl'):
    d = json.loads(line)
    lab = d.get('label', '')
    if pre not in lab:  # <build>-p1-<tag>-<arm><n>: the arms may run different builds
        continue
    arm = lab[lab.index(pre) + len(pre)]; s = d['server']; a = agg[arm]
    a[0] += s['predicted_n']; a[1] += s['predicted_ms']; a[2] += s['predicted_n'] - s['draft_n_accepted']; a[3] += 1; a[4] += d['prefill_tps']
for arm, (n, ms, steps, runs, pp) in sorted(agg.items()):
    print('arm %s: %d runs, decode %.2f t/s pooled, %.1f ms/step, %.2f tok/step, prefill %.0f t/s' % (
        arm, runs, 1000 * n / ms, ms / steps, n / steps, pp / runs))
PY
echo P1_DONE
