#!/bin/bash
# a2-rungs.sh [build, default v24dev] : the expert cache on every Flash-Next rung (f1: :XL 36 GiB + no cache 52.1 t/s ->
# 30.6 GiB + 48 slots 67.7 t/s, same prefill, peak -0.5 GB). Each rung's hot set shrinks by 5.4 GiB (what 48 slots and
# the 0.5 GB margin gain measured on :XL) and gets moe-cache-slots = 48. A candidate preset file in a copy of the
# config store; a scratch router (port 20099, llamacpp-both's flags) spawns each rung and its exact args are taken from
# the router log; then flashnext.sh with them like a client (the 32k prompt, 2,048 tokens; FN_IMAGE=1 for the VISION
# rungs: the encoder's peak on card 0). Prints peak VRAM per card, prefill and decode per rung. Stops production,
# leaves it stopped; the store itself is not touched.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v24dev}
B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin
T=/opt/llamacpp/llama-cpp-mine-$b/scripts/fleet/moe_hotset.py
M=/mnt/gguf/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf
CAT=/mnt/gguf/r9v/src/packages/placements/qwen38-flash-next/ud-iq4-xs/dual-r9700/wmma-prefill-r2/qualified-128k-r9/catalog.json
H=/opt/llamacpp-config/DUALGPU/hot
# A2_MAP="from=to ...": the hot-set file names (in hot/) the candidate swaps, default the 2026-10-10 cache step
# (uniform 36/40/35/38.7 -> 30.6/34.6/29.6/33.3); a target named *-census.txt is made from census-fn-AB.txt (greedy)
MAP=${A2_MAP:-36g-uniform=30.6g-uniform 40g-uniform=34.6g-uniform 35g-uniform=29.6g-uniform 38.7g-uniform=33.3g-uniform}
for pair in $MAP; do
  to=${pair#*=}; G=${to%%g-*}; kind=${to#*g-}; G=${G##*|}
  f=$H/Qwen3.8-Flash-Next-$to.txt
  [ -f $f ] && continue
  if [ $kind = census ]; then
    cat census-fn-A.txt census-fn-B.txt > census-fn-AB.txt
    /root/venv/bin/python $T --model $M --counts census-fn-AB.txt --budget-gib $G --policy greedy -o $f 2>&1 | tail -1
    continue
  fi
  /root/venv/bin/python $T --model $M --counts $CAT --eval heldout:$CAT \
    --budget-gib $G --policy uniform -o $H/Qwen3.8-Flash-Next-${G}g-uniform.txt 2>&1 | tail -1
done
W=/root/work-$(date +%Y%m%d)/a2; rm -rf $W; mkdir -p $W
cp -a /opt/llamacpp-config $W/store
python3 - $W/store/DUALGPU/Qwen3.8-Flash-Next.ini "$MAP" <<'PY'
import re, sys
p = sys.argv[1]
# "from=to" for every rung, "Section|from=to" for one rung only (e.g. Qwen3.8-Flash-Next:M:VISION|30.6g-uniform=32.5g-census)
new = dict(x.split('=') for x in sys.argv[2].split())
lines = open(p).read().split('\n')
out = []
sec = ''
for i, line in enumerate(lines):
    if line.startswith('['):
        sec = line.strip('[]')
    m = re.match(r'^(moe-hot-experts = .*Qwen3\.8-Flash-Next-)([0-9.]+g-[a-z]+)(\.txt)$', line)
    if m:
        out.append(m.group(1) + new.get(sec + '|' + m.group(2), new.get(m.group(2), m.group(2))) + m.group(3))
        if i + 1 >= len(lines) or not lines[i + 1].startswith('moe-cache-slots'):
            out.append('moe-cache-slots = 48')
        continue
    out.append(line)
open(p, 'w').write('\n'.join(out))
PY
grep -nE "^\[|moe-hot-experts|moe-cache-slots" $W/store/DUALGPU/Qwen3.8-Flash-Next.ini
HIP_VISIBLE_DEVICES=0,1 LD_LIBRARY_PATH=$B setsid $B/llama-server --host 127.0.0.1 --port 20099 --models-preset $W/store/DUALGPU/main.ini \
  --models-max 1 --no-models-autoload --slots --cpu-mask 3f3f --cpu-strict 1 --cpu-mask-batch 3f3f --cpu-strict-batch 1 > $W/router.log 2>&1 &
R=$!
for i in $(seq 1 60); do curl -sf http://127.0.0.1:20099/health >/dev/null 2>&1 && break; sleep 1; done
for rung in ${A2_RUNGS:-XL L M S XL:VISION L:VISION M:VISION S:VISION}; do
  id=Qwen3.8-Flash-Next:$rung; tag=$(echo $rung | tr ':' '-')
  curl -s -X POST http://127.0.0.1:20099/models/load -H 'Content-Type: application/json' -d "{\"model\": \"$id\"}" > /dev/null
  for i in $(seq 1 60); do grep -aq "spawning server instance with name=$id " $W/router.log && break; sleep 1; done
  sleep 2
  python3 - $W/router.log "$id" a2-$tag.args <<'PY'
import re, sys
log, name, out = sys.argv[1:4]
j = open(log, errors='ignore').read().splitlines()
idx = [i for i, l in enumerate(j) if 'spawning server instance with name=' + name + ' ' in l]
k = [x for x in range(idx[-1], idx[-1] + 5) if 'with args:' in j[x]][0]
args = []
for l in j[k + 1:k + 400]:
    m = re.match(r'^.*load:\s{3,}(\S.*)$', l)
    if not m:
        break
    args.append(m.group(1).strip())
clean, skip = [], False
for x in args[1:]:
    if skip:
        skip = False; continue
    if x in ('--host', '--port', '--alias'):
        skip = True; continue
    clean.append(x)
open(out, 'w').write('\n'.join(clean) + '\n')
PY
  curl -s -X POST http://127.0.0.1:20099/models/unload -H 'Content-Type: application/json' -d "{\"model\": \"$id\"}" > /dev/null
  sleep 12
  ctx=$(grep -A1 -- '--ctx-size' a2-$tag.args | tail -1)
  img=0; [[ $rung == *VISION ]] && img=1
  echo "### $id ctx $ctx $(grep -A1 -- '--moe-hot-experts' a2-$tag.args | tail -1 | xargs basename) slots $(grep -A1 -- '--moe-cache-slots' a2-$tag.args | tail -1); loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
  # the router is idle (model unloaded) while flashnext.sh runs the rung on port 8090
  BENCH_NONCE=1 BENCH_CACHE_PROMPT=1 BENCH_SERVER_SAMPLING=1 FN_CTX=$ctx FN_IMAGE=$img FN_ARGS=a2-$tag.args FN_TAG=-a2${A2_TAG:-}-$tag \
    bash flashnext.sh $b 2>&1 | grep -E 'load:|died|memory:|image'
  python3 step_ms.py $b-a2${A2_TAG:-}-$tag results.jsonl | grep -v '^arm'
done
kill -TERM -- -$R 2>/dev/null; sleep 5; kill -KILL -- -$R 2>/dev/null
echo "candidate preset: $W/store/DUALGPU/Qwen3.8-Flash-Next.ini"
echo A2_DONE
