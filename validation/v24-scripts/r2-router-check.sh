#!/bin/bash
# r2-router-check.sh <store copy> [build, default v27] : before a cutover, a scratch router (port 20099) of the build on a
# COPY of the config store: (1) both main.ini parse (the /models count per router: an unknown key aborts the whole
# router), (2) each rung in R2_RUNGS is spawned and its exact args (router log) are compared with the bench args it was
# measured with (R2_RUNGS="<model:rung>=<bench args file> ..."): every flag and value must match, in any order.
# Stops production, leaves it stopped; the store itself is not touched.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
S=${1:?store copy}; b=${2:-v27}; B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin
for g in SINGLEGPU DUALGPU; do
  HIP_VISIBLE_DEVICES=0,1 LD_LIBRARY_PATH=$B setsid $B/llama-server --host 127.0.0.1 --port 20099 --models-preset $S/$g/main.ini \
    --models-max 1 --no-models-autoload --slots --sleep-idle-seconds 1800 --slot-save-path /mnt/cache     --cpu-mask 3f3f --cpu-strict 1 --cpu-mask-batch 3f3f --cpu-strict-batch 1 > r2-$g.log 2>&1 &   # llamacpp-both's flags
  R=$!
  for i in $(seq 1 60); do curl -sf http://127.0.0.1:20099/health >/dev/null 2>&1 && break; kill -0 $R 2>/dev/null || break; sleep 1; done
  echo "### $g: $(curl -s http://127.0.0.1:20099/models | python3 -c 'import json,sys; print(len(json.load(sys.stdin)["data"]), "models")' 2>&1)"
  [ $g = SINGLEGPU ] && { kill -TERM -- -$R; sleep 5; kill -KILL -- -$R 2>/dev/null; sleep 2; continue; }
  for pair in ${R2_RUNGS:-}; do
    id=${pair%%=*}; ref=${pair#*=}
    curl -s -X POST http://127.0.0.1:20099/models/load -H 'Content-Type: application/json' -d "{\"model\": \"$id\"}" > /dev/null
    for i in $(seq 1 60); do grep -aq "spawning server instance with name=$id " r2-$g.log && break; sleep 1; done
    sleep 2
    python3 - r2-$g.log "$id" $ref <<'PY'
import re, sys
log, name, ref = sys.argv[1:4]
j = open(log, errors='ignore').read().splitlines()
idx = [i for i, l in enumerate(j) if 'spawning server instance with name=' + name + ' ' in l]
if not idx:
    print('  %s: NOT SPAWNED' % name); sys.exit()
k = [x for x in range(idx[-1], idx[-1] + 5) if 'with args:' in j[x]][0]
args = []
for l in j[k + 1:k + 400]:
    m = re.match(r'^.*load:\s{3,}(\S.*)$', l)
    if not m:
        break
    args.append(m.group(1).strip())
def pairs(a):
    out, i = set(), 0
    while i < len(a):
        if a[i].startswith('-') and i + 1 < len(a) and not (a[i + 1].startswith('--') or re.match(r'^-[a-zA-Z]', a[i + 1])):
            out.add((a[i], a[i + 1])); i += 2
        else:
            out.add((a[i],)); i += 1
    return out
skip = {'--host', '--port', '--alias'}
got = {p for p in pairs(args[1:]) if p[0] not in skip}
want = {p for p in pairs([x for x in open(ref).read().split('\n') if x.strip()]) if p[0] not in skip}
print('  %s vs %s: %s' % (name, ref, 'IDENTICAL' if got == want else 'DIFF only-router %s only-bench %s' % (sorted(got - want), sorted(want - got))))
PY
    curl -s -X POST http://127.0.0.1:20099/models/unload -H 'Content-Type: application/json' -d "{\"model\": \"$id\"}" > /dev/null
    sleep 12
  done
  kill -TERM -- -$R; sleep 5; kill -KILL -- -$R 2>/dev/null; sleep 2
done
echo R2_DONE
