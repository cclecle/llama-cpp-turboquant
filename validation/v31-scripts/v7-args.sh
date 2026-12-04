#!/bin/bash
# v7-args.sh <build> <SINGLEGPU|DUALGPU> <rung id>... : the exact child args of production rungs, taken from a scratch
# router (port 20099, the unit's flags) of <build> on a COPY of /opt/llamacpp-config (v31val/store). Prints the model
# count of the preset (an unknown key aborts the whole router) and writes v31val/v7-<id with : as ->.args per rung
# (host / port / alias dropped). The child starts loading: one GPU job at a time; production must be stopped.
cd /mnt/gguf/r9v/bench
b=$1; g=$2; shift 2
B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin
W=/mnt/gguf/r9v/bench/v31val
mkdir -p $W/slots-router; rm -rf $W/store; cp -a /opt/llamacpp-config $W/store; rm -rf $W/store/.git
pgrep -x llama-server > /dev/null && { echo "a llama-server is running"; exit 1; }
if [ $g = SINGLEGPU ]; then
  dev=0; flags="-t 8 -tb 8 --cpu-range 0-7 --cpu-strict 1 --cpu-range-batch 0-7 --cpu-strict-batch 1"
else
  dev=0,1; flags="--cpu-mask 3f3f --cpu-strict 1 --cpu-mask-batch 3f3f --cpu-strict-batch 1"
fi
HIP_VISIBLE_DEVICES=$dev LD_LIBRARY_PATH=$B setsid $B/llama-server --host 127.0.0.1 --port 20099 --models-preset $W/store/$g/main.ini \
  --models-max 1 --sleep-idle-seconds 1800 --slot-save-path $W/slots-router --slots --no-models-autoload $flags > $W/v7-router-$b-$g.log 2>&1 &
R=$!
for i in $(seq 1 60); do curl -sf http://127.0.0.1:20099/health >/dev/null 2>&1 && break; kill -0 $R 2>/dev/null || break; sleep 1; done
echo "### $b $g: $(curl -s http://127.0.0.1:20099/models | python3 -c 'import json,sys; print(len(json.load(sys.stdin)["data"]), "models")' 2>&1 | tail -1)"
kill -0 $R 2>/dev/null || { echo "router died:"; tail -5 $W/v7-router-$b-$g.log | cut -c1-300; exit 1; }
for id in "$@"; do
  curl -s -X POST http://127.0.0.1:20099/models/load -H 'Content-Type: application/json' -d "{\"model\": \"$id\"}" > /dev/null
  for i in $(seq 1 60); do grep -aq "spawning server instance with name=$id " $W/v7-router-$b-$g.log && break; sleep 1; done
  sleep 2
  python3 - $W/v7-router-$b-$g.log "$id" $W/v7-$(echo $id | tr ':' '-').args <<'PY'
import re, sys
log, name, out = sys.argv[1:4]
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
clean, skip = [], False
for x in args[1:]:
    if skip:
        skip = False; continue
    if x in ('--host', '--port', '--alias'):
        skip = True; continue
    clean.append(x)
open(out, 'w').write('\n'.join(clean) + '\n')
print('  %s: %d args -> %s' % (name, len(clean), out))
PY
  curl -s -X POST http://127.0.0.1:20099/models/unload -H 'Content-Type: application/json' -d "{\"model\": \"$id\"}" > /dev/null
  for i in $(seq 1 40); do [ "$(pgrep -x llama-server | wc -l)" -le 1 ] && break; sleep 1; done
  sleep 3
done
kill -TERM -- -$R; sleep 5; kill -KILL -- -$R 2>/dev/null; sleep 2
echo V7ARGS_DONE
