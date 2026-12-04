#!/bin/bash
# l2-proxywarm.sh <args file> [build, default v29] : a cold load of a tiered model while another process does what
# llamacpp-ha's mmap_manager does on a model swap (mmap_mng "mmap": map every shard of the GGUF in the proxy process,
# ACCESS_COPY, read it through in 64 MiB chunks, keep the mapping). Same loads as l1-loadtime.sh (discard on): alone,
# then with the warm-up started together with the load, then alone again. Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both llamacpp-ha; sleep 5
A=${1:?args file}; b=${2:-v29}; B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin
mapfile -t ARGS < $A
M=$(grep -A1 -- '--model$' $A | tail -1)
load() { # <tag> <warm 0/1>
  local tag=$1 warm=$2 W=
  if [ $warm = 1 ]; then
    python3 - "$M" > l2-$tag-warm.log 2>&1 <<'PY' &
import mmap, os, re, sys, time
p = sys.argv[1]
m = re.match(r'^(.*)-(\d{5})-of-(\d{5})\.gguf$', p)
shards = [f'{m[1]}-{i:05d}-of-{m[3]}.gguf' for i in range(1, int(m[3]) + 1)] if m else [p]
t0 = time.time(); keep = []
for s in shards:
    fd = os.open(s, os.O_RDONLY)
    mm = mmap.mmap(fd, 0, access=mmap.ACCESS_COPY)
    keep.append((mm, fd))
    while mm.read(64 << 20):
        pass
print('warm-up read through %d shards in %.1f s' % (len(shards), time.time() - t0), flush=True)
time.sleep(100000)
PY
    W=$!
  fi
  HIP_VISIBLE_DEVICES=0,1 setsid $B/llama-server "${ARGS[@]}" --host 127.0.0.1 --port 8090 > l2-$tag.log 2>&1 &
  local SRV=$! t0=$(date +%s.%N)
  until curl -sf -o /dev/null http://127.0.0.1:8090/health; do
    kill -0 $SRV 2>/dev/null || { echo "$tag: server died"; tail -5 l2-$tag.log; break; }
    sleep 0.5
  done
  printf '%-14s load %6.1f s  %s\n' "$tag" "$(awk -v a="$(date +%s.%N)" -v b="$t0" 'BEGIN{print a - b}')" "$(cat l2-$tag-warm.log 2>/dev/null)"
  kill -TERM -- -$SRV; sleep 10; kill -KILL -- -$SRV 2>/dev/null
  [ -n "$W" ] && { kill $W; wait $W 2>/dev/null; }
  sleep 5
}
load alone-1 0
load with-warmup 1
load alone-2 0
echo L2_DONE
