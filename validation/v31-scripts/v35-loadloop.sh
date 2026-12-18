#!/bin/bash
# v35-loadloop.sh <build> <args file> <loads> <tag> [env] : load a model <loads> times (page cache warm), time to /health,
# then one greedy answer whose md5 must be the same on every load (a wrong upload shows there). A load of more than
# LL_MAX seconds (default 300) is a hang: gdb stacks to v31val/hang-<date>.txt, the process is killed by PID and
# the loop goes on. Log v31val/loadloop-<tag>.log, ends with LOADLOOP_DONE. Production must be stopped.
cd /mnt/cache/bench
W=v31val
mapfile -t A < $2
for i in $(seq 1 $3); do
  t0=$(date +%s%3N)
  env ${5:-X=0} HIP_VISIBLE_DEVICES=0,1 setsid /opt/llamacpp/llama-cpp-mine-$1/build3/bin/llama-server "${A[@]}" --host 127.0.0.1 --port 8097 > $W/loadloop-$4.srv 2>&1 &
  P=$!; st=ok
  until curl -sf -m 5 -o /dev/null http://127.0.0.1:8097/health; do
    kill -0 $P 2>/dev/null || { st=died; break; }
    if [ $(($(date +%s%3N) - t0)) -gt $((${LL_MAX:-300} * 1000)) ]; then
      st=HANG; timeout 120 gdb -p $P -batch -ex 'thread apply all bt 25' > $W/hang-$(date +%Y%m%d-%H%M%S).txt 2>/dev/null; break
    fi
    sleep 0.5
  done
  t=$(($(date +%s%3N) - t0))
  m=-
  [ $st = ok ] && m=$(curl -s -m 300 http://127.0.0.1:8097/completion -H 'Content-Type: application/json' -d '{"prompt":"The history of the printing press begins","n_predict":96,"temperature":0}' |
    python3 -c 'import hashlib,json,sys; print(hashlib.md5(json.load(sys.stdin)["content"].encode()).hexdigest()[:8])')
  echo "load $i $st $t ms md5 $m"
  if [ $st = HANG ]; then kill -KILL $P; else kill -TERM $P 2>/dev/null; fi
  for k in $(seq 1 60); do kill -0 $P 2>/dev/null || break; sleep 0.5; done; kill -KILL $P 2>/dev/null; sleep 2
done > $W/loadloop-$4.log 2>&1
echo LOADLOOP_DONE >> $W/loadloop-$4.log
