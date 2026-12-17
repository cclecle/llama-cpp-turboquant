#!/bin/bash
# f9-fill.sh <tag> <build> [env ...] : prefill speed against cache fill on Flash-Next :XL no-spec (ctx 262144): one conversation on one load, each turn adds a user message on top of the cached turns (f9_fill.py); the measured turns add a fixed chunk (F9_CHUNK tokens, default 8192) at fills of about 8k, 32k, 100k and 200k tokens (F9_FILLS). Output f9-<tag>.log (one line per turn: fill, new tokens, t/s, VRAM). F9_TRACE=1: under rocprofv3 --kernel-trace into prof-f9-<tag>/, then k13_fill.py gives the attention kernel time per ubatch of each turn. F9_ARGS: another args file. One GPU job at a time; production must already be stopped.
cd /mnt/cache/bench
tag=$1; b=$2; shift 2
pgrep -a llama-server && { echo "a llama-server is running"; exit 1; }
mapfile -t A < ${F9_ARGS:-fn-xl-final-nospec.args}
out=prof-f9-$tag
pre=()
if [ -n "${F9_TRACE:-}" ]; then
  rm -rf $out; mkdir -p $out
  pre=(rocprofv3 --kernel-trace --output-format csv -d $out -o trace --)
fi
env "${@:-X=0}" HIP_VISIBLE_DEVICES=0,1 setsid "${pre[@]}" /opt/llamacpp/llama-cpp-mine-$b/build3/bin/llama-server "${A[@]}" --host 127.0.0.1 --port 8090 > f9-$tag.server.log 2>&1 &
SRV=$!
until curl -sf -o /dev/null http://127.0.0.1:8090/health; do
  kill -0 $SRV 2>/dev/null || { echo "server died"; tail -5 f9-$tag.server.log; exit 1; }; sleep 2
done
python3 f9_fill.py ${F9_CHUNK:-8192} ${F9_FILLS:-8192 32768 100000 200000} > f9-$tag.log 2>&1
kill -TERM -- -$SRV; sleep 15; kill -KILL -- -$SRV 2>/dev/null; sleep 3
[ -n "${F9_TRACE:-}" ] && python3 k13_fill.py $out f9-$tag.log >> f9-$tag.log 2>&1
echo F9_DONE >> f9-$tag.log
