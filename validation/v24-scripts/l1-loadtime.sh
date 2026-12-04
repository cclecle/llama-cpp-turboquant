#!/bin/bash
# l1-loadtime.sh <args file> [build, default v29] : where a cold load of a tiered model goes (Qwen3.8-Flash-Next:VHQ, the
# UD-Q5_K_XL file is 147 GiB on a 123 GB box: every load reads it from disk). Loads alternated with the per-tensor mmap
# discard on / off (LLAMA_MMAP_RELEASE=1 / 0, src/llama-model-loader.cpp): time to /health, the load-phase timestamps
# from the log, host RAM low point (MemAvailable) and the page cache high point; then one load under strace counting
# madvise / munmap calls and the time spent in them. Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both llamacpp-ha; sleep 5
A=${1:?args file}; b=${2:-v29}; B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin
mapfile -t ARGS < $A
load() { # <tag> <env> [prefix...]
  local tag=$1 e=$2; shift 2
  env $e HIP_VISIBLE_DEVICES=0,1 setsid "$@" $B/llama-server "${ARGS[@]}" --host 127.0.0.1 --port 8090 > l1-$tag.log 2>&1 &
  local SRV=$! t0=$(date +%s.%N) minavail=999999999 maxcache=0
  until curl -sf -o /dev/null http://127.0.0.1:8090/health; do
    kill -0 $SRV 2>/dev/null || { echo "$tag: server died"; tail -5 l1-$tag.log; return; }
    read a c <<< "$(awk '/MemAvailable/{a=$2} /^Cached/{c=$2} END{print a, c}' /proc/meminfo)"
    [ $a -lt $minavail ] && minavail=$a; [ $c -gt $maxcache ] && maxcache=$c
    sleep 0.5
  done
  local t=$(awk -v a="$(date +%s.%N)" -v b="$t0" 'BEGIN{print a - b}')
  local tens=$(grep -m1 'load_tensors: loading model tensors' l1-$tag.log | awk '{print $1}')
  local kv=$(grep -m1 'llama_kv_cache: KV cache placement' l1-$tag.log | awk '{print $1}')
  printf '%-10s %-22s load %6.1f s (tensor copy from %s to %s, log clock), MemAvailable low %d MiB, page cache high %d MiB\n' \
    "$tag" "$e" "$t" "$tens" "$kv" $((minavail / 1024)) $((maxcache / 1024))
  kill -TERM -- -$SRV; sleep 10; kill -KILL -- -$SRV 2>/dev/null; sleep 5
}
load r1-on  LLAMA_MMAP_RELEASE=1
load r2-off LLAMA_MMAP_RELEASE=0
load r3-on  LLAMA_MMAP_RELEASE=1
load r4-off LLAMA_MMAP_RELEASE=0
load s1-on  LLAMA_MMAP_RELEASE=1 strace --seccomp-bpf -f -c -e trace=madvise,munmap,mmap -o l1-strace.txt
cat l1-strace.txt
echo L1_DONE
