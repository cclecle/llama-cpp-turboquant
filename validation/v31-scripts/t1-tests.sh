#!/bin/bash
# t1-tests.sh [build, default v31dev] : the full test-backend-ops (first GPU) then test-llama-archs of a build, logs in t1-<build>-backend-ops.log / t1-<build>-archs.log, summary in t1-<build>.out (exit codes, OK / FAIL counts, the failing cases, abort lines: test-llama-archs can exit 0 after an abort). One GPU job at a time; production must already be stopped.
cd /mnt/gguf/r9v/bench
b=${1:-v31dev}
B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin
pgrep -a llama-server && { echo "a llama-server is running"; exit 1; }
{
  HIP_VISIBLE_DEVICES=0 $B/test-backend-ops > t1-$b-backend-ops.log 2>&1
  echo "test-backend-ops exit $? ok $(grep -c 'OK' t1-$b-backend-ops.log) fail $(grep -c 'FAIL' t1-$b-backend-ops.log)"
  grep 'FAIL' t1-$b-backend-ops.log | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-300 | head -20
  tail -3 t1-$b-backend-ops.log | sed 's/\x1b\[[0-9;]*m//g'
  HIP_VISIBLE_DEVICES=0,1 $B/test-llama-archs > t1-$b-archs.log 2>&1
  echo "test-llama-archs exit $? ok $(grep -ci 'ok' t1-$b-archs.log) fail $(grep -ci 'fail' t1-$b-archs.log)"
  grep -i 'abort\|assert\|fail\|error' t1-$b-archs.log | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-300 | head -20
  tail -4 t1-$b-archs.log | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-300
  echo T1_DONE
} > t1-$b.out 2>&1
