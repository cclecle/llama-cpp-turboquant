#!/bin/bash
# q4-v33.sh [build, default v31dev] : checks before release v33 (upstream fixes of 2026-12-05..08 cherry-picked):
# CPU tests (chat, jinja, json-schema), the full t1-tests.sh, then the Qwen4 draft depth grid after the MTP hidden-norm
# fix (m1-mtp-grid.sh, basket, both passes) on single :XL:SHQ and dual :HQ:XXL. Log v31val/q4-v33.log.
cd /mnt/cache/bench
b=${1:-v31dev}
T=/opt/llamacpp/llama-cpp-mine-$b
{
  for t in test-chat test-jinja test-json-schema test-chat-peg-parser test-backend-sched; do
    [ -x $T/build3/bin/$t ] || { echo "$t: not built"; continue; }
    (cd $T && LD_LIBRARY_PATH=build3/bin HIP_VISIBLE_DEVICES= timeout 1500 build3/bin/$t > /mnt/cache/bench/v31val/v33-$t.log 2>&1; echo "$t exit $?")
  done
  bash t1-tests.sh $b > /dev/null 2>&1; cat t1-$b.out | cut -c1-200 | grep -E 'exit|FAIL|Summary' | head -12
  rm -f m1-q4s33.jsonl m1-q4d33.jsonl
  M1_REP=1 bash m1-mtp-grid.sh $b v31val/v7-Qwen4-35B-A3B-XL-SHQ.args q4s33 2:0.0 3:0.0 4:0.0 6:0.0 2>&1 | grep -A6 -E 'pooled over|died'
  M1_REP=1 bash m1-mtp-grid.sh $b v31val/v7-Qwen4-35B-A3B-HQ-XXL.args q4d33 2:0.0 3:0.0 4:0.0 6:0.0 2>&1 | grep -A6 -E 'pooled over|died'
  echo V33_DONE
} > v31val/q4-v33.log 2>&1
