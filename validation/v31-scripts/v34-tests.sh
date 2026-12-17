#!/bin/bash
# v34-tests.sh [build, default v31dev] : CPU unit tests (chat, jinja, json-schema, peg parser, scheduler) then the full
# t1-tests.sh (backend ops, architectures). Log v31val/v34-tests.log, ends with V34T_DONE.
cd /mnt/cache/bench
b=${1:-v31dev}
T=/opt/llamacpp/llama-cpp-mine-$b
{
  for t in test-chat test-jinja test-json-schema test-chat-peg-parser test-backend-sched; do
    (cd $T && LD_LIBRARY_PATH=build3/bin HIP_VISIBLE_DEVICES= timeout 1500 build3/bin/$t > /mnt/cache/bench/v31val/v34-$t.log 2>&1; echo "$t exit $?")
  done
  bash t1-tests.sh $b > /dev/null 2>&1
  cut -c1-200 t1-$b.out | grep -E 'exit|Summary'
  echo V34T_DONE
} > v31val/v34-tests.log 2>&1
