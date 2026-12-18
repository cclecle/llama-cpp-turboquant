#!/bin/bash
# v35-post.sh [build, default v35] : checks after a late change to the build tree: reconfigure (new model files) and build,
# unit tests (v34-tests.sh), every preset of both stores parsed by the build (v7-args.sh, no rung), then 2 loads of
# Flash-Next :XL and Qwen4 :XL:SHQ (v35-loadloop.sh) whose greedy md5 must match the earlier loops. Log v31val/v35-post.log,
# ends with V35P_DONE. Production must be stopped.
cd /mnt/cache/bench
b=${1:-v35}; W=v31val
{
  cmake /opt/llamacpp/llama-cpp-mine-$b/build3 > /dev/null && cmake --build /opt/llamacpp/llama-cpp-mine-$b/build3 -j 24 > $W/v35-post-build.log 2>&1
  echo "build exit $?"; grep -E 'error' $W/v35-post-build.log | head
  bash v34-tests.sh $b; cat $W/v34-tests.log; grep FAIL t1-$b.out | cut -c1-250
  bash v7-args.sh $b SINGLEGPU
  bash v7-args.sh $b DUALGPU
  bash v35-loadloop.sh $b $W/ab35-Qwen3.8-Flash-Next-XL-spec.args 2 post-fnxl; cat $W/loadloop-post-fnxl.log
  bash v35-loadloop.sh $b $W/ab35-Qwen4-35B-A3B-XL-SHQ-spec.args 2 post-q4s; cat $W/loadloop-post-q4s.log
  echo V35P_DONE
} > $W/v35-post.log 2>&1
