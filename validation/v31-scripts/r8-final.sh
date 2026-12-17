#!/bin/bash
# r8-final.sh : the closing runs of study section 8 on v31dev: Flash-Next gate, :M smoke, TurboFable :HQ greedy, Qwen3.5-122B check, test-backend-ops of the touched ops on the second GPU, the full t1-tests.sh, then the pooled A/B against v30. Needs r8-args.py run first. One GPU job at a time; production must already be stopped.
cd /mnt/cache/bench
bash g1-greedy.sh r8final v31dev
python3 v7-smoke.py v31dev v31val/v7-Qwen3.8-Flash-Next-M.args Qwen3.8-Flash-Next-M 0,1 > v31val/v7-fnm-r8final.out 2>&1
G1_ARGS='v31val/k9-v7-Qwen3.8-27B-TurboFable-HQ-base.args' bash g1-greedy.sh r8tffinal v31dev
G1_ARGS='q35-xl-final-nospec.args q35-xl-final.args' bash g1-greedy.sh r8q35final v31dev
B=/opt/llamacpp/llama-cpp-mine-v31dev/build3/bin
for o in MUL_MAT TOP_K FLASH_ATTN_EXT TOP_K_MASK MUL_MAT_ID; do
  HIP_VISIBLE_DEVICES=1 $B/test-backend-ops -o $o > tbo-r8-dev1-$o.log 2>&1
  echo "dev1 $o exit $? ok $(grep -c OK tbo-r8-dev1-$o.log) fail $(grep -c FAIL tbo-r8-dev1-$o.log)"
done > tbo-r8-dev1.out 2>&1
bash t1-tests.sh v31dev
echo R8_TESTS_DONE > r8-final.done
P1_BUILD_B=v31dev bash p1-pooled.sh v30 fn-xl-final.args r1204c X=0 X=0 > p1-r1204c.log 2>&1
echo R8_DONE >> r8-final.done
