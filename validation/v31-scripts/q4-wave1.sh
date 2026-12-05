#!/bin/bash
# q4-wave1.sh : closing chain of the Qwen4 wave 1 (short-row mat-vec, hc fusions): tests, Flash-Next before / after
# (v31 = release before the wave, v31dev = after), Qwen4 production rungs with and without drafts. Log v31val/q4-wave1.log.
cd /mnt/cache/bench
{
  echo "### tests"; bash t1-tests.sh v31dev 2>&1 | tail -12
  echo "### Flash-Next gate"; bash g1-greedy.sh q4w1 v31 v31dev; cat g1-q4w1.log
  for a in s-res65k-nospec s-prod-nospec s-prod d-prod-nospec d-prod; do
    for b in v31 v31dev; do echo "### $a $b"; AB_NOREV=1 bash ab.sh $b v31val/q4-$a.args X=0 2>&1 | grep -v AB_DONE; done
  done
  echo Q4W1_DONE
} > v31val/q4-wave1.log 2>&1
