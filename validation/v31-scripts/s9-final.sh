#!/bin/bash
# s9-final.sh : the closing runs of study section 9 on v31dev (sparse QSA prefill attention): Flash-Next gate, 4-load determinism on Flash-Next MTP and TurboFable :HQ, Qwen3.5-122B check, the :M smoke, FLASH_ATTN_EXT on both GPUs, the full t1-tests.sh, then the pooled A/B against v30. Progress in s9-final.done. One GPU job at a time; production must already be stopped.
cd /mnt/cache/bench
rm -f s9-final.done
bash g1-greedy.sh s9b v31dev; echo gate >> s9-final.done
bash g2-determinism.sh s9fn v31dev 4; echo det-fn >> s9-final.done
G2_ARGS=v31val/k9-v7-Qwen3.8-27B-TurboFable-HQ-base.args bash g2-determinism.sh s9tf v31dev 4; echo det-tf >> s9-final.done
G1_ARGS='q35-xl-final-nospec.args q35-xl-final.args' bash g1-greedy.sh s9q35 v31dev; echo q35 >> s9-final.done
python3 v7-smoke.py v31dev v31val/v7-Qwen3.8-Flash-Next-M.args Qwen3.8-Flash-Next-M 0,1 > v31val/v7-fnm-s9.out 2>&1; echo smoke >> s9-final.done
bash s9-fatest.sh b; echo fatest >> s9-final.done
bash t1-tests.sh v31dev; echo tests >> s9-final.done
P1_BUILD_B=v31dev bash p1-pooled.sh v30 fn-xl-final.args r1205s9 X=0 X=0 > p1-r1205s9.log 2>&1
echo S9_FINAL_DONE >> s9-final.done
