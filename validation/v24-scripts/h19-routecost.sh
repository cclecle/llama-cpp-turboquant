#!/bin/bash
# h19-routecost.sh [build, default v24dev] : what the GPU-hang workaround costs. GGML_HIP_FA_GQA16_MAX_Q=8 sends the
# GQA-16 verify batches of 2..8 queries (MTP n-max 3 = 4) to the (1,16) kernel instead of the <4,8> stream-k MMA one;
# Flash-Next's MTP attention (GQA-12) is routed too. Greedy ab.sh (32k prompt, 1,024 tokens, A B B A) on both :XL
# profiles: 122B MTP-only (q35-xl-final.args) and Flash-Next (fn-xl-final.args). The md5 may differ between arms
# (another kernel, other rounding); compare ms/step and tok/step. Waits for a running h18soak first.
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
while systemctl is-active -q h18soak; do sleep 20; done
b=${1:-v24dev}
for a in q35-xl-final.args fn-xl-final.args; do
  echo "== $a"
  bash ab.sh $b $a X=0 GGML_HIP_FA_GQA16_MAX_Q=8
done
echo H19_DONE
