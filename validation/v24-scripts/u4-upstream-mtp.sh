#!/bin/bash
# u4-upstream-mtp.sh [fork build v25] [upstream build vupstream] [upstream + MTP patch vupmtp] : the rest of the fork vs
# upstream master comparison.
# 1. Qwen3.5-122B :XL, speculative decoding off (upstream's MTP segfaults it under -sm tensor), upstream's own placement
#    (--n-cpu-moe 27 / 26, no cache: its --moe-cache-mib arm died at load): ab.sh greedy, 2 requests per load.
# 2. Flash-Next :XL with MTP on both: upstream + the unsloth shared-head MTP patch (65743642e, ported from
#    ggml-org/llama.cpp#28243) loads our mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf; a quick greedy probe of what fits
#    (the pooled comparison follows with p1-pooled.sh P1_BUILD_B on the placement that fits).
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
f=${1:-v25}; u=${2:-vupstream}; m=${3:-vupmtp}
for n in 27 26; do bash u1-mkargs.sh q35-xl-final-nospec.args u4-q35-n$n.args $n 0; done
echo "### Qwen3.5-122B :XL no speculation, upstream $u"
AB_NOREV=1 bash ab.sh $u q35-xl-final-nospec.args ARGS=u4-q35-n27.args ARGS=u4-q35-n26.args 2>&1 | grep -E 'md5|died'
for n in 19 18; do bash u1-mkargs.sh fn-xl-final.args u4-fn-mtp-n$n.args $n 0 per_layer_token_embd=CPU; done
echo "### Flash-Next :XL with MTP, upstream + shared-head patch $m (probe)"
AB_NOREV=1 AB_REPEAT=1 bash ab.sh $m fn-xl-final.args ARGS=u4-fn-mtp-n19.args ARGS=u4-fn-mtp-n18.args 2>&1 | grep -E 'md5|died'
echo U4_DONE
