#!/bin/bash
# f6-xl-final.sh [build, default v27] : the final measurement of the two :XL presets as committed in the config store
# (q35-xl-final.args = Qwen3.5-122B :XL, fn-xl-final.args = Flash-Next :XL, key by key the same), like a client:
# p1-pooled.sh (4 loads x 3 requests: 32k prompt with a random first word, prompt caching on, the preset's sampling,
# 2,048 tokens). Qwen3.5-122B: arm A = the preset (MTP only), arm B = the same + the n-gram drafters
# (q35-xl-final-with-ngram.args, the profile that hung before v27): settles whether the preset gets them back.
# Flash-Next: both arms the same profile (shows the run-to-run spread). Peak VRAM per load. hangwatch.sh must run.
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
b=${1:-v27}
echo "### Qwen3.5-122B :XL (A = MTP only, B = MTP + n-gram)"
P1_ARGS_B=q35-xl-final-with-ngram.args bash p1-pooled.sh $b q35-xl-final.args finalq35$b X=0 X=0 2>&1 | grep -E 'arm|died|memory|load:'
echo "### Flash-Next :XL"
bash p1-pooled.sh $b fn-xl-final.args finalfn$b X=0 X=0 2>&1 | grep -E 'arm|died|memory|load:'
echo F6_DONE
