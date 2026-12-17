#!/bin/bash
# u3-nospec.sh <fork build> <upstream build> : engine speed of our fork against upstream master on the two :XL profiles,
# speculative decoding OFF on both (upstream cannot load our shared Flash-Next MTP file and its MTP crashes the 122B at
# the first decode step under -sm tensor with host experts), so decode t/s is the engine alone and the greedy request is
# the same: ab.sh, 2 requests per load (the first prefill after a load is cold), one pass. Each build with its own best
# expert placement at 262k: the fork's census hot set + cache slots, upstream's --n-cpu-moe N (+ --moe-cache-mib).
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
f=${1:-v25}; u=${2:-vupstream}
nospec() { awk 'skip { skip = 0; next } /^--(spec-type|model-draft)$/ { skip = 1; next } 1' $1 > $2; }
nospec q35-xl-final.args q35-xl-final-nospec.args
nospec fn-xl-final.args fn-xl-final-nospec.args
q=(); for pt in 27:4000 27:8000 26:0; do n=${pt%%:*}; m=${pt#*:}
  bash u1-mkargs.sh q35-xl-final-nospec.args u3-q35-n$n-c$m.args $n $m; q+=("ARGS=u3-q35-n$n-c$m.args"); done
fq=(); for pt in 20:0 19:0 18:0; do n=${pt%%:*}; m=${pt#*:}
  bash u1-mkargs.sh fn-xl-final-nospec.args u3-fn-n$n-c$m.args $n $m per_layer_token_embd=CPU; fq+=("ARGS=u3-fn-n$n-c$m.args"); done
echo "### Qwen3.5-122B :XL, fork $f"; AB_NOREV=1 bash ab.sh $f q35-xl-final-nospec.args X=0 2>&1 | grep -E 'md5|died'
echo "### Qwen3.5-122B :XL, upstream $u"; AB_NOREV=1 bash ab.sh $u q35-xl-final-nospec.args "${q[@]}" 2>&1 | grep -E 'md5|died'
echo "### Flash-Next :XL, fork $f"; AB_NOREV=1 bash ab.sh $f fn-xl-final-nospec.args X=0 2>&1 | grep -E 'md5|died'
echo "### Flash-Next :XL, upstream $u"; AB_NOREV=1 bash ab.sh $u fn-xl-final-nospec.args "${fq[@]}" 2>&1 | grep -E 'md5|died'
echo U3_DONE
