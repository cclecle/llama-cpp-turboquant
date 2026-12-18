#!/bin/bash
# nc-bisect.sh <build> <args file> <tokens> : ctx-sweep.py at one prompt size under each GPU switch, to find the path
# that breaks the output. Log v31val/nc-bisect.out, ends with BISECT_DONE. Production must be stopped.
cd /mnt/cache/bench
b=$1; args=$2; n=$3
awk 'prev == "--flash-attn" { print "off"; prev = ""; next } { print; prev = $0 }' $args > v31val/nc-bisect-nofa.args
{
  for v in "X=0" "FA_OFF" "GGML_CUDA_FA_SPARSE=0" "GGML_HIP_FA_BAND_WMMA=0" "GGML_CUDA_DISABLE_GRAPHS=1" "LLAMA_KQ_MASK_DERIVED=0"; do
    a=$args; e=$v
    [ "$v" = FA_OFF ] && { a=v31val/nc-bisect-nofa.args; e=X=0; }
    echo "### $v"
    env $e python3 ctx-sweep.py $b $a $n 2>&1 | grep -v SWEEP_DONE
  done
  echo BISECT_DONE
} > v31val/nc-bisect.out 2>&1
