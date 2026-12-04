#!/bin/bash
# s9-sparse.sh <tag> <build> <env A> <env B> [more envs] : prefill A/B of the sparse QSA attention (GGML_CUDA_FA_SPARSE, GGML_CUDA_FA_SPARSE_MIN_RATIO) on Flash-Next :XL no-spec at several prompt lengths: the first 1/8, 1/4, 1/2 of the 32k prompt and all of it (S9_FRACTIONS, default "8 4 2 1"). ab.sh per length (2 greedy requests per load, order A B B A), output in s9-<tag>.log; the text md5 of the arms of one length must match unless the change moves the summation order. S9_ARGS: another args file. One GPU job at a time; production must already be stopped.
cd /mnt/cache/bench
tag=$1; b=$2; shift 2
for f in ${S9_FRACTIONS:-8 4 2 1}; do
  p=v31val/prompt-32k-div$f.txt
  [ -e $p ] || head -c $(($(stat -c %s prompt-32k.txt) / f)) prompt-32k.txt > $p
  pgrep -a llama-server && { echo "a llama-server is running"; exit 1; }
  echo "### 1/$f of the 32k prompt"
  AB_PROMPT=$p bash ab.sh $b ${S9_ARGS:-fn-xl-final-nospec.args} "$@" 2>&1 | grep -v AB_DONE
done > s9-$tag.log 2>&1
echo S9_DONE >> s9-$tag.log
