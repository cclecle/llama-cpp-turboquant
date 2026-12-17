#!/bin/bash
# k1-kernels.sh [build, default v24dev] : the kernel lists per decode step of the two :XL profiles at their own 262k
# context (Qwen3.5-122B q35-xl-vram.args, Flash-Next fn-xl-h34c.args), the 32k prompt, 512 tokens, kernel trace only,
# side by side (k1_kernels.py): which Flash-Next kernel optimisations do not fire on the 122B.
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v24dev}
for m in q35:q35-xl-vram.args fn:fn-xl-h34c.args; do
  DP_CTX=262144 DP_ARGS=${m#*:} DP_PROMPT=prompt-32k.txt DP_TOKENS=512 DP_TAG=-k1-${m%%:*} \
    bash decode-profile.sh $b 2>&1 | grep -E 'timings|died'
done
python3 k1_kernels.py \
  q35=prof-decode-$b-k1-q35 fn=prof-decode-$b-k1-fn
echo K1_DONE
