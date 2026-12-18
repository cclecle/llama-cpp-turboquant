#!/bin/bash
# nc-idxdump.sh <build> [extra env] : llama-eval-callback of the ~2,870-token NemoChonk prompt on the GPUs (ubatch 512) and
# on the CPU, keeping only the sums of the indexer and attention tensors of layer 3 (the first attention layer) per ubatch.
# Writes v31val/nci-gpu.txt / nci-cpu.txt. Production must be stopped.
cd /mnt/cache/bench
B=/opt/llamacpp/llama-cpp-mine-$1/build3/bin
python3 -c "
w = open('prompt-32k.txt', errors='ignore').read().split(' ')
open('v31val/nct-prompt.txt', 'w').write('[INST]' + ' '.join(w[:1650]) + '\n\nIn one sentence, what is the text above about?[/INST]')"
M=/mnt/gguf/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf
common=(-m $M -f v31val/nct-prompt.txt -c 8192 -b 4096 -ub 512 -fa on -ctk q8_0 -ctv q8_0 -t 12)
keep() {
  awk '/^[a-z_]+: +[^ ]+ = \(/ { name = $2 } /^ +sum = / { if (name ~ /^(indexer_|kqv_out-3$|kqv_out-7$|attn_norm-3$|l_out-3$)/) print name, $3; name = "" }'
}
HIP_VISIBLE_DEVICES=0,1 $B/llama-eval-callback "${common[@]}" -ngl 999 -sm layer \
  -ot 'blk\.(19|20|22)\.ffn_(up|down)_exps\.weight=CPU' 2>&1 | keep > v31val/nci-gpu.txt
HIP_VISIBLE_DEVICES=0,1 $B/llama-eval-callback "${common[@]}" -ngl 0 --device none 2>&1 | keep > v31val/nci-cpu.txt
paste v31val/nci-gpu.txt v31val/nci-cpu.txt | head -80
