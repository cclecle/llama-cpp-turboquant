#!/bin/bash
# nc-hotdiff.sh <build> <layer> <hot file A> <hot file B> : llama-eval-callback of the NemoChonk test prompt under tensor split
# with the tiered expert buffer, once per hot file; prints the tensors of <layer> in the first ubatch whose sums differ.
# Same graph and devices in both runs, so the sums compare directly. Production must be stopped.
cd /mnt/cache/bench
B=/opt/llamacpp/llama-cpp-mine-$1/build3/bin; L=$2
M=/mnt/gguf/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf
run() {
  HIP_VISIBLE_DEVICES=0,1 $B/llama-eval-callback -m $M -f v31val/nct-prompt.txt -c 8192 -b 4096 -ub 512 -fa on -ctk q8_0 -ctv q8_0 -t 12 \
    -ngl 999 -sm tensor -ot 'blk\.[0-9]+\.ffn_(up|down)_exps\.weight=ROCm0_TIERED' --moe-hot-experts $1 2>&1 |
  awk -v a="attn_norm-$L" -v b="attn_norm-$((L + 1))" '
    /^[a-z_]+: +[^ ]+ = \(/ { name = $2; op = $5; sub(/\(.*/, "", op)
                              if (name == a) n++; if (name == b && n == 1) exit; on = (n == 1) }
    /^ +sum = / { if (on) printf "%-28s %-14s %s\n", name, op, $3 }'
}
run $3 > v31val/hotdiff-a.txt
run $4 > v31val/hotdiff-b.txt
wc -l v31val/hotdiff-a.txt v31val/hotdiff-b.txt | head -2
paste -d'|' v31val/hotdiff-a.txt v31val/hotdiff-b.txt | awk -F'|' '{ split($1, x, " "); split($2, y, " "); if (x[3] != y[3]) { print NR": "$1"  |  "y[3]; if (++n >= 12) exit } }'
