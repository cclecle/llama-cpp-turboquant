#!/bin/bash
# nc-layerdump.sh <build> <layer> <ubatch> [extra eval-callback args] : llama-eval-callback of the ~2,870-token NemoChonk
# prompt on the GPUs (ubatch 512), printing name, op and sum of every tensor from attn_norm-<layer> to attn_norm-<layer+1>
# of the given ubatch (1-based), to see where a NaN first shows up. Production must be stopped.
cd /mnt/cache/bench
B=/opt/llamacpp/llama-cpp-mine-$1/build3/bin
L=$2; U=$3; shift 3
M=/mnt/gguf/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf
HIP_VISIBLE_DEVICES=0,1 $B/llama-eval-callback -m $M -f v31val/nct-prompt.txt -c 8192 -b 4096 -ub 512 -fa on -ctk q8_0 -ctv q8_0 -t 12 \
  -ngl 999 -sm layer -ot 'blk\.(19|20|22)\.ffn_(up|down)_exps\.weight=CPU' "$@" 2>&1 |
awk -v a="attn_norm-$L" -v b="attn_norm-$((L + 1))" -v u=$U '
  /^[a-z_]+: +[^ ]+ = \(/ { name = $2; op = $5; sub(/\(.*/, "", op); line = $0
                            if (name == a) n++; if (name == b && n == u) exit; on = (n == u) }
  /^ +sum = / { if (on) printf "%-28s %-14s %s\n", name, op, $3 }'
