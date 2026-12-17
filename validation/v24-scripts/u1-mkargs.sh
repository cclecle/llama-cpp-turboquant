#!/bin/bash
# u1-mkargs.sh <fork args> <out args> <n-cpu-moe N> <moe-cache-mib M> [override-tensor] : an upstream-master args file
# from a fork one (v24/v25 :XL profiles). Upstream has no hot set (--moe-hot-experts, the ROCm0_TIERED buffer), no
# expert cache slots (--moe-cache-slots) and no --spec-draft-ubatch-size; its equivalents: the experts of the first N
# layers in host memory (--n-cpu-moe N) and a GPU cache of M MiB for them (--moe-cache-mib, 0 = none). The fork's
# --override-tensor is dropped; [override-tensor] replaces it (Flash-Next: per_layer_token_embd=CPU). Everything else
# (context, ubatch, sampling, speculative settings, the MTP draft model) is kept.
in=$1; out=$2; n=$3; mib=$4; ot=${5:-}
awk 'skip { skip = 0; next }
     /^--(moe-hot-experts|moe-cache-slots|spec-draft-ubatch-size|override-tensor|n-cpu-moe|moe-cache-mib)$/ { skip = 1; next } 1' $in > $out
printf -- '--n-cpu-moe\n%s\n' $n >> $out
[ "$mib" != 0 ] && printf -- '--moe-cache-mib\n%s\n' $mib >> $out
[ -n "$ot" ] && printf -- '--override-tensor\n%s\n' "$ot" >> $out
true
