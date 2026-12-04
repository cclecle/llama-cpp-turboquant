#!/bin/bash
# h1-hostgap.sh [build, default v23] [args file, default rung-ub4096-h40.args] : where a Qwen3.5-122B decode step goes,
# GPU and host side. decode-profile.sh (copied from v19-scripts, DP_ROCPROF added) with --hip-runtime-trace, the 32k
# prompt, 512 tokens, the production :XL rung + 8 cache slots; then the per-kernel totals (torchtrace_anatomy.py,
# mmv_breakdown.py) and what the host does while GPU 0 idles (hostgap_anatomy.py), per speculative step.
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v23}; a=${2:-rung-ub4096-h40.args}
R=/opt/rocm-10.1/bin/rocprofv3; [ "$b" = v22 ] && R=rocprofv3
DP_ROCPROF=$R DP_HIP=1 DP_ARGS=$a DP_PROMPT=prompt-32k.txt DP_TOKENS=512 DP_TAG=-h1 \
  DP_ENV="GGML_CUDA_MOE_CACHE_SLOTS=8" bash decode-profile.sh $b 2>&1 | grep -E 'timings|trace:|died'
d=prof-decode-$b-h1
f=$(find $d -name '*kernel_trace.csv' | head -1)
steps=$(python3 -c "import json; d=json.load(open('$d/answer.json'))['timings']; print(d['predicted_n'] - d['draft_n_accepted'])")
echo "steps: $steps"
python3 torchtrace_anatomy.py rocprof $f $steps | head -30
python3 step_anatomy.py $f | head -60
python3 hostgap_anatomy.py $d $steps
echo H1_DONE
