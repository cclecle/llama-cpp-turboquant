#!/bin/bash
# p3-parallel.sh [build, default v27] [models, default "q35 fn"] [np list, default "2 4"] : the :M (np 2) and :S (np 4)
# rungs the user defined (2026-10-12): the :XL preset with the same full context (262144) shared by the slots in ONE
# unified KV (kv-unified, so no host KV headroom), nothing else changed. Bench args = the :XL ones (q35-xl-final.args,
# fn-xl-final.args) with --parallel N and --kv-unified instead of --no-kv-unified. One load per rung, P3_ROUNDS rounds
# (default 2) of N concurrent requests (par_bench.py: the 32k prompt, 2,048 tokens, the preset's sampling); peak VRAM
# per card sampled every second (rule: >= 1 GB free per card). np 4 verifies up to 16 tokens per step, past the (1,16)
# routing (<= 8): hangwatch.sh must run. Stops production, leaves it stopped.
# With several slots in one unified KV the attention mask is materialised (context x ubatch, f16: 2 GiB at 262k x 4096),
# where one slot derives it in the kernel; so the multi-slot rungs pay with ubatch, not with the model's footprint.
# P3_UB="<model>:<np>=<ub> ...": the ubatch (and batch) of a rung, e.g. "q35:2=2048 fn:4=1024".
# P3_LOAD_ONLY=1: a verbose load (-lv 4) and stop: the buffer sizes and whether it loads at all.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v27}
B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin
declare -A BASE=([q35]=q35-xl-final.args [fn]=fn-xl-final.args)
for m in ${2:-q35 fn}; do
  for np in ${3:-2 4}; do
    a=$m-np$np-unified.args
    ubo=; for kv in ${P3_UB:-}; do [ "${kv%%=*}" = "$m:$np" ] && ubo=${kv#*=}; done
    [ -n "$ubo" ] && a=$m-np$np-ub$ubo-unified.args
    python3 - ${BASE[$m]} $a $np "$ubo" <<'PY'
import sys
src, out, np, ub = sys.argv[1:5]
a = [x for x in open(src).read().split('\n') if x.strip()]
a[a.index('--parallel') + 1] = np
if ub:
    a[a.index('--ubatch-size') + 1] = ub
    a[a.index('--batch-size') + 1] = ub
a = ['--kv-unified' if x == '--no-kv-unified' else x for x in a]
assert '--kv-unified' in a
open(out, 'w').write('\n'.join(a) + '\n')
PY
    tag=$b-p3-$m-np$np${ubo:+-ub$ubo}
    mapfile -t A < $a
    [ "${P3_LOAD_ONLY:-0}" = 1 ] && A+=(-lv 4)
    HIP_VISIBLE_DEVICES=0,1 setsid $B/llama-server "${A[@]}" --host 127.0.0.1 --port 8090 > $tag.log 2>&1 &
    SRV=$!
    ( while kill -0 $SRV 2>/dev/null; do
        echo "$(( $(cat /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used) >> 20 )) $(( $(cat /sys/bus/pci/devices/0000:07:00.0/mem_info_vram_used) >> 20 ))"
        sleep 1; done > $tag.vram ) &
    t0=$(date +%s)
    until curl -sf -o /dev/null http://127.0.0.1:8090/health; do
      kill -0 $SRV 2>/dev/null || { echo "### $m np $np ub ${ubo:-preset}: server died"; grep -E 'out of memory|GGML_ASSERT|compute buffer size' $tag.log | grep -v '^#' | sed 's/^[0-9.]* /  /' | head -6; continue 2; }; sleep 2
    done
    echo "### $m np $np (unified KV, ctx $(grep -A1 -- '--ctx-size' $a | tail -1), ub $(grep -A1 -- '--ubatch-size' $a | tail -1)): load $(( $(date +%s) - t0 )) s"
    if [ "${P3_LOAD_ONLY:-0}" = 1 ]; then
      sleep 3; echo "  loaded VRAM $(tail -1 $tag.vram) MiB"
      grep -E 'compute buffer size|RS buffer size|KV buffer size' $tag.log | sed 's/^[0-9.]* /  /'
      kill -TERM -- -$SRV; sleep 8; kill -KILL -- -$SRV 2>/dev/null; sleep 3; continue
    fi
    h0=$(grep -c HANG hangwatch.log 2>/dev/null || echo 0)
    python3 par_bench.py http://127.0.0.1:8090 $np ${P3_ROUNDS:-2} prompt-32k.txt $tag results-p3.jsonl 2048
    h1=$(grep -c HANG hangwatch.log 2>/dev/null || echo 0)
    kill -TERM -- -$SRV; sleep 10; kill -KILL -- -$SRV 2>/dev/null; sleep 3
    echo "  hang: $([ "$h1" -gt "$h0" ] && echo YES || echo no), peak VRAM $(sort -n -k1 $tag.vram | tail -1 | cut -d' ' -f1) / $(sort -n -k2 $tag.vram | tail -1 | cut -d' ' -f2) MiB (of 32624)"
    grep -E 'n_ctx_seq|n_seq_max|KV buffer size|RS buffer|compute buffer size' $tag.log | sed 's/^/  /' | sort -u | head -12
  done
done
echo P3_DONE
