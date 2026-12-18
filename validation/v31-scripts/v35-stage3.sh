#!/bin/bash
# v35-stage3.sh [new, default v35] [reference, default v34] : second GPU check of an upstream rebase, after v35-ab.sh
# (uses its ab35-*-spec.args). 1. pooled draft A/B (p1-pooled.sh, loads A B B A) of the three rungs (S3_POOLED: a subset); 2. the multi-slot
# rungs Qwen4 :S:SHQ and Flash-Next :S under full load (par_bench.py, 2 rounds per load, loads A B A); 3. v35-func.py:
# slot files of the reference restored by the new build, tool calls, an image. Log v31val/v35-stage3.log, ends with
# V35S3_DONE. Production must be stopped. S3_PAR: a subset of the multi-slot rungs ("none": skip), S3_PAR_BUILDS: the
# load order, S3_FUNC=0: no v35-func.py, S3_LOG: another log name.
cd /mnt/cache/bench
new=${1:-v35}; ref=${2:-v34}
W=/mnt/cache/bench/v31val
{
  for r in ${S3_POOLED:-Qwen3.8-Flash-Next-XL Qwen4-35B-A3B-XL-SHQ Qwen4-35B-A3B-HQ-XXL}; do
    echo "### pooled $r: A = $ref, B = $new"
    P1_BUILD_B=$new bash p1-pooled.sh $ref v31val/ab35-$r-spec.args s35$r X=0 X=0 2>&1 | grep -E '^arm|died|timeout'
  done
  bash v7-args.sh $ref SINGLEGPU Qwen4-35B-A3B:S:SHQ Qwen4-35B-A3B:XL:SHQ:VISION
  bash v7-args.sh $ref DUALGPU Qwen3.8-Flash-Next:S Qwen3.8-Flash-Next:XL:VISION
  for r in ${S3_PAR:-Qwen4-35B-A3B-S-SHQ Qwen3.8-Flash-Next-S}; do
    [ $r = none ] && continue
    case $r in *SHQ*) dev=0 ;; *) dev=0,1 ;; esac
    np=$(grep -A1 -- '^--parallel$' $W/v7-$r.args | tail -1)
    for b in ${S3_PAR_BUILDS:-$ref $new $ref}; do
      echo "### parallel $r np $np $b"
      mapfile -t A < <(sed 's#v31val/slots-router#v31val/slots-smoke#' $W/v7-$r.args)
      HIP_VISIBLE_DEVICES=$dev setsid /opt/llamacpp/llama-cpp-mine-$b/build3/bin/llama-server "${A[@]}" --host 127.0.0.1 --port 8090 > $W/par35-$r-$b.log 2>&1 &
      SRV=$!
      until curl -sf -o /dev/null http://127.0.0.1:8090/health; do kill -0 $SRV 2>/dev/null || { echo died; break; }; sleep 2; done
      python3 par_bench.py http://127.0.0.1:8090 $np 2 prompt-32k.txt $b-$r par35.jsonl 1024 2>&1 | cut -c1-300
      echo "vram $(cat /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used /sys/bus/pci/devices/0000:07:00.0/mem_info_vram_used | awk '{printf "%d ", $1/1048576}')MiB"
      kill -TERM -- -$SRV 2>/dev/null; sleep 12; kill -KILL -- -$SRV 2>/dev/null; sleep 3
    done
  done
  [ "${S3_FUNC:-1}" = 0 ] || python3 v35-func.py $new $ref
  echo V35S3_DONE
} > v31val/${S3_LOG:-v35-stage3}.log 2>&1
