#!/bin/bash
# v35-final.sh [new, default v35] [reference, default v34] : the rest of the checks of the rebase on the final code:
# load loops (v35-loadloop.sh) of Flash-Next :XL and Qwen4 :XL:SHQ, then of Flash-Next :HQ:S with the Qwen4 Q6 files locked
# in RAM (the 2026-12-08 hang); the unit tests (v34-tests.sh); Qwen4 :HQ:XXL with drafts (v35-ab.sh); v35-stage3.sh for
# both Qwen4 rungs, the multi-slot rungs and the functions. Log v31val/v35-final.log, ends with V35F_DONE.
cd /mnt/cache/bench
new=${1:-v35}; ref=${2:-v34}; W=v31val
{
  bash v7-args.sh $ref DUALGPU Qwen3.8-Flash-Next:HQ:S
  bash v35-loadloop.sh $new $W/ab35-Qwen3.8-Flash-Next-XL-spec.args 10 fnxl; cat $W/loadloop-fnxl.log
  bash v35-loadloop.sh $new $W/ab35-Qwen4-35B-A3B-XL-SHQ-spec.args 10 q4s; cat $W/loadloop-q4s.log
  prlimit --pid $$ --memlock=unlimited:unlimited
  python3 - <<'PY' &
import ctypes, glob, mmap, os, time
libc = ctypes.CDLL(None, use_errno=True); libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
for f in sorted(glob.glob('/mnt/gguf/Qwen4-35B-A3B-UD-Q6_K-*.gguf')):
    fd = os.open(f, os.O_RDONLY); n = os.fstat(fd).st_size
    a = libc.mmap(None, n, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
    print('lock', os.path.basename(f), n >> 20, 'MiB', 'ok' if libc.mlock(a, n) == 0 else 'errno %d' % ctypes.get_errno(), flush=True)
time.sleep(7200)
PY
  L=$!
  for i in $(seq 1 120); do [ "$(awk '/Mlocked/ {print int($2/1048576)}' /proc/meminfo)" -ge 40 ] && break; sleep 2; done
  echo "Mlocked $(awk '/Mlocked/ {print int($2/1024)}' /proc/meminfo) MiB"
  LL_MAX=900 bash v35-loadloop.sh $new $W/v7-Qwen3.8-Flash-Next-HQ-S.args 10 fnhqs-locked; cat $W/loadloop-fnhqs-locked.log
  kill $L
  bash v34-tests.sh $new; cat $W/v34-tests.log; grep FAIL t1-$new.out | cut -c1-250
  V35_LOG=v35-ab-q4d V35_SKIP_TESTS=1 V35_RUNGS=Qwen4-35B-A3B-HQ-XXL V35_MODES=spec bash v35-ab.sh $new $ref; sed -n '/^### Qwen/,$p' $W/v35-ab-q4d.log
  S3_POOLED="Qwen4-35B-A3B-XL-SHQ Qwen4-35B-A3B-HQ-XXL" bash v35-stage3.sh $new $ref; cat $W/v35-stage3.log
  echo V35F_DONE
} > $W/v35-final.log 2>&1
