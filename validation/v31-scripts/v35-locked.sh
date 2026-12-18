#!/bin/bash
# v35-locked.sh <loads> <build>... : load loops (v35-loadloop.sh) of Flash-Next :HQ:S with the Qwen4 Q6 files locked in
# RAM (the proxy lock of a single-GPU model), one loop per build, in the order given. Needs v31val/v7-Qwen3.8-Flash-Next-HQ-S.args.
# Log v31val/v35-locked.log, ends with V35L_DONE. Production must be stopped.
cd /mnt/cache/bench
W=v31val; n=$1; shift
{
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
time.sleep(14400)
PY
  L=$!
  for i in $(seq 1 120); do [ "$(awk '/Mlocked/ {print int($2/1048576)}' /proc/meminfo)" -ge 40 ] && break; sleep 2; done
  echo "Mlocked $(awk '/Mlocked/ {print int($2/1024)}' /proc/meminfo) MiB"
  for b in "$@"; do
    echo "### $b"
    LL_MAX=900 bash v35-loadloop.sh $b $W/v7-Qwen3.8-Flash-Next-HQ-S.args $n fnhqs-locked-$b; cat $W/loadloop-fnhqs-locked-$b.log
  done
  kill $L
  echo V35L_DONE
} > $W/v35-locked.log 2>&1
