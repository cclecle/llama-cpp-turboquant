#!/bin/bash
# gdb-instance.sh <router url | args file> <model name> <out dir> [port 48805]
# GDB_ARGS_ONLY=1: print the args (one per line) and exit; save them to a file while the router still runs, stop the
#   router, then pass the file instead of the url.
# Runs ONE router model instance standalone under gdb, with the exact command line the router spawns for it
# (read from the router's /models), so a crash leaves a symbolized backtrace of every thread in
# <out dir>/gdb-<model>.log instead of a silent "exited with status 1" (or a core file the size of the model).
# Run it with the router's environment (LD_LIBRARY_PATH, HIP_VISIBLE_DEVICES, CPU affinity), e.g. under systemd-run.
set -u
router=$1 model=$2 out=$3 port=${4:-48805}
if [ -f "$router" ]; then
    args=$(cat "$router")   # an args file this script wrote before (GDB_ARGS_ONLY=1), one arg per line
else
    args=$(curl -s "$router/models" | python3 -c '
import json, sys
m = [m for m in json.load(sys.stdin)["data"] if m["id"] == sys.argv[1]][0]
a = m["status"]["args"]
i = a.index("--port"); a[i + 1] = sys.argv[2]
print("\n".join(a))' "$model" "$port") || { echo "no args for $model"; exit 1; }
fi
if [ "${GDB_ARGS_ONLY:-0}" = 1 ]; then printf '%s\n' "$args"; exit 0; fi
mapfile -t argv <<< "$args"
log="$out/gdb-${model//[:\/]/_}.log"
echo "args: ${argv[*]}" > "$log"
echo "$log"
exec gdb -batch -q -ex 'set pagination off' -ex 'handle SIGPIPE nostop noprint pass' -ex run \
    -ex 'echo \n=== CRASH ===\n' -ex 'p $_siginfo.si_signo' -ex 'bt 60' -ex 'info registers rip' \
    -ex 'thread apply all bt 25' --args "${argv[@]}" >> "$log" 2>&1
