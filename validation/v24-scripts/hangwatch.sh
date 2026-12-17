#!/bin/bash
# hangwatch.sh [idle seconds, default 150] : watchdog for GPU hangs during bench runs. A llama-server whose newest bench
# log (any *.log in the bench directory) stops growing for longer than the limit while the server runs is considered hung (a
# GPU kernel that never completes: the host thread spins in the HIP runtime, both GPUs ~94% busy; 2026-10-11 the whole
# Proxmox host died ~8 minutes after such a freeze). It dumps the GPU dispatches still running (rocgdb, hang-<time>.rocgdb), the server's threads (gdb, hang-<time>.gdb), the GPU use,
# then kills it by PID, which frees the GPUs. Run it next to a bench run: systemd-run --unit=hangwatch bash hangwatch.sh
# Only bench servers (working directory = the bench directory) are watched: production's routers and their model
# servers run from /opt/llamacpp/<build>/build3/bin and are never touched (2026-10-12: a watchdog left running after a
# campaign SIGKILLed llamacpp-both 22 times, its logs being elsewhere). Stop it anyway when the bench runs end.
cd /mnt/gguf/r9v/bench
lim=${1:-150}
bench=$(pwd -P)
while true; do
  pid=
  for p in $(pgrep -x llama-server); do
    [ "$(readlink /proc/$p/cwd 2>/dev/null)" = "$bench" ] && pid=$p  # pgrep lists in PID order: the newest wins
  done
  if [ -n "$pid" ]; then
    f=$(ls -t *.log 2>/dev/null | grep -v '^hangwatch.log$' | head -1)  # the newest bench log, whatever the runner
    age=$(( $(date +%s) - $(stat -c %Y "$f" 2>/dev/null || date +%s) ))
    up=$(( $(date +%s) - $(stat -c %Y /proc/$pid 2>/dev/null || date +%s) ))
    if [ "$age" -gt "$lim" ] && [ "$up" -gt "$lim" ]; then
      t=$(date +%H%M%S)
      echo "$(date) HANG: pid $pid, $f idle ${age}s" | tee -a hangwatch.log
      rocm-smi --showuse 2>/dev/null | grep -E 'GPU\[[01]\]' >> hangwatch.log
      # the GPU side first: which dispatches (kernel names) are still running, and their waves (rocgdb, amd-dbgapi)
      timeout 120 /opt/rocm-7.2.4/bin/rocgdb -q -batch -p $pid -ex 'set pagination off' -ex 'info agents' -ex 'info queues' -ex 'info dispatches' -ex 'info threads' > hang-$t.rocgdb 2>&1
      timeout 60 gdb -q -batch -p $pid -ex 'set pagination off' -ex 'thread apply all bt 10' > hang-$t.gdb 2>&1
      kill -KILL $pid
      sleep 10
    fi
  fi
  sleep 15
done
