#!/bin/bash
# v35-loadwatch.sh <unit> : while the bench unit runs, a bench llama-server (port 8090 / 8096 / 20097) that is not healthy
# 15 minutes after its start is a hung load: two gdb stacks go to v31val/hang-<date>.txt, then that process is
# killed by PID so the bench goes on. Log v31val/loadwatch.log. Ends with the unit; not for production.
W=/mnt/cache/bench/v31val
while systemctl is-active -q "$1"; do
  for p in $(pgrep -x llama-server); do
    port=$(tr '\0' '\n' < /proc/$p/cmdline | grep -A1 '^--port$' | tail -1)
    case "$port" in 8090|8096|20097) ;; *) continue;; esac
    [ "$(ps -o etimes= -p $p | tr -d ' ')" -gt 900 ] || continue
    [ -e $W/.healthy-$p ] && continue
    if curl -sf -m 5 -o /dev/null http://127.0.0.1:$port/health; then touch $W/.healthy-$p; continue; fi
    f=$W/hang-$(date +%Y%m%d-%H%M%S).txt
    { tr '\0' ' ' < /proc/$p/cmdline; echo; for i in 1 2; do timeout 120 gdb -p $p -batch -ex 'thread apply all bt 25' 2>/dev/null; sleep 5; done; } > $f
    echo "$(date) hung load pid $p port $port -> $f" >> $W/loadwatch.log
    kill -KILL $p
  done
  sleep 20
done
rm -f $W/.healthy-*
