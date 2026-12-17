#!/bin/bash
# crash-arm.sh <tag> <args file> [extra systemd-run args, e.g. -E VAR=1]
# One crash-hunting arm: starts a model instance from <args file> (one arg per line, as gdb-instance.sh writes it)
# under gdb on GPU $GPU (default 1, port 48805), replays $REQ through replay_chat.py until it is done or the instance
# crashes, and samples the card's VRAM every second. Run from a work dir holding gdb-instance.sh, replay_chat.py and
# the request; it writes ev-<tag>.jsonl (one line per request), vram-<tag>.log (epoch used_MiB free_MiB) and
# gdb-<tag>.log (the instance's log + the backtrace on a crash), then prints a summary.
# REQ (request json), RUNS (40), CONC (1), CANCEL (seconds, 0 = none), MSGS (keep N messages), SAVE_EVERY (seconds
# between /slots/N?action=save, 0 = none), UNSET (keys removed from the body, e.g. max_tokens), SET (JSON merged over it).
set -u
tag=$1 argsf=$2; shift 2
gpu=${GPU:-1} port=48805 dir=$(pwd)
B=$(head -1 "$argsf"); B=${B%/llama-server}
systemctl stop repro500-gdb repro500-drive 2>/dev/null; sleep 3
rm -f ev-$tag.jsonl vram-$tag.log gdb-Qwen3.8-27B_S_SHQ.log
systemd-run --unit=repro500-gdb --collect -p User=chacha -p Group=chacha -p LimitCORE=0 -p LimitMEMLOCK=infinity \
  -p WorkingDirectory=$dir -p CPUAffinity=8-15 -E LD_LIBRARY_PATH=$B -E HIP_VISIBLE_DEVICES=$gpu "$@" \
  $dir/gdb-instance.sh $dir/$argsf Qwen3.8-27B:S:SHQ $dir $port >/dev/null
L=$dir/gdb-Qwen3.8-27B_S_SHQ.log
for i in $(seq 100); do curl -s localhost:$port/health | grep -q ok && break; sleep 3; done
total=$(rocm-smi -d $gpu --showmeminfo vram --json | python3 -c 'import json,sys; d=list(json.load(sys.stdin).values())[0]; print(int(d["VRAM Total Memory (B)"])//1048576)')
( while systemctl is-active -q repro500-gdb; do
    u=$(rocm-smi -d $gpu --showmeminfo vram --json 2>/dev/null | python3 -c 'import json,sys; d=list(json.load(sys.stdin).values())[0]; print(int(d["VRAM Total Used Memory (B)"])//1048576)')
    echo "$(date +%s) $u $((total - u))" >> vram-$tag.log; sleep 1
  done ) &
env=(-E REPLAY_CANCEL_AFTER=${CANCEL:-0} -E REPLAY_UNSET=${UNSET:-})
[ -n "${MSGS:-}" ] && env+=(-E REPLAY_MESSAGES=$MSGS)
[ -n "${SET:-}" ] && env+=(-E "REPLAY_SET=$SET")
systemd-run --unit=repro500-drive --collect -p User=chacha -p WorkingDirectory=$dir "${env[@]}" \
  /usr/bin/python3 replay_chat.py http://localhost:$port ${REQ:-first-request.json} ev-$tag.jsonl ${RUNS:-40} ${CONC:-1} >/dev/null
( n=0; while [ "${SAVE_EVERY:-0}" != 0 ] && systemctl is-active -q repro500-drive; do sleep $SAVE_EVERY
    curl -s -m 60 -XPOST "localhost:$port/slots/$((n%2))?action=save" -H 'Content-Type: application/json' \
      -d "{\"filename\":\"repro500-s$((n%2)).bin\"}" > /dev/null; n=$((n+1)); done ) &
crashed=0
while systemctl is-active -q repro500-drive; do
  grep -q "=== CRASH ===" $L && { crashed=1; sleep 8; break; }
  sleep 5
done
grep -q "=== CRASH ===" $L && crashed=1
systemctl stop repro500-drive repro500-gdb 2>/dev/null; wait
cp $L gdb-$tag.log
echo "== $tag: crashed=$crashed, requests finished=$(grep -c '"finish": "' ev-$tag.jsonl), cut=$(grep -c '"cut": true' ev-$tag.jsonl)"
awk 'NR==1||$3<m{m=$3} {n++} END{print "VRAM free MiB: min " m " over " n " samples"}' vram-$tag.log
echo "VRAM free MiB, last 5 samples before the end:"; tail -5 vram-$tag.log
[ $crashed = 1 ] && grep -A7 "=== CRASH ===" gdb-$tag.log | grep -E "^#[0-6] " | cut -c1-150
exit 0
