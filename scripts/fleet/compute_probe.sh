#!/bin/bash
# compute_probe.sh <GROUP/rung> <variant>...
# Where do a rung's compute buffers come from? Takes the rung's exact instance args from the official router, then
# loads the instance standalone once per variant (alone on its card(s), nothing else running) and prints what
# llama.cpp reserved, per context (1 = the model, 2 = the MTP draft when the rung has one):
#   compute buffer per device, the KV / recurrent-state sizes, and with PEAK=N the N largest tensors alive when
#   each compute buffer reached its size (GGML_ALLOC_PEAK).
# A variant is comma-separated overrides of the rung's args: np=N (--parallel), unified=0|1 (--kv-unified),
# ub=N (--ubatch-size), c=N (--ctx-size), or "base" for the rung as it is. Nothing in the presets is changed.
#   e.g.  PEAK=6 compute_probe.sh DUALGPU/Qwen3.8-27B:HQ:M base np=2,unified=0 np=1,unified=0,ub=4096
# Needs root on the server, units stopped (it starts / stops the group's router unit itself); ~20 s per variant.
# BIN=<path to llama-server>: probe that release instead of the one the unit runs (the args still come from the unit).
set -u
rung=$1; shift
group=${rung%%/*}; name=${rung#*/}
case $group in
  SINGLEGPU) unit=llamacpp-0; rport=20000; hip=0;;
  DUALGPU)   unit=llamacpp-both; rport=20002; hip=0,1;;
  *) echo "unknown group $group"; exit 1;;
esac
B=$(systemctl show -p ExecStart --value $unit | grep -oE '/opt/llamacpp/[^/]+/build[0-9]*/bin' | head -1)
[ -n "${BIN:-}" ] && B=$(dirname "$BIN")
work=$(mktemp -d /tmp/cprobe.XXXXXX); chmod 755 $work
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both 2>/dev/null; sleep 2
systemctl start $unit
for i in $(seq 30); do curl -s localhost:$rport/models | grep -q "\"$name\"" && break; sleep 1; done
curl -s -XPOST localhost:$rport/models/load -H 'Content-Type: application/json' -d "{\"model\":\"$name\"}" >/dev/null
for i in $(seq 60); do
  curl -s localhost:$rport/models | python3 -c "import json,sys; sys.exit(0 if any(m['id']=='$name' and m['status'].get('args') for m in json.load(sys.stdin)['data']) else 1)" && break; sleep 1
done
curl -s localhost:$rport/models | python3 -c "
import json,sys
m=[m for m in json.load(sys.stdin)['data'] if m['id']=='$name'][0]
open('$work/base.args','w').write('\n'.join(m['status']['args'])+'\n')" || { echo "no args for $name"; systemctl stop $unit; exit 1; }
systemctl stop $unit; sleep 3
for v in "$@"; do
  python3 - "$work" "$v" <<'PY'
import os, sys
work, v = sys.argv[1:3]
a = [x for x in open(f'{work}/base.args').read().split('\n') if x]
flags = {'np': '--parallel', 'ub': '--ubatch-size', 'c': '--ctx-size'}
if v != 'base':
    for kv in v.split(','):
        k, val = kv.split('=')
        if k == 'unified':
            a = [x for x in a if x not in ('--kv-unified', '--no-kv-unified')] + (['--kv-unified'] if val == '1' else ['--no-kv-unified'])
        else:
            a[a.index(flags[k]) + 1] = val
a[a.index('--port') + 1] = '48805'
if os.environ.get('BIN'):
    a[0] = os.environ['BIN']
open(f'{work}/v.args', 'w').write('\n'.join(a) + '\n')
PY
  mapfile -t argv < $work/v.args
  sudo -u chacha env LD_LIBRARY_PATH=$B HIP_VISIBLE_DEVICES=$hip ${PEAK:+GGML_ALLOC_PEAK=$PEAK} "${argv[@]}" > $work/v.log 2>&1 &
  for i in $(seq 120); do curl -s localhost:48805/health | grep -q ok && break; sleep 2; done
  echo "== $rung  [$v]"
  python3 - $work/v.log <<'PY'
import re, sys
ctx, comp, peaks, other = 0, {}, {}, []
lines = open(sys.argv[1], errors='replace').read().split('\n')
for i, l in enumerate(lines):
    l = re.sub(r'^\[\d+\] [\d.]+ ', '', l)
    if 'llama_context: constructing llama_context' in l:
        ctx += 1
    if m := re.search(r'sched_reserve: +(\S+) compute buffer size = +([\d.]+) MiB', l):
        comp.setdefault(ctx, {})[m.group(1)] = float(m.group(2))
    if l.startswith('W alloc peak') or ' alloc peak ' in l:
        peaks[ctx] = lines[i:i + 8]
    if re.search(r'llama_kv_cache: size =|llama_memory_recurrent: size =', l):
        other.append((ctx, l.split(' I ')[-1].strip()[:150]))
for c in sorted(comp):
    print(f'  context {c}{" (draft)" if c > 1 else ""}: ' + '  '.join(f'{d} {s:.0f} MiB' for d, s in comp[c].items()))
for c, l in other:
    print(f'  context {c}: {l}')
for c in sorted(peaks):
    print(f'  context {c} largest tensors at the compute peak:')
    for l in peaks[c][:8]:
        print('    ' + re.sub(r'^\[\d+\] [\d.]+ W ?', '', l)[:130])
PY
  P=$(pgrep -u chacha -f 'port 48805' | head -1); [ -n "$P" ] && kill $P; sleep 8
done
rm -rf $work
