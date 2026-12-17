#!/usr/bin/env python3
# v7-table.py <v7-smoke output file> : one line per rung and build from the v7-smoke.py output (load s, short / 8k /
# follow-up: prompt tokens processed, prefill and decode t/s, peak VRAM, server alive), then v31dev against v30.
import re, sys
rows, cur = {}, None
for l in open(sys.argv[1], errors='ignore'):
    m = re.match(r'### (\S+) (\S+)(?: \(dev [0-9,]+\))?: (.*)', l)
    if m:
        cur = rows.setdefault((m.group(2), m.group(1)), {'load': m.group(3)})
        continue
    m = re.match(r'\s+(short|8k|follow-up)\s+prompt_n\s+(\d+) cache_n\s+(-?\d+) pp\s+([\d.]+) t/s \| gen\s+(\d+) tok\s+([\d.]+) t/s draft (\S+) \| md5 (\w+)', l)
    if m and cur is not None:
        cur[m.group(1)] = (int(m.group(2)), int(m.group(3)), float(m.group(4)), int(m.group(5)), float(m.group(6)), m.group(7), m.group(8))
        continue
    m = re.match(r'\s+(short|8k|follow-up)\s+(HTTP .*|request failed.*)', l)
    if m and cur is not None:
        cur[m.group(1)] = m.group(2)[:60]
    m = re.search(r'server alive at the end: (\w+), peak VRAM (\d+) / (\d+) MiB, suspicious log lines (\d+)', l)
    if m and cur is not None:
        cur['end'] = (m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)))
def f(r, k):
    v = r.get(k)
    if v is None: return '-'
    if isinstance(v, str): return v
    return 'pn %5d pp %6.0f tg %6.2f (%d tok, draft %s)' % (v[0], v[2], v[4], v[3], v[5])
for (rung, b), r in rows.items():
    e = r.get('end', ('?', 0, 0, 0))
    print('%-34s %-7s %-16s | 8k %s | fu %s | vram %d/%d alive %s' % (rung, b, r['load'][:16], f(r, '8k'), f(r, 'follow-up'), e[1], e[2], e[0]))
print()
print('%-34s %21s %21s %23s %18s' % ('rung', 'prefill 8k v30->v31', 'decode 8k v30->v31', 'decode short v30->v31', 'peak VRAM delta'))
for rung in dict.fromkeys(k[0] for k in rows):
    a, b = rows.get((rung, 'v30'), {}), rows.get((rung, 'v31dev'), {})
    def pair(k, i):
        x, y = a.get(k), b.get(k)
        if not isinstance(x, tuple) or not isinstance(y, tuple): return 'n/a'
        return '%7.1f %7.1f %+5.1f%%' % (x[i], y[i], 100.0*(y[i] - x[i])/x[i])
    ea, eb = a.get('end'), b.get('end')
    dv = '%+d / %+d MiB' % (eb[1] - ea[1], eb[2] - ea[2]) if ea and eb else 'n/a'
    print('%-34s %21s %21s %23s %18s' % (rung, pair('8k', 2), pair('8k', 4), pair('short', 4), dv))
