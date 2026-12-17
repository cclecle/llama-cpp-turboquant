#!/usr/bin/env python3
# k10_layer.py <prof dir> <anchor kernel substring> [occurrence, default 200] [count, default 1] : the dispatch sequence between two consecutive dispatches of an anchor kernel (first GPU, the last request's decode window): name, start offset (us), duration (us), gap before (us). Shows the kernels of one layer of a pass in order.
import csv, json, sys

d, pat = sys.argv[1], sys.argv[2]
occ = int(sys.argv[3]) if len(sys.argv) > 3 else 200
cnt = int(sys.argv[4]) if len(sys.argv) > 4 else 1


def name(n):
    n = n.replace('(anonymous namespace)::', '').replace('void ', '').strip()
    out, depth = [], 0
    for c in n:
        if c == '<': depth += 1
        elif c == '>': depth -= 1
        elif c == '(' and depth == 0: break
        out.append(c)
    return ''.join(out)[:90]


t = json.load(open(d + '/answer.json'))['timings']
by = {}
for r in csv.DictReader(open(d + '/trace_kernel_trace.csv')):
    by.setdefault(r.get('Agent_Id', ''), []).append((int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Kernel_Name']))
ev = sorted(sorted(by.items())[0][1])
t_end = max(e for _, e, _ in ev)
ev = [x for x in ev if x[0] >= t_end - t['predicted_ms'] * 1e6]
idx = [i for i, x in enumerate(ev) if pat in x[2]]
a, b = idx[occ], idx[occ + cnt]
prev = ev[a - 1][1]
for s, e, n in ev[a:b]:
    print('%8.1f  %6.1f us  gap %6.1f  %s' % ((s - ev[a][0]) / 1e3, (e - s) / 1e3, (s - prev) / 1e3, name(n)))
    prev = e
print('%d dispatches, wall %.1f us' % (b - a, (ev[b][0] - ev[a][0]) / 1e3))
