#!/usr/bin/env python3
# k3_seq.py <prof dir> [first pass, default 400] [count, default 40] : the pass sequence of a decode-profile.sh trace (first GPU): per dispatch run (split at idle gaps above K2_GAP us, default 150) the idle before it, its wall, busy, dispatch count and its last kernel.
import collections, csv, os, sys

GAP = float(os.environ.get('K2_GAP', 150)) * 1e3
d = sys.argv[1]; first = int(sys.argv[2]) if len(sys.argv) > 2 else 400; count = int(sys.argv[3]) if len(sys.argv) > 3 else 40
by = collections.defaultdict(list)
for r in csv.DictReader(open(d + '/trace_kernel_trace.csv')):
    by[r.get('Agent_Id', '')].append((int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Kernel_Name']))
ev = sorted(sorted(by.items())[0][1])
passes, cur, last = [], [], None
for s, e, n in ev:
    if last is not None and s - last > GAP:
        passes.append(cur); cur = []
    cur.append((s, e, n)); last = e if last is None else max(last, e)
passes.append(cur)
passes = passes[-first:][:count] if first > 0 else passes[:count]
prev = None
for p in passes:
    busy, end = 0.0, p[0][0]
    for s, e, n in p:
        if e > end: busy += e - max(s, end); end = e
    short = lambda n: n.replace('void ', '').replace('(anonymous namespace)::', '').split('(')[0][:60]
    print('gap %7.0f us  wall %8.0f us  busy %8.0f us  n %5d  first %-40s last %s' % ((p[0][0] - prev) / 1e3 if prev else 0, (end - p[0][0]) / 1e3, busy / 1e3, len(p), short(p[0][2])[:40], short(p[-1][2])))
    prev = end
