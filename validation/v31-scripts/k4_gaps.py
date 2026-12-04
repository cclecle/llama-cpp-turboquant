#!/usr/bin/env python3
# k4_gaps.py <label>=<prof dir> ... : where the idle time of a traced decode goes (first GPU, the last request's decode window). Idle gaps between consecutive dispatches by size bucket (count and ms per step), and the big passes (K2_BIG dispatches or more, split at gaps above K2_GAP us) grouped by dispatch count: how many, mean wall, mean busy, mean idle gap before the pass. Passes of an unusual size are the long verify batches.
import collections, csv, json, os, sys

GAP = float(os.environ.get('K2_GAP', 150)) * 1e3
BIG = int(os.environ.get('K2_BIG', 600))
EDGES = [(0, 10), (10, 50), (50, 150), (150, 1000), (1000, 5000), (5000, 20000), (20000, 1e12)]

for arg in sys.argv[1:]:
    label, d = arg.split('=', 1)
    t = json.load(open(d + '/answer.json'))['timings']
    steps = t['predicted_n'] - (t.get('draft_n_accepted') or 0)
    by = collections.defaultdict(list)
    for r in csv.DictReader(open(d + '/trace_kernel_trace.csv')):
        by[r.get('Agent_Id', '')].append((int(r['Start_Timestamp']), int(r['End_Timestamp'])))
    ev = sorted(sorted(by.items())[0][1])
    t_end = max(e for _, e in ev)
    ev = [x for x in ev if x[0] >= t_end - t['predicted_ms'] * 1e6]
    cnt, tot = collections.Counter(), collections.Counter()
    passes, cur, end, gap_before = [], [], None, 0
    for s, e in ev:
        if end is not None:
            g = max(0, s - end)
            for lo, hi in EDGES:
                if lo * 1e3 <= g < hi * 1e3: cnt[lo] += 1; tot[lo] += g
            if g > GAP:
                passes.append((gap_before, cur)); cur = []; gap_before = g
        cur.append((s, e)); end = e if end is None else max(end, e)
    passes.append((gap_before, cur))
    print('%s: %d steps, %.2f tok/step, wall %.2f ms/step' % (label, steps, t['predicted_n'] / steps, (ev[-1][1] - ev[0][0]) / 1e6 / steps))
    for lo, hi in EDGES:
        print('  gaps %6d..%-8s us: %8.1f /step  %7.2f ms/step' % (lo, '%d' % hi if hi < 1e11 else '', cnt[lo] / steps, tot[lo] / 1e6 / steps))
    groups = collections.defaultdict(list)
    for g, p in passes:
        if len(p) < BIG: continue
        busy, e0 = 0.0, p[0][0]
        for s, e in p:
            if e > e0: busy += e - max(s, e0); e0 = e
        groups[len(p)].append((e0 - p[0][0], busy, g))
    for n, v in sorted(groups.items(), key=lambda x: -len(x[1]))[:14]:
        k = len(v)
        print('  big pass of %5d dispatches: %4d x  wall %6.2f ms  busy %6.2f ms  gap before %6.2f ms' % (n, k, sum(x[0] for x in v) / k / 1e6, sum(x[1] for x in v) / k / 1e6, sum(x[2] for x in v) / k / 1e6))
    rest = sorted(groups.items(), key=lambda x: -len(x[1]))[14:]
    if rest:
        v = [x for _, vv in rest for x in vv]; k = len(v)
        print('  other big passes (%d sizes):   %4d x  wall %6.2f ms  busy %6.2f ms  gap before %6.2f ms' % (len(rest), k, sum(x[0] for x in v) / k / 1e6, sum(x[1] for x in v) / k / 1e6, sum(x[2] for x in v) / k / 1e6))
