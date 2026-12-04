#!/usr/bin/env python3
# k2_passes.py <label>=<prof dir> ... : where the wall time of a decode step goes, per pass type, for several decode-profile.sh traces (first GPU). The decode window is the last predicted_ms of the trace. Passes are dispatch runs separated by more than K2_GAP us of idle (default 150); "big" passes (target verify / decode) have at least K2_BIG dispatches (default 600), the others are draft or helper passes. Per step: count, wall, busy (union), idle inside, dispatches; and the idle between passes. K2_KERNELS=big|small: also the kernel list of that pass type (dispatches and us per step).
import collections, csv, json, os, sys

GAP = float(os.environ.get('K2_GAP', 150)) * 1e3
BIG = int(os.environ.get('K2_BIG', 600))
KERN = os.environ.get('K2_KERNELS', '')


def name(n):
    n = n.replace('(anonymous namespace)::', '').replace('void ', '').strip()
    out, depth = [], 0
    for c in n:
        if c == '<': depth += 1
        elif c == '>': depth -= 1
        elif c == '(' and depth == 0: break
        out.append(c)
    return ''.join(out)[:100]

for arg in sys.argv[1:]:
    label, d = arg.split('=', 1)
    t = json.load(open(d + '/answer.json'))['timings']
    steps = t['predicted_n'] - (t.get('draft_n_accepted') or 0)
    by = collections.defaultdict(list)
    for r in csv.DictReader(open(d + '/trace_kernel_trace.csv')):
        by[r.get('Agent_Id', '')].append((int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Kernel_Name']))
    ev = sorted(sorted(by.items())[0][1])
    t_end = max(x[1] for x in ev)
    ev = [x for x in ev if x[0] >= t_end - t['predicted_ms'] * 1e6]
    passes, cur, last = [], [], None
    for s, e, n in ev:
        if last is not None and s - last > GAP:
            passes.append(cur); cur = []
        cur.append((s, e, n)); last = e if last is None else max(last, e)
    passes.append(cur)
    agg = {'big': [0, 0.0, 0.0, 0], 'small': [0, 0.0, 0.0, 0]}
    between = 0.0
    cnt, tim = collections.Counter(), collections.Counter()
    for i, p in enumerate(passes):
        k = 'big' if len(p) >= BIG else 'small'
        busy, end = 0.0, p[0][0]
        for s, e, n in p:
            if k == KERN: cnt[name(n)] += 1; tim[name(n)] += (e - s) / 1e3
            if e > end: busy += e - max(s, end); end = e
        a = agg[k]; a[0] += 1; a[1] += end - p[0][0]; a[2] += busy; a[3] += len(p)
        if i: between += p[0][0] - max(x[1] for x in passes[i - 1])
    wall = (ev[-1][1] - ev[0][0]) / 1e6
    print('%s: %d steps, %.2f tok/step, traced wall %.2f ms/step, idle between passes %.2f ms/step' % (label, steps, t['predicted_n'] / steps, wall / steps, between / 1e6 / steps))
    for k, (n, w, b, c) in agg.items():
        if n:
            print('  %-5s %5.2f passes/step  wall %6.2f ms/step (%.2f ms/pass)  busy %6.2f  idle inside %5.2f  dispatches %6.0f/step (%.0f/pass)' % (k, n / steps, w / 1e6 / steps, w / 1e6 / n, b / 1e6 / steps, (w - b) / 1e6 / steps, c / steps, c / n))
    for k in sorted(tim, key=lambda k: -tim[k]):
        print('    %-100s %7.1fx %8.0fus' % (k, cnt[k] / steps, tim[k] / steps))
