#!/usr/bin/env python3
# k1_kernels.py <label>=<prof dir> ... : every kernel per decode step, side by side for several decode-profile.sh traces
# (one column pair per trace: dispatches per step, us per step), first GPU only. The decode window starts after the
# last predicted_ms of the trace (the request's decode ends the trace); steps = predicted_n - draft_n_accepted from the trace's answer.json. Names keep their template arguments (the type / variant that fired).
import collections, csv, json, sys


def name(n):
    n = n.replace('(anonymous namespace)::', '').replace('void ', '').strip()
    out, depth = [], 0
    for c in n:
        if c == '<': depth += 1
        elif c == '>': depth -= 1
        elif c == '(' and depth == 0: break
        out.append(c)
    return ''.join(out)[:110]


cols = []
for arg in sys.argv[1:]:
    label, d = arg.split('=', 1)
    t = json.load(open(d + '/answer.json'))['timings']
    steps = t['predicted_n'] - (t.get('draft_n_accepted') or 0)
    by = collections.defaultdict(list)
    for r in csv.DictReader(open(d + '/trace_kernel_trace.csv')):
        by[r.get('Agent_Id', '')].append((int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Kernel_Name']))
    ev = sorted(sorted(by.items())[0][1])
    t_end = max(e for _, e, _ in ev)
    ev = [x for x in ev if x[0] >= t_end - t['predicted_ms'] * 1e6]
    cnt, tim = collections.Counter(), collections.Counter()
    for s, e, n in ev:
        cnt[name(n)] += 1; tim[name(n)] += (e - s) / 1e3
    wall = (ev[-1][1] - ev[0][0]) / 1e6
    print('%s: %d steps, %.1f tok/step, %.2f ms/step wall, %.0f kernels/step, GPU %.2f ms/step' % (
        label, steps, t['predicted_n'] / steps, wall / steps, len(ev) / steps, sum(tim.values()) / steps / 1e3))
    cols.append((label, steps, cnt, tim))

keys = sorted(set(k for _, _, c, _ in cols for k in c), key=lambda k: -max(t[k] / s for _, s, _, t in cols))
print('%-110s' % 'kernel' + ''.join('  %18s' % l for l, _, _, _ in cols))
for k in keys:
    print('%-110s' % k + ''.join('  %6.1fx %8.0fus' % (c[k] / s, t[k] / s) if c[k] else '  %18s' % '-' for _, s, c, t in cols))
