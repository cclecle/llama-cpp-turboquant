#!/usr/bin/env python3
# k5_hipcalls.py <label>=<prof dir> ... : the host's HIP calls per decode step (a dp2.sh trace with DP_HIP=1, the last request's decode window = the last predicted_ms of the kernel trace): count and host time per function, side by side. Graph captures, instantiations and in-place updates show here, and direct (uncaptured) kernel launches.
import collections, csv, glob, json, sys

cols = []
for arg in sys.argv[1:]:
    label, d = arg.split('=', 1)
    t = json.load(open(d + '/answer.json'))['timings']
    steps = t['predicted_n'] - (t.get('draft_n_accepted') or 0)
    t_end = 0
    for r in csv.DictReader(open(glob.glob(d + '/**/*kernel_trace.csv', recursive=True)[0])):
        t_end = max(t_end, int(r['End_Timestamp']))
    t0 = t_end - t['predicted_ms'] * 1e6
    cnt, tim = collections.Counter(), collections.Counter()
    for r in csv.DictReader(open(glob.glob(d + '/**/*hip_api_trace.csv', recursive=True)[0])):
        s, e = int(r['Start_Timestamp']), int(r['End_Timestamp'])
        if s < t0 or s > t_end: continue
        cnt[r['Function']] += 1; tim[r['Function']] += (e - s) / 1e3
    cols.append((label, steps, cnt, tim))
    print('%s: %d steps, %.2f tok/step' % (label, steps, t['predicted_n'] / steps))
keys = sorted(set(k for _, _, c, _ in cols for k in c), key=lambda k: -max(t[k] / s for _, s, _, t in cols))
print('%-36s' % 'HIP call (per step)' + ''.join('  %20s' % l for l, _, _, _ in cols))
for k in keys[:40]:
    print('%-36s' % k + ''.join('  %8.1fx %9.0fus' % (c[k] / s, t[k] / s) for _, s, c, t in cols))
