#!/usr/bin/env python3
# k6_apiseq.py <prof dir> [n, default 120] [min idle share, default 0.8] : the host HIP call sequence (runs collapsed: function, count, host time, thread) during the first mostly idle big pass of a dp2.sh DP_HIP=1 trace (first GPU; a pass of K2_BIG dispatches or more whose idle share is above the threshold), and the kernels dispatched in it by count. Shows what the host does when a pass runs slowly (uncaptured launches, blocking copies).
import collections, csv, glob, os, sys

GAP = float(os.environ.get('K2_GAP', 150)) * 1e3
BIG = int(os.environ.get('K2_BIG', 600))
d = sys.argv[1]; n_show = int(sys.argv[2]) if len(sys.argv) > 2 else 120; share = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8
by = collections.defaultdict(list)
for r in csv.DictReader(open(glob.glob(d + '/**/*kernel_trace.csv', recursive=True)[0])):
    by[r.get('Agent_Id', '')].append((int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Kernel_Name']))
ev = sorted(sorted(by.items())[0][1])
passes, cur, end = [], [], None
for s, e, n in ev:
    if end is not None and s - end > GAP:
        passes.append(cur); cur = []
    cur.append((s, e, n)); end = e if end is None else max(end, e)
passes.append(cur)
pick = None
for p in passes[len(passes) // 2:]:
    if len(p) < BIG: continue
    busy, e0 = 0.0, p[0][0]
    for s, e, n in p:
        if e > e0: busy += e - max(s, e0); e0 = e
    if 1 - busy / (e0 - p[0][0]) >= share:
        pick = (p, e0, busy); break
if not pick:
    sys.exit('no mostly idle big pass')
p, e0, busy = pick
t0 = p[0][0]
print('pass: %d dispatches, wall %.2f ms, busy %.2f ms' % (len(p), (e0 - t0) / 1e6, busy / 1e6))
kc = collections.Counter(n.replace('void ', '').replace('(anonymous namespace)::', '').split('(')[0][:70] for _, _, n in p)
for k, c in kc.most_common(25):
    print('   %5d  %s' % (c, k))
api = []
for r in csv.DictReader(open(glob.glob(d + '/**/*hip_api_trace.csv', recursive=True)[0])):
    s, e = int(r['Start_Timestamp']), int(r['End_Timestamp'])
    if s >= t0 - 2e6 and s <= e0:
        api.append((s, e, r['Function'], r['Thread_Id']))
api.sort()
skip = ('hipSetDevice', 'hipGetDevice', 'hipGetLastError', 'hipStreamGetCaptureInfo_v2', 'hipGetDevicePropertiesR0600')
runs = []
for s, e, f, th in api:
    if f in skip: continue
    if runs and runs[-1][0] == f and runs[-1][1] == th:
        runs[-1][2] += 1; runs[-1][3] += e - s
    else:
        runs.append([f, th, 1, e - s, s])
tot = collections.Counter(); totc = collections.Counter()
for f, th, c, dur, s in runs:
    tot[f] += dur; totc[f] += c
print('host calls in the pass:', ', '.join('%s %d x %.1f ms' % (f, totc[f], tot[f] / 1e6) for f in sorted(tot, key=lambda f: -tot[f])))
for f, th, c, dur, s in runs[:n_show]:
    print('  %+9.2f ms  %-28s x%-4d %8.0f us  thread %s' % ((s - t0) / 1e6, f, c, dur / 1e3, th[-3:]))
