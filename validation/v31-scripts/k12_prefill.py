#!/usr/bin/env python3
# k12_prefill.py <label>=<prof dir> ... : the kernels of the prefill of the last request of decode-profile.sh traces (first GPU), side by side: ms and dispatches over the whole prefill (the prompt_ms before the decode window), wall and GPU busy first. K12_TOP: rows (default 40).
import collections, csv, json, os, sys


def name(n):
    n = n.replace('(anonymous namespace)::', '').replace('void ', '').strip()
    out, depth = [], 0
    for c in n:
        if c == '<': depth += 1
        elif c == '>': depth -= 1
        elif c == '(' and depth == 0: break
        out.append(c)
    return ''.join(out)[:100]


cols = []
for arg in sys.argv[1:]:
    label, d = arg.split('=', 1)
    t = json.load(open(d + '/answer.json'))['timings']
    by = {}
    for r in csv.DictReader(open(d + '/trace_kernel_trace.csv')):
        by.setdefault(r.get('Agent_Id', ''), []).append((int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Kernel_Name']))
    ev = sorted(sorted(by.items())[0][1])
    t_end = max(e for _, e, _ in ev)
    t1 = t_end - t['predicted_ms'] * 1e6
    t0 = t1 - t['prompt_ms'] * 1e6
    ev = [x for x in ev if t0 <= x[0] < t1]
    cnt, tim = collections.Counter(), collections.Counter()
    for s, e, n in ev:
        cnt[name(n)] += 1; tim[name(n)] += (e - s) / 1e6
    print('%s: prefill %.0f ms (%d tokens, %.0f t/s), %d dispatches, GPU busy %.0f ms' % (
        label, t['prompt_ms'], t['prompt_n'], t['prompt_per_second'], len(ev), sum(tim.values())))
    cols.append((label, cnt, tim))
keys = sorted(set(k for _, c, _ in cols for k in c), key=lambda k: -max(t[k] for _, _, t in cols))
print('%-100s' % 'kernel' + ''.join('  %16s' % l for l, _, _ in cols))
for k in keys[:int(os.environ.get('K12_TOP', 40))]:
    print('%-100s' % k + ''.join('  %6dx %6.0fms' % (c[k], t[k]) if c[k] else '  %16s' % '-' for _, c, t in cols))
