#!/usr/bin/env python3
# k8_before.py <prof dir> <kernel substring> [top 30] : what runs before each dispatch of a kernel (first GPU, the last request's decode window): the name of the previous dispatch that is not the kernel itself, counted per step, and how often the kernel follows itself (a run). For quantize_q8_1: which producers feed the quantized mat-vecs, and how many mat-vecs in a row share one input.
import collections, csv, glob, json, sys

d, pat = sys.argv[1], sys.argv[2]; top = int(sys.argv[3]) if len(sys.argv) > 3 else 30
t = json.load(open(d + '/answer.json'))['timings']
steps = t['predicted_n'] - (t.get('draft_n_accepted') or 0)
by = collections.defaultdict(list)
for r in csv.DictReader(open(glob.glob(d + '/**/*kernel_trace.csv', recursive=True)[0])):
    by[r.get('Agent_Id', '')].append((int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Kernel_Name']))
ev = sorted(sorted(by.items())[0][1])
t_end = max(e for _, e, _ in ev)
ev = [x for x in ev if x[0] >= t_end - t['predicted_ms'] * 1e6]


def name(n):
    n = n.replace('(anonymous namespace)::', '').replace('void ', '').strip()
    out, depth = [], 0
    for c in n:
        if c == '<': depth += 1
        elif c == '>': depth -= 1
        elif c == '(' and depth == 0: break
        out.append(c)
    return ''.join(out)[:90]


prev2 = collections.Counter(); n_hit = 0
for i, (s, e, n) in enumerate(ev):
    if pat not in n: continue
    n_hit += 1
    a = name(ev[i - 1][2]) if i > 0 else '-'
    b = name(ev[i - 2][2]) if i > 1 else '-'
    prev2[(b, a)] += 1
print('%s: %.1f per step' % (pat, n_hit / steps))
for (b, a), c in prev2.most_common(top):
    print('  %6.1fx  %s  ->  %s' % (c / steps, b, a))
