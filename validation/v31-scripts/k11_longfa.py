#!/usr/bin/env python3
# k11_longfa.py <label>=<prof dir> ... : the attention cost of the long verify passes (more than 8 tokens: the passes that run mul_mat_q) against the short ones, first GPU, the last request's decode window. Per pass type: passes, us per pass of the flash attention kernels (flash_attn*, the q8_0 -> f16 conversions, the mask compaction), and the dispatch count per pass.
import csv, json, os, sys

GAP = float(os.environ.get('K2_GAP', 150)) * 1e3
BIG = int(os.environ.get('K2_BIG', 600))
for arg in sys.argv[1:]:
    label, d = arg.split('=', 1)
    t = json.load(open(d + '/answer.json'))['timings']
    by = {}
    for r in csv.DictReader(open(d + '/trace_kernel_trace.csv')):
        by.setdefault(r.get('Agent_Id', ''), []).append((int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Kernel_Name']))
    ev = sorted(sorted(by.items())[0][1])
    t_end = max(e for _, e, _ in ev)
    ev = [x for x in ev if x[0] >= t_end - t['predicted_ms'] * 1e6]
    passes, cur = [], [ev[0]]
    for x in ev[1:]:
        if x[0] - cur[-1][1] > GAP:
            passes.append(cur); cur = []
        cur.append(x)
    passes.append(cur)
    stat = {'long': [0, 0.0, 0, 0.0], 'short': [0, 0.0, 0, 0.0]}
    for p in passes:
        if len(p) < BIG:
            continue
        k = 'long' if any('mul_mat_q<' in n for _, _, n in p) else 'short'
        fa = sum((e - s) / 1e3 for s, e, n in p if 'flash_attn' in n or 'dequantize_block_q8_0_f16' in n)
        st = stat[k]; st[0] += 1; st[1] += fa; st[2] += len(p); st[3] += (p[-1][1] - p[0][0]) / 1e3
    for k, (n, fa, nd, wall) in stat.items():
        if n:
            print('%-10s %-5s passes %4d  attention %7.0f us/pass  wall %7.0f us/pass  dispatches %5.0f/pass' % (label, k, n, fa / n, wall / n, nd / n))
