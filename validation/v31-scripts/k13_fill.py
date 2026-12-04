#!/usr/bin/env python3
# k13_fill.py <prof dir> <f9 log> : attention kernel time per ubatch for each turn of an f9-fill.sh trace (first GPU). Each turn is the window between the CLOCK_MONOTONIC stamps f9_fill.py printed for it. Per turn: the prefill attention kernels (flash_attn_ext_f16 with their instance, the mask compaction, the q8_0 -> f16 conversion, the stream-k fixup), calls and ms, then ms per ubatch = total * K13_UB / new tokens (K13_UB default 2048).
import collections, csv, glob, os, re, sys

d, log = sys.argv[1], sys.argv[2]
ub = int(os.environ.get('K13_UB', 2048))
turns = [(m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)))
         for m in re.finditer(r'turn (\S+)\s+fill\s+(\d+)\s+new\s+(\d+).*mono (\d+) (\d+)', open(log).read())]
f = glob.glob(d + '/**/*kernel_trace.csv', recursive=True)[0]
by = {}
for r in csv.DictReader(open(f)):
    by.setdefault(r.get('Agent_Id', ''), []).append((int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Kernel_Name']))
ev = sorted(sorted(by.items())[0][1])
bursts = [[x for x in ev if t0 <= x[0] < t1] for _, _, _, t0, t1 in turns]


def key(n):
    n = n.replace('(anonymous namespace)::', '').replace('void ', '')
    m = re.match(r'(flash_attn_ext_f16)<(\d+), (\d+), (\d+), (\d+), (\w+), (\w+), (\w+)', n)
    if m:
        return 'flash_attn_ext_f16<%s,%s,%s,%s>%s' % (m.group(2), m.group(3), m.group(4), m.group(5), ' sparse' if m.group(8) in ('true', '1') else '')
    for k in ('flash_attn_mask_to_sparse_indices', 'dequantize_block_q8_0_f16', 'flash_attn_stream_k_fixup', 'flash_attn_tile', 'flash_attn_ext_vec', 'flash_attn_mask_to_KV_max', 'flash_attn_combine_results'):
        if k in n:
            return k
    return None


for (kind, fill, new, _, _), b in zip(turns, bursts):
    tim, cnt = collections.Counter(), collections.Counter()
    for s, e, n in b:
        k = key(n)
        if k:
            tim[k] += (e - s) / 1e6; cnt[k] += 1
    tot = sum(tim.values())
    print('trace turn %-7s fill %6d new %6d: attention %8.1f ms, %7.1f ms per ubatch, GPU busy %.0f ms' % (
        kind, fill, new, tot, tot * ub / max(1, new), sum((e - s) for s, e, _ in b) / 1e6))
    for k, v in sorted(tim.items(), key=lambda x: -x[1]):
        print('    %-44s %6dx %9.1f ms' % (k, cnt[k], v))
