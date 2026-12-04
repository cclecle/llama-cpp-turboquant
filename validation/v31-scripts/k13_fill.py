#!/usr/bin/env python3
# k13_fill.py <prof dir> <f9 log> : attention kernel time per ubatch for each turn of an f9-fill.sh trace (first GPU). The trace is cut into turns at idle gaps of more than 2 s. Per turn: the prefill attention kernels (flash_attn_ext_f16 with their instance, the mask compaction, the q8_0 -> f16 conversion, the stream-k fixup), calls and ms, then ms per ubatch = total / (new tokens / K13_UB, default 2048).
import collections, csv, glob, os, re, sys

d, log = sys.argv[1], sys.argv[2]
ub = int(os.environ.get('K13_UB', 2048))
turns = [(m.group(1), int(m.group(2)), int(m.group(3))) for m in re.finditer(r'turn (\S+)\s+fill\s+(\d+)\s+new\s+(\d+)', open(log).read())]
f = glob.glob(d + '/**/*kernel_trace.csv', recursive=True)[0]
by = {}
for r in csv.DictReader(open(f)):
    by.setdefault(r.get('Agent_Id', ''), []).append((int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Kernel_Name']))
ev = sorted(sorted(by.items())[0][1])
bursts, cur = [], [ev[0]]
for x in ev[1:]:
    if x[0] - cur[-1][1] > 2e9:
        bursts.append(cur); cur = []
    cur.append(x)
bursts.append(cur)
# the model load is a burst too: keep the last len(turns)
bursts = bursts[-len(turns):]


def key(n):
    n = n.replace('(anonymous namespace)::', '').replace('void ', '')
    m = re.match(r'(flash_attn_ext_f16)<(\d+), (\d+), (\d+), (\d+), (\w+), (\w+), (\w+)', n)
    if m:
        return 'flash_attn_ext_f16<%s,%s,%s,%s>%s' % (m.group(2), m.group(3), m.group(4), m.group(5), ' sparse' if m.group(8) in ('true', '1') else '')
    for k in ('flash_attn_mask_to_sparse_indices', 'dequantize_block_q8_0_f16', 'flash_attn_stream_k_fixup', 'flash_attn_tile', 'flash_attn_ext_vec', 'flash_attn_mask_to_KV_max', 'flash_attn_combine_results'):
        if k in n:
            return k
    return None


for (kind, fill, new), b in zip(turns, bursts):
    tim, cnt = collections.Counter(), collections.Counter()
    for s, e, n in b:
        k = key(n)
        if k:
            tim[k] += (e - s) / 1e6; cnt[k] += 1
    nub = max(1, (new + ub - 1) // ub)
    tot = sum(tim.values())
    print('trace turn %-7s fill %6d new %6d: attention %8.1f ms, %7.1f ms per ubatch (%d ubatches), GPU busy %.0f ms, wall %.0f ms' % (
        kind, fill, new, tot, tot / nub, nub, sum((e - s) for s, e, _ in b) / 1e6, (b[-1][1] - b[0][0]) / 1e6))
    for k, v in sorted(tim.items(), key=lambda x: -x[1]):
        print('    %-44s %6dx %9.1f ms' % (k, cnt[k], v))
