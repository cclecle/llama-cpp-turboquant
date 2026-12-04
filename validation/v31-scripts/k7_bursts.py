#!/usr/bin/env python3
# k7_bursts.py <prof dir> [min run, default 50] : runs of blocking host copies in a dp2.sh DP_HIP=1 trace (whole trace, all threads): consecutive hipMemcpyAsync + hipStreamSynchronize pairs. Prints the run lengths at or above the minimum with their count and mean duration, and the HIP calls just before one run of the most frequent length. A long run is a batched state read or write that goes tensor by tensor (checkpoints of speculative decoding under a tensor split).
import collections, csv, glob, sys

d = sys.argv[1]; min_run = int(sys.argv[2]) if len(sys.argv) > 2 else 50
skip = ('hipSetDevice', 'hipGetDevice', 'hipGetLastError', 'hipStreamGetCaptureInfo_v2', 'hipGetDevicePropertiesR0600', 'hipOccupancyMaxActiveBlocksPerMultiprocessor')
api = []
for r in csv.DictReader(open(glob.glob(d + '/**/*hip_api_trace.csv', recursive=True)[0])):
    if r['Function'] not in skip:
        api.append((int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Function']))
api.sort()
runs, i = [], 0
while i < len(api):
    s, e, f = api[i]
    if f == 'hipMemcpyAsync' and i + 1 < len(api) and api[i + 1][2] == 'hipStreamSynchronize':
        f = 'copy+sync'; e = api[i + 1][1]; i += 1
    if runs and runs[-1][0] == f:
        runs[-1][1] += 1; runs[-1][3] = e
    else:
        runs.append([f, 1, s, e])
    i += 1
big = [(k, r) for k, r in enumerate(runs) if r[0] == 'copy+sync' and r[1] >= min_run]
sizes = collections.defaultdict(list)
for k, r in big:
    sizes[r[1]].append((r[3] - r[2]) / 1e6)
print('%d runs of at least %d blocking copies, %.1f ms in total' % (len(big), min_run, sum(sum(v) for v in sizes.values())))
for n, v in sorted(sizes.items(), key=lambda x: -len(x[1]))[:12]:
    print('  %6d copies: %3d x, %.1f ms each' % (n, len(v), sum(v) / len(v)))
if big:
    top = max(sizes, key=lambda n: len(sizes[n]))
    k = [k for k, r in big if r[1] == top][len(sizes[top]) // 2]
    for r in runs[max(0, k - 12):k + 1]:
        print('     %-26s x%-5d %9.2f ms' % (r[0], r[1], (r[3] - r[2]) / 1e6))
