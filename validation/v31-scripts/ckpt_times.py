#!/usr/bin/env python3
# ckpt_times.py <server log>... : context checkpoint cost per log. "create" = the time between the line before a
# "created context checkpoint" line and that line when the line before is a restore / superseding / checking line
# (nothing else runs between them), "restore" = "checking checkpoint" -> "restored context checkpoint".
# Prints each measured create / restore (ms, size MiB) and the medians.
import re, statistics, sys

TS = re.compile(r'^(\d+)\.(\d+)\.(\d+)\.(\d+) ')

def ts(l):
    m = TS.match(l)
    if not m:
        return None
    a, b, c, d = map(int, m.groups())
    return a*60 + b + c/1e3 + d/1e6

for f in sys.argv[1:]:
    lines = [l for l in open(f, errors='ignore').read().split('\n') if TS.match(l)]
    cre, res = [], []
    for i in range(1, len(lines)):
        l, p = lines[i], lines[i - 1]
        size = re.search(r'size = ([\d.]+) MiB', l)
        if 'created context checkpoint' in l and re.search(r'restored context checkpoint|superseding context checkpoint|checking checkpoint', p):
            cre.append(((ts(l) - ts(p))*1e3, float(size.group(1)) if size else 0))
        if 'restored context checkpoint' in l and 'checking checkpoint' in p:
            res.append(((ts(l) - ts(p))*1e3, float(size.group(1)) if size else 0))
    print('== %s' % f)
    for name, v in (('create', cre), ('restore', res)):
        if v:
            print('  %-7s n=%d median %.1f ms | %s' % (name, len(v), statistics.median(x[0] for x in v),
                  ' '.join('%.1f(%.0fMiB)' % x for x in v[:8])))
        else:
            print('  %-7s none' % name)
