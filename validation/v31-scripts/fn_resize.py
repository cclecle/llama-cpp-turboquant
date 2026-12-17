#!/usr/bin/env python3
# fn_resize.py <Qwen3.8-Flash-Next.ini> [RUNG=GiB ...] : 2026-12-05 hot-set sizes of the Flash-Next rungs after the v31
# VRAM savings and spec-draft-n-ubatch 256, and the VISION rungs of the normal line (copies of :XL / :M / :S with the
# mmproj and a smaller hot set). Run again with RUNG=GiB to change a size; VISION sections are rebuilt each time.
import re, sys
HOT = {'XL': 31, 'M': 31, 'S': 32, 'HQ:XL': 29, 'HQ:M': 30, 'HQ:S': 30, 'XL:VISION': 28, 'M:VISION': 29, 'S:VISION': 30}
HOT.update({k: int(v) for k, v in (x.split('=') for x in sys.argv[2:])})
f = sys.argv[1]
s = open(f).read()
s = re.split(r'(?m)^; VISION rungs of the normal line', s)[0].rstrip('\n') + '\n'
def setsec(s, rung, fn):
    parts = re.split(r'(?m)^(?=\[)', s)
    for i, p in enumerate(parts):
        if p.startswith('[Qwen3.8-Flash-Next:%s]' % rung):
            parts[i] = fn(p)
            return ''.join(parts)
    raise SystemExit('no rung ' + rung)
def hotline(g, q5):
    return 'moe-hot-experts = /opt/llamacpp-config/DUALGPU/hot/Qwen3.8-Flash-Next-%s-%dg-census.txt' % ('Q5_K_XL' if q5 else 'Q4_K_XL', g)
for r in ('XL', 'M', 'S', 'HQ:XL', 'HQ:M', 'HQ:S'):
    s = setsec(s, r, lambda p, r=r: re.sub(r'(?m)^moe-hot-experts = .*$', hotline(HOT[r], r.startswith('HQ')), p))
out = ['', '; VISION rungs of the normal line (2026-12-05, the user: the IQ4_XS rungs carried the vision): the same rung with the',
       '; mmproj and its checkpoints; the encoder sits on the first card, paid with a smaller hot set.']
for r in ('XL', 'M', 'S'):
    sec = [p for p in re.split(r'(?m)^(?=\[)', s) if p.startswith('[Qwen3.8-Flash-Next:%s]' % r)][0]
    body = [l for l in sec.split('\n')[1:] if l.strip() and not l.startswith(';')]
    body = [hotline(HOT[r + ':VISION'], False) if l.startswith('moe-hot-experts') else l for l in body]
    out += ['[Qwen3.8-Flash-Next:%s:VISION]' % r] + body + ['mmproj = /mnt/gguf/mmproj-Qwen3.8-Flash-Next.gguf', 'no-mmproj = false', 'mtmd-checkpoints = true', '']
open(f, 'w', newline='\n').write(s + '\n'.join(out))
print({k: HOT[k] for k in HOT})
