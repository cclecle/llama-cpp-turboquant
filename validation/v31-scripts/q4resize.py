#!/usr/bin/env python3
# q4resize.py : spend the VRAM freed by spec-draft-n-ubatch 256 on the Qwen4 rungs of /opt/llamacpp-config (2026-12-05):
# expert blocks back from the CPU where a rung had some, more context where every expert was already in VRAM.
import re
S = {  # SINGLEGPU: CPU expert blocks
    'XXL:SHQ': r'([3-9]|[1-3][0-9])', 'XXL:SHQ:VISION': r'([3-9]|[1-3][0-9])',
    'XL:SHQ': r'(22|24|26|28|30|32|34|36|37|38|39)', 'XL:SHQ:VISION': r'(18|20|22|24|26|28|30|32|34|36|37|38|39)',
    'M:SHQ': r'(30|32|34|36|37|38)', 'S:SHQ': r'(32|34|36|37|38)', 'M:SHQ:VISION': r'(32|34|36|37|38)',
}
DC = {'HQ': 524288, 'HQ:M': 507904, 'HQ:S': 507904, 'HQ:XXL': 507904, 'HQ:VISION': 491520,
      'HQ:M:VISION': 458752, 'HQ:S:VISION': 458752, 'HQ:XXL:VISION': 458752}
DO = {'HQ:XXXL': r'(1[3-9]|[23][0-9])', 'HQ:XXXL:VISION': r'[1-3][0-9]'}
def fix(f, C, OT):
    s = open(f).read()
    out = []
    for p in re.split(r'(?m)^(?=\[)', s):
        m = re.match(r'\[Qwen4-35B-A3B:([^\]]+)\]', p)
        if m and m.group(1) in C:
            p, n = re.subn(r'(?m)^c = \d+', 'c = %d' % C[m.group(1)], p); assert n == 1
        if m and m.group(1) in OT:
            p, n = re.subn(r'(?m)^(ot = per_layer_token_embd=CPU,blk\\.).*?(\\.ffn)', lambda k: k.group(1) + OT[m.group(1)] + k.group(2), p); assert n == 1
        out.append(p)
    open(f, 'w', newline='\n').write(''.join(out))
fix('/opt/llamacpp-config/SINGLEGPU/Qwen4-35B-A3B.ini', {}, S)
fix('/opt/llamacpp-config/DUALGPU/Qwen4-35B-A3B.ini', DC, DO)
print('ok')

# comments: the per-slot context and the probe line of each rung
PEAK = {'XXL:SHQ': '31326 (31493 on a 32k request)', 'XL:SHQ': '30967', 'M:SHQ': '31224', 'S:SHQ': '31165', 'XXL:SHQ:VISION': '31380',
        'XL:SHQ:VISION': '30818', 'M:SHQ:VISION': '31334', 'HQ': '30844', 'HQ:M': None, 'HQ:S': '31290', 'HQ:XXL': None,
        'HQ:VISION': '31316 / 30204', 'HQ:M:VISION': '31311 / 30199', 'HQ:S:VISION': '31386 / 30275',
        'HQ:XXL:VISION': '31210 / 30098', 'HQ:XXXL': '31276 (31408 on a 32k request)', 'HQ:XXXL:VISION': '31162 / 30049'}
import sys
PEAK.update(dict(x.split('=', 1) for x in sys.argv[1:]))
for f in ('/opt/llamacpp-config/SINGLEGPU/Qwen4-35B-A3B.ini', '/opt/llamacpp-config/DUALGPU/Qwen4-35B-A3B.ini'):
    L = open(f).read().split('\n')
    for i, l in enumerate(L):
        m = re.match(r'\[Qwen4-35B-A3B:([^\]]+)\]', l)
        if not m:
            continue
        kv = {}
        for x in L[i + 1:]:
            if x.startswith('['): break
            k = re.match(r'(\S+) = (.*)', x)
            if k: kv.setdefault(k.group(1), k.group(2))
        cpu = re.search(r'blk\\.(.*?)\\.ffn', kv['ot'])
        j = i - 1
        while j >= 0 and L[j].startswith(';'):
            if L[j].startswith('; per slot ctx'):
                L[j] = re.sub(r'ctx \d+', 'ctx %d' % (int(kv['c']) // int(kv['np'])), L[j])
            elif L[j].startswith('; PROBED'):
                note = L[j].split('Draft note: ', 1)[1] if 'Draft note: ' in L[j] else ''
                L[j] = '; PROBED 2026-12-05 on v31 (1 short request; resized after spec-draft-n-ubatch 256): c %s, ub %s, draft n-max 2, expert blocks on CPU: %s; peak VRAM %s MiB. Draft note: %s' % (
                    kv['c'], kv['ub'], cpu.group(1) if cpu else 'none', PEAK[m.group(1)], note)
            j -= 1
    open(f, 'w', newline='\n').write('\n'.join(L))
print('comments ok')
