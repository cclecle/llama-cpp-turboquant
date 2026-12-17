#!/usr/bin/env python3
# ggufhdr.py <file.gguf> [regex] : GGUF header without numpy: scalar / short metadata, tensor count, and the tensors
# whose name matches regex (default: nextn|ple|per_layer), with type, shape and size.
import re, struct, sys
f = open(sys.argv[1], 'rb')
pat = re.compile(sys.argv[2] if len(sys.argv) > 2 else r'nextn|ple|per_layer')
rd = lambda fmt: struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
def rstr():
    n = rd('Q'); return f.read(n).decode('utf-8', 'replace')
T = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
def rval(t):
    if t in T: return rd(T[t])
    if t == 8: return rstr()
    if t == 9:
        et = rd('I'); n = rd('Q')
        v = [rval(et) for _ in range(n)]
        return v if n <= 48 and et != 8 else '<%d items>' % n
assert f.read(4) == b'GGUF'
ver = rd('I'); nt = rd('Q'); nkv = rd('Q')
kv = {}
for _ in range(nkv):
    k = rstr(); t = rd('I'); kv[k] = rval(t)
for k in ('general.name', 'general.file_type', 'general.size_label', 'split.no', 'split.count', 'split.tensors.count'):
    if k in kv: print(k, '=', kv[k])
for k, v in kv.items():
    if 'nextn' in k or 'block_count' in k or 'context_length' in k: print(k, '=', v)
NAMES = {0: 'F32', 1: 'F16', 7: 'Q8_0', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 30: 'BF16'}
tens = []
for _ in range(nt):
    n = rstr(); nd = rd('I'); dims = [rd('Q') for _ in range(nd)]; ty = rd('I'); off = rd('Q')
    tens.append((n, dims, ty, off))
print('tensors in this file:', nt)
import collections
c = collections.Counter(NAMES.get(t[2], str(t[2])) for t in tens)
print('types:', dict(c))
blk = sorted({int(m.group(1)) for t in tens for m in [re.match(r'blk\.(\d+)\.', t[0])] if m})
print('blocks:', (blk[0], blk[-1]) if blk else None)
for n, dims, ty, off in tens:
    if pat.search(n): print('  %-44s %-5s %s' % (n, NAMES.get(ty, ty), dims))
last = [t[0] for t in tens if re.match(r'blk\.%d\.' % (blk[-1] if blk else -1), t[0])]
print('last block tensors: %d, e.g. %s' % (len(last), ', '.join(sorted(last)[:6])))
