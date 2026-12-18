#!/usr/bin/env python3
# gguf_bytes.py "<glob of gguf shards>" : weight bytes a decode token reads, stdlib only (the rig's python has no numpy).
# Splits the tensors into routed experts (*_exps), the rest of the repeating layers (attention, delta net, shared
# expert, norms, router: read once per step whatever the batch), token embeddings (one row per token: ignored) and the
# output head. Prints per-expert bytes per layer, expert_used_count, and the bytes of one token's routed experts.
import collections, glob, re, struct, sys

# ggml type -> (block elements, block bytes)
B = {0: (1, 4), 1: (1, 2), 30: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
     10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 16: (256, 66), 17: (256, 74),
     18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136), 29: (256, 56),
     39: (32, 17), 40: (64, 36)}
S = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

kv, tensors = {}, []
for fn in sorted(glob.glob(sys.argv[1])):
    f = open(fn, 'rb'); assert f.read(4) == b'GGUF'; f.read(4); nt, nkv = struct.unpack('<QQ', f.read(16))
    def rs():
        n, = struct.unpack('<Q', f.read(8)); return f.read(n)
    def val(t):
        if t == 8: return rs().decode(errors='replace')
        if t == 9:
            at, = struct.unpack('<I', f.read(4)); n, = struct.unpack('<Q', f.read(8))
            if at == 8:
                for _ in range(n): rs()
            else: f.seek(S[at] * n, 1)
            return None
        fmt = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}[t]
        return struct.unpack(fmt, f.read(S[t]))[0]
    for _ in range(nkv):
        k = rs().decode(); t, = struct.unpack('<I', f.read(4)); kv[k] = val(t)
    for _ in range(nt):
        nm = rs().decode(); nd, = struct.unpack('<I', f.read(4)); sh = struct.unpack('<' + 'Q' * nd, f.read(8 * nd))
        ty, = struct.unpack('<I', f.read(4)); f.seek(8, 1)
        n = 1
        for d in sh: n *= d
        be, bb = B[ty]
        tensors.append((nm, sh, n // be * bb))

arch = kv.get('general.architecture')
used = kv.get(arch + '.expert_used_count'); n_exp = kv.get(arch + '.expert_count')
groups = collections.Counter(); per_layer_exp = collections.Counter(); layers = set()
for nm, sh, nb in tensors:
    m = re.match(r'blk\.(\d+)\.(.*)', nm)
    if m:
        layers.add(int(m.group(1)))
        if '_exps' in m.group(2):
            groups['experts'] += nb; per_layer_exp[int(m.group(1))] += nb
        else:
            groups['layers (non-expert)'] += nb
    elif nm.startswith('token_embd') or 'per_layer_token_embd' in nm:
        groups['embeddings (1 row per token)'] += nb
    else:
        groups['output head + other'] += nb
GB = 1e9
print('%s: %d layers, %s experts, %s used per token' % (arch, len(layers), n_exp, used))
for k, v in groups.items():
    print('  %-30s %7.2f GB' % (k, v / GB))
if per_layer_exp and n_exp:
    e = sorted(per_layer_exp.values())
    print('  one expert (gate+up+down) per layer: %.2f-%.2f MB' % (e[0] / n_exp / 1e6, e[-1] / n_exp / 1e6))
    routed = sum(v / n_exp * used for v in per_layer_exp.values())
    print('  one token: routed experts %.2f GB + non-expert layers %.2f GB + head %.2f GB' % (
        routed / GB, groups['layers (non-expert)'] / GB, groups['output head + other'] / GB))
