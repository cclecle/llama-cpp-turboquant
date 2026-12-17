#!/usr/bin/env python3
# r8-args.py : rebuild the derived args files of study section 8 from the v7-args.sh output in v31val/ (run in the bench dir): the TurboFable :HQ greedy file (ctx 65536, no host KV cells), q35-xl-final.args and the no-spec variants (speculation options dropped). The slot path goes to v31val/slots-smoke.
import os

SPEC2 = ('--model-draft', '--n-gpu-layers-draft', '--cache-type-k-draft', '--cache-type-v-draft')


def load(f):
    return [x for x in open(f).read().split('\n') if x.strip()]


def drop(a, keys=(), prefix=None):
    out, i = [], 0
    while i < len(a):
        if a[i] in keys or (prefix and a[i].startswith(prefix)):
            i += 2; continue
        out.append(a[i]); i += 1
    return out


def save(f, a):
    if '--slot-save-path' in a:
        a[a.index('--slot-save-path') + 1] = '/mnt/cache/bench/v31val/slots-smoke'
    open(f, 'w').write('\n'.join(a) + '\n')


os.makedirs('v31val/slots-smoke', exist_ok=True)
save('fn-xl-final-nospec.args', drop(load('fn-xl-final.args'), SPEC2, '--spec-'))
t = drop(load('v31val/v7-Qwen3.8-27B-TurboFable-HQ.args'), ('--n-cpu-kv-cells',))
t[t.index('--ctx-size') + 1] = '65536'
save('v31val/k9-v7-Qwen3.8-27B-TurboFable-HQ-base.args', t)
q = load('v31val/v7-Qwen3.5-122B-A10B-XL.args')
save('q35-xl-final.args', list(q))
save('q35-xl-final-nospec.args', drop(q, SPEC2, '--spec-'))
