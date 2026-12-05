# q4args.py : the Qwen4 profiling arg files (v31val/q4-*.args) from the production rung args (v7-args.sh)
W = '/mnt/cache/bench/v31val/'
def load(f): return [x for x in open(W + f).read().split('\n') if x.strip()]
def setv(a, k, v):
    a = list(a)
    if k in a: a[a.index(k) + 1] = v
    else: a += [k, v]
    return a
def nospec(a):
    out, i = [], 0
    while i < len(a):
        if a[i].startswith('--spec-') or a[i] in ('--draft-p-min', '--n-gpu-layers-draft', '--cache-type-k-draft', '--cache-type-v-draft'):
            i += 2; continue
        out.append(a[i]); i += 1
    return out
def save(n, a): open(W + 'q4-%s.args' % n, 'w').write('\n'.join(a) + '\n'); print(n, len(a))
S = setv(load('v7-Qwen4-35B-A3B-XL-SHQ.args'), '--device', 'ROCm0')
D = load('v7-Qwen4-35B-A3B-HQ-XXL.args')
Q6 = S[S.index('--model') + 1]
save('s-prod', S); save('s-prod-nospec', nospec(S))
R = setv(setv(nospec(S), '--override-tensor', 'per_layer_token_embd=CPU'), '--ctx-size', '65536')
save('s-res65k-nospec', R)                                  # single GPU, Q6, every expert in VRAM, 65k
save('d-prod', D); save('d-prod-nospec', nospec(D))
save('d-q8-65k-nospec', setv(nospec(D), '--ctx-size', '65536'))
Dq6 = setv(setv(nospec(D), '--model', Q6), '--ctx-size', '65536')
save('d-q6-65k-nospec', Dq6)                                # dual GPU tensor split, the same Q6 file, 65k
save('d-q6-65k-ub2048-nospec', setv(Dq6, '--ubatch-size', '2048'))
