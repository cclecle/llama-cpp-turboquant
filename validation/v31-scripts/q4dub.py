W = '/mnt/cache/bench/v31val/'
def load(n): return [x for x in open(W + 'q4-%s.args' % n).read().split('\n') if x.strip()]
def setv(a, k, v):
    a = list(a)
    if k in a: a[a.index(k) + 1] = v
    else: a += [k, v]
    return a
for r in 's', 'd':
    a = setv(load(r + '-prod'), '--spec-draft-n-max', '2')
    open(W + 'q4-%s-n2.args' % r, 'w').write('\n'.join(a) + '\n')
    for u in '512', '256', '128':
        open(W + 'q4-%s-n2-dub%s.args' % (r, u), 'w').write('\n'.join(setv(a, '--spec-draft-n-ubatch', u)) + '\n')
print('ok')
