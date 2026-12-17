#!/usr/bin/env python3
# ncmpl_probe.py <args-file> <HIP devices> <release> <variant>... : do the completions of one n_cmpl = 2 greedy request
# agree with each other, with the same prompt alone, with two independent copies of it sent at once, and with the same
# n_cmpl = 2 request on another fresh load? Every request runs on a freshly started server (a clean KV layout).
# The args file is the child command line the router printed (rungargs.py). A variant is comma-separated overrides:
# np=N (--parallel), unified=0|1 (--kv-unified), spec=none (--spec-type none), env:K=V, or "base".
# Production units must be stopped (refuses otherwise). Server logs: ./np-<variant>-<run>.log. Texts: ./np-<variant>-*.txt
#   e.g.  ncmpl_probe.py g26s.args 0 v28 base spec=none unified=0
import hashlib, json, os, re, subprocess, sys, threading, time, urllib.request

PORT = 20095
CHARS, TOKENS = 12000, 512
TASK = 'Explain what this code does to a junior developer, step by step.'


def variant_args(base, v):
    a, env = list(base), {}
    if v == 'base':
        return a, env
    for kv in v.split(','):
        k, val = kv.split('=', 1)
        if k == 'np':
            a[a.index('--parallel') + 1] = val
        elif k == 'unified':
            a = [x for x in a if x not in ('--kv-unified', '--no-kv-unified')] + (['--kv-unified'] if val == '1' else ['--no-kv-unified'])
        elif k == 'spec':
            if '--spec-type' in a:
                a[a.index('--spec-type') + 1] = val
            else:
                a += ['--spec-type', val]
        elif k.startswith('env:'):
            env[k[4:]] = val
        else:
            sys.exit('unknown override ' + kv)
    return a, env


def ask(body):
    r = urllib.request.Request('http://127.0.0.1:%d/v1/chat/completions' % PORT, data=json.dumps(body).encode(),
                               headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=3600))


def text(ch):
    m = ch['message']
    return (m.get('reasoning_content') or '') + '\n----\n' + (m.get('content') or '')


def body(**kw):
    c = open('/root/ppl.txt', errors='ignore').read()[20000:20000 + CHARS]
    return dict({'messages': [{'role': 'user', 'content': c + '\n\n' + TASK}], 'max_tokens': TOKENS, 'temperature': 0}, **kw)


def serve(binary, args, env, dev, log, run):
    """start a fresh server, run(), stop it by PID; returns run()'s result"""
    e = dict(os.environ, HIP_VISIBLE_DEVICES=dev, LD_LIBRARY_PATH=os.path.dirname(binary), **env)
    with open(log, 'w') as f:
        p = subprocess.Popen([binary] + args + ['--host', '127.0.0.1', '--port', str(PORT)], stdout=f, stderr=subprocess.STDOUT, env=e)
    try:
        for _ in range(600):
            try:
                if urllib.request.urlopen('http://127.0.0.1:%d/health' % PORT, timeout=2).status == 200:
                    break
            except OSError:
                pass
            if p.poll() is not None:
                return 'server exited %s' % p.returncode
            time.sleep(1)
        return run()
    except Exception as ex:
        return 'FAIL %r' % ex
    finally:
        p.terminate()
        try:
            p.wait(60)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        time.sleep(2)


def r_ncmpl():
    j = ask(body(n_cmpl=2))
    return [text(c) for c in sorted(j['choices'], key=lambda c: c['index'])], j.get('timings')


def r_alone():
    j = ask(body())
    return [text(j['choices'][0])], j.get('timings')


def r_pair():
    res = [None, None]
    def one(k):
        res[k] = ask(body())
    th = [threading.Thread(target=one, args=(k,)) for k in range(2)]
    [t.start() for t in th]
    [t.join() for t in th]
    return [text(j['choices'][0]) for j in res], [j.get('timings') for j in res]


def md5(t):
    return hashlib.md5(t.encode()).hexdigest()[:12]


def split_at(a, b):
    n = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
    if n == len(a) == len(b):
        return 'identical'
    sa = re.sub(r'\s+', ' ', a[max(0, n - 60):n + 40])
    sb = re.sub(r'\s+', ' ', b[max(0, n - 60):n + 40])
    return 'split at char %d of %d/%d\n        A: %r\n        B: %r' % (n, len(a), len(b), sa, sb)


def drafts(tm):
    if not isinstance(tm, dict):
        return ''
    return ' draft %s/%s' % (tm.get('draft_n_accepted'), tm.get('draft_n'))


def main():
    argsfile, dev, rel, variants = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:] or ['base']
    units = [u for u in ('llamacpp-0', 'llamacpp-1', 'llamacpp-both', 'llamacpp-ha')
             if subprocess.run(['systemctl', 'is-active', '-q', u]).returncode == 0]
    if units:
        sys.exit('production units active: %s' % ' '.join(units))
    base = [x for x in open(argsfile).read().split('\n') if x]
    binary = '/opt/llamacpp/llama-cpp-mine-%s/build3/bin/llama-server' % rel
    for v in variants:
        a, env = variant_args(base, v)
        tag = re.sub(r'[^\w=.-]+', '_', v)
        out = {}
        for run, fn in (('R1', r_ncmpl), ('R2', r_alone), ('R3', r_pair), ('R4', r_ncmpl)):
            log = 'np-%s-%s.log' % (tag, run)
            out[run] = serve(binary, a, env, dev, log, fn)
            if isinstance(out[run], str):
                print('== %s %s: %s (see %s)' % (v, run, out[run], log), flush=True)
                continue
            for k, t in enumerate(out[run][0]):
                open('np-%s-%s-%d.txt' % (tag, run, k), 'w').write(t)
            warn = subprocess.run(['grep', '-c', '-E', 'share KV cells|packed mask', log], capture_output=True, text=True).stdout.strip()
            tms = out[run][1] if isinstance(out[run][1], list) else [out[run][1]]
            print('== %s %s: %s%s  (packed-mask warnings %s)' % (v, run, ' '.join(md5(t) for t in out[run][0]),
                  ''.join(drafts(t) for t in tms), warn), flush=True)
        ok = {r: o[0] for r, o in out.items() if not isinstance(o, str)}
        pairs = [('R1 parent', 'R1', 0, 'R1 child', 'R1', 1), ('R1 parent', 'R1', 0, 'R2 alone', 'R2', 0),
                 ('R2 alone', 'R2', 0, 'R3 first', 'R3', 0), ('R3 first', 'R3', 0, 'R3 second', 'R3', 1),
                 ('R1 parent', 'R1', 0, 'R4 parent', 'R4', 0), ('R1 child', 'R1', 1, 'R4 child', 'R4', 1)]
        for na, ra, ia, nb, rb, ib in pairs:
            if ra in ok and rb in ok:
                print('   %-10s vs %-10s %s' % (na, nb, split_at(ok[ra][ia], ok[rb][ib])), flush=True)
    print('NCMPL_DONE')


if __name__ == '__main__':
    main()
