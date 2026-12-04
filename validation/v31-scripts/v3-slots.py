#!/usr/bin/env python3
# v3-slots.py <build> <args file> <tag> <np save> <np restore> [k=v ...] : slot save / restore check of one build.
# Server A (--parallel <np save>): R1 = an ~8k-token chat request on slot 0, save slot 0, R2 = a follow-up turn
# (the reference, uninterrupted), then erase + restore + R2 again on the same server. Server B (--parallel
# <np restore>): restore the file into the LAST slot, R2 there. R2 must hit the prompt cache (few prompt tokens
# processed) and give the reference text. The assistant turn is sent back without its reasoning, so R2 leaves the
# cached prompt before its end: a hybrid / recurrent model needs a checkpoint of the file to continue.
# Options: unified=1 (--kv-unified on both servers), unifiedb=1 (server B only), nospec=1 (drop the draft model and
# --spec-* flags), mtponly=1 (--spec-type draft-mtp), ctx=N, img=<file> (R1 carries an image), drop=<flag,flag>,
# add="<extra args, space separated>", ntok=N (tokens per answer, default 200), pchars=N (prompt chars, default 30000).
# Slot files go to /mnt/gguf/r9v/bench/v31val/slots-<tag>. One GPU job at a time; production must be stopped.
import base64, hashlib, json, os, re, shutil, signal, subprocess, sys, time, urllib.request, urllib.error

BENCH = '/mnt/gguf/r9v/bench'
build, argsf, tag, npa, npb = sys.argv[1:6]
opt = dict(x.split('=', 1) for x in sys.argv[6:])
PORT = 8091
URL = 'http://127.0.0.1:%d' % PORT
slotdir = '%s/v31val/slots-%s' % (BENCH, tag)
shutil.rmtree(slotdir, ignore_errors=True)
os.makedirs(slotdir)

VALUE_FLAGS_SPEC = re.compile(r'^--(model-draft|spec-.*|n-gpu-layers-draft|cache-type-[kv]-draft|draft-.*)$')

def build_args(np, unified):
    a = [x for x in open(os.path.join(BENCH, argsf)).read().split('\n') if x.strip()]
    out, i = [], 0
    drop = set((opt.get('drop') or '').split(',')) - {''}
    while i < len(a):
        x = a[i]
        has_val = i + 1 < len(a) and not a[i + 1].startswith('--')
        step = 2 if has_val else 1
        if x in ('--slot-save-path', '--parallel', '--host', '--port') or x in drop:
            i += step; continue
        if x in ('--kv-unified', '--no-kv-unified'):
            i += 1; continue
        if opt.get('nospec') == '1' and VALUE_FLAGS_SPEC.match(x):
            i += step; continue
        if opt.get('mtponly') == '1' and x == '--spec-type':
            out += [x, 'draft-mtp']; i += 2; continue
        if 'ctx' in opt and x == '--ctx-size':
            out += [x, opt['ctx']]; i += 2; continue
        out += a[i:i + step]; i += step
    out += ['--slot-save-path', slotdir, '--parallel', str(np), '--kv-unified' if unified else '--no-kv-unified']
    out += (opt.get('add') or '').split()
    return out

def start(np, unified, name):
    log = open('%s/v31val/v3-%s-%s.log' % (BENCH, tag, name), 'w')
    env = dict(os.environ, HIP_VISIBLE_DEVICES=os.environ.get('HIP_VISIBLE_DEVICES', '0,1'))
    p = subprocess.Popen(['/opt/llamacpp/llama-cpp-mine-%s/build3/bin/llama-server' % build] + build_args(np, unified) +
                         ['--host', '127.0.0.1', '--port', str(PORT), '-lv', '4'], stdout=log, stderr=subprocess.STDOUT,
                         env=env, start_new_session=True)
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen(URL + '/health', timeout=2); break
        except Exception:
            if p.poll() is not None:
                print('  server %s died at load (exit %s), see %s' % (name, p.returncode, log.name)); return None
            if time.time() - t0 > 900:
                print('  server %s: no /health after 900 s' % name); stop(p); return None
            time.sleep(2)
    return p

def stop(p):
    if p is None:
        return
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=30)
    except Exception:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass
    time.sleep(4)

def post(path, body, timeout=1800):
    r = urllib.request.Request(URL + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    try:
        return json.load(urllib.request.urlopen(r, timeout=timeout))
    except urllib.error.HTTPError as e:
        return {'http_error': e.code, 'body': e.read().decode(errors='ignore')[:400]}

def chat(messages, slot, label):
    d = post('/v1/chat/completions', {'messages': messages, 'max_tokens': int(opt.get('ntok', 200)), 'temperature': 0,
                                      'cache_prompt': True, 'id_slot': slot})
    if 'http_error' in d:
        print('  %-26s HTTP %s %s' % (label, d['http_error'], d['body'])); return None, None
    t = d['timings']; m = d['choices'][0]['message']
    text = (m.get('reasoning_content') or '') + '|' + (m.get('content') or '')
    md5 = hashlib.md5(text.encode()).hexdigest()[:8]
    print('  %-26s slot %d prompt_n %6d cache_n %6d pp %7.1f t/s | gen %4d tok %6.1f t/s draft %s/%s | md5 %s' % (
        label, slot, t.get('prompt_n', -1), t.get('cache_n', -1), t.get('prompt_per_second', 0), t.get('predicted_n', 0),
        t.get('predicted_per_second', 0), t.get('draft_n_accepted', '-'), t.get('draft_n', '-'), md5), flush=True)
    return m, md5

text = open(os.path.join(BENCH, 'prompt-32k.txt'), errors='ignore').read()[:int(opt.get('pchars', 30000))]
q1 = text + '\n\nSummarise the text above in five sentences.'
if 'img' in opt:
    b64 = base64.b64encode(open(opt['img'], 'rb').read()).decode()
    c1 = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + b64}},
          {'type': 'text', 'text': 'Describe this image in two sentences. Then: ' + q1}]
else:
    c1 = q1
m1 = [{'role': 'user', 'content': c1}]
q2 = {'role': 'user', 'content': 'Now list the three most important facts of that text as short bullet points.'}

una = opt.get('unified') == '1'
unb = una or opt.get('unifiedb') == '1'
print('### %s %s %s: save np %s%s -> restore np %s%s %s' % (build, argsf, tag, npa, ' unified' if una else '', npb,
      ' unified' if unb else '', ' '.join('%s=%s' % kv for kv in opt.items())), flush=True)
ok = True
p = start(int(npa), una, 'A')
if p is None:
    sys.exit(1)
a1, _ = chat(m1, 0, 'A R1')
if a1 is None:
    stop(p); sys.exit(1)
s = post('/slots/0?action=save', {'filename': 'v3.bin'})
print('  save: %s' % json.dumps({k: s.get(k) for k in ('n_saved', 'n_written', 'http_error', 'body') if k in s}))
m2 = m1 + [{'role': 'assistant', 'content': a1.get('content') or ''}, q2]
_, ref = chat(m2, 0, 'A R2 (reference)')
post('/slots/0?action=erase', {})
r = post('/slots/0?action=restore', {'filename': 'v3.bin'})
print('  restore (same server): %s' % json.dumps({k: r.get(k) for k in ('n_restored', 'n_read', 'http_error', 'body') if k in r}))
_, same = chat(m2, 0, 'A R2 after restore')
stop(p)
p = start(int(npb), unb, 'B')
if p is None:
    sys.exit(1)
sb = int(npb) - 1
r = post('/slots/%d?action=restore' % sb, {'filename': 'v3.bin'})
print('  restore (new server, slot %d): %s' % (sb, json.dumps({k: r.get(k) for k in ('n_restored', 'n_read', 'http_error', 'body') if k in r})))
_, res = chat(m2, sb, 'B R2 after restore')
if opt.get('fresh') == '1':
    # the uninterrupted run on server B's layout: what R2 gives there without any slot file
    post('/slots/%d?action=erase' % sb, {})
    chat(m1, sb, 'B R1 fresh')
    chat(m2, sb, 'B R2 fresh')
stop(p)
print('  text: same-server restore %s, new-server restore %s (reference %s)' % (
    'SAME' if same == ref else 'DIFFERENT', 'SAME' if res == ref else 'DIFFERENT', ref))
for name in ('A', 'B'):
    lg = open('%s/v31val/v3-%s-%s.log' % (BENCH, tag, name), errors='ignore').read()
    n_ck = len(re.findall(r'restored context checkpoint', lg))
    n_made = len(re.findall(r'created context checkpoint', lg))
    bad = [l[:200] for l in lg.split('\n') if re.search(r'GGML_ASSERT|abort|mismatch|failed to|forcing full prompt re-processing', l)]
    print('  log %s: checkpoints created %d, restored %d, suspicious lines %d' % (name, n_made, n_ck, len(bad)))
    for l in bad[:6]:
        print('     ' + l)
print('V3_DONE')
