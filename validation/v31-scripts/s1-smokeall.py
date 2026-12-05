#!/usr/bin/env python3
# s1-smokeall.py <build> <SINGLEGPU|DUALGPU> [k=v ...] : one request on every rung of a preset group, through a scratch
# router started like the production unit (port 20099) on a COPY of /opt/llamacpp-config (v31val/store), so the rungs
# get exactly the args production would give them. Per rung: load, one short chat request (max_tokens 48, temperature 0),
# unload. Prints one line per rung (load s, prompt / gen t/s, peak VRAM per card, first words) and a summary; rows in
# v31val/s1-<build>-<group>.csv, router log in v31val/s1-router-<build>-<group>.log.
# Options: only=<regex on the rung id>  skip=<regex>  ntok=48  conf=/opt/llamacpp-config  resume=1 (skip rungs already ok in the csv)  add=<ini to include>
# One GPU job at a time; production must be stopped.
import csv, json, os, re, shutil, signal, subprocess, sys, threading, time, urllib.error, urllib.request

BENCH = '/mnt/cache/bench'
build, group = sys.argv[1:3]
opt = dict(x.split('=', 1) for x in sys.argv[3:])
W = BENCH + '/v31val'
PORT = 20099
URL = 'http://127.0.0.1:%d' % PORT
B = '/opt/llamacpp/llama-cpp-mine-%s/build3/bin' % build
CARDS = ('0000:03:00.0', '0000:07:00.0')
os.makedirs(W + '/slots-router', exist_ok=True)
shutil.rmtree(W + '/store', ignore_errors=True)
shutil.copytree(opt.get('conf', '/opt/llamacpp-config'), W + '/store', ignore=shutil.ignore_patterns('.git'))
for f in [x for x in opt.get('add', '').split(',') if x]:   # add=<file.ini>[,..]: include files main.ini does not include yet
    open('%s/store/%s/main.ini' % (W, group), 'a').write(chr(10) + 'include = %s' % f + chr(10))
if subprocess.run(['pgrep', '-x', 'llama-server'], capture_output=True).stdout.strip():
    sys.exit('a llama-server is running')
if group == 'SINGLEGPU':
    dev, flags = '0', '-t 8 -tb 8 --cpu-range 0-7 --cpu-strict 1 --cpu-range-batch 0-7 --cpu-strict-batch 1'
else:
    dev, flags = '0,1', '--cpu-mask 3f3f --cpu-strict 1 --cpu-mask-batch 3f3f --cpu-strict-batch 1'
logname = '%s/s1-router-%s-%s.log' % (W, build, group)
cmd = [B + '/llama-server', '--host', '127.0.0.1', '--port', str(PORT), '--models-preset', '%s/store/%s/main.ini' % (W, group),
       '--models-max', '1', '--sleep-idle-seconds', '1800', '--slot-save-path', W + '/slots-router', '--slots',
       '--no-models-autoload'] + flags.split()
p = subprocess.Popen(cmd, stdout=open(logname, 'w'), stderr=subprocess.STDOUT,
                     env=dict(os.environ, HIP_VISIBLE_DEVICES=dev, LD_LIBRARY_PATH=B), start_new_session=True)

def vram():
    return [int(open('/sys/bus/pci/devices/%s/mem_info_vram_used' % c).read()) >> 20 for c in CARDS]
peak = [0, 0]
def watch():
    while p.poll() is None:
        v = vram()
        for k in (0, 1):
            peak[k] = max(peak[k], v[k])
        time.sleep(0.5)
threading.Thread(target=watch, daemon=True).start()
def stop():
    try:
        os.killpg(p.pid, signal.SIGTERM); p.wait(timeout=60)
    except Exception:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass
def call(path, data=None, timeout=30):
    r = urllib.request.Request(URL + path, None if data is None else json.dumps(data).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=timeout))
def status(mid):
    try:
        for m in call('/models')['data']:
            if m['id'] == mid:
                s = m.get('status') or {}
                return (s.get('value') if isinstance(s, dict) else s) or '?', s
    except Exception as e:
        return 'router?', str(e)
    return 'absent', None
def children():
    out = subprocess.run(['pgrep', '-x', 'llama-server'], capture_output=True, text=True).stdout.split()
    return [x for x in out if int(x) != p.pid]

t0 = time.time()
while True:
    try:
        urllib.request.urlopen(URL + '/health', timeout=2); break
    except Exception:
        if p.poll() is not None:
            print('router died at start:'); print(''.join(open(logname, errors='ignore').readlines()[-8:])); sys.exit(1)
        if time.time() - t0 > 120:
            stop(); sys.exit('no /health after 120 s')
        time.sleep(1)
ids = [m['id'] for m in call('/models')['data']]
if opt.get('only'):
    ids = [i for i in ids if re.search(opt['only'], i)]
if opt.get('skip'):
    ids = [i for i in ids if not re.search(opt['skip'], i)]
csvname = '%s/s1-%s-%s.csv' % (W, build, group)
done = {}
if opt.get('resume') and os.path.exists(csvname):
    for r in csv.DictReader(open(csvname)):
        if r['result'] == 'ok':
            done[r['rung']] = r
out = open(csvname, 'a' if done else 'w', newline='')
wr = csv.writer(out)
if not done:
    wr.writerow(['rung', 'result', 'load_s', 'prompt_n', 'pp', 'gen_n', 'tg', 'vram0', 'vram1', 'detail'])
print('### %s %s: %d rungs to run (%d already ok)' % (build, group, len([i for i in ids if i not in done]), len(done)), flush=True)
nok = nfail = 0
for mid in ids:
    if mid in done:
        continue
    if p.poll() is not None:
        print('router died'); break
    peak[0] = peak[1] = 0
    t1 = time.time()
    res, detail, row = 'ok', '', ['', '', '', '']
    try:
        call('/models/load', {'model': mid})
    except Exception as e:
        res, detail = 'load refused', str(e)[:200]
    while res == 'ok':
        st, raw = status(mid)
        if st == 'loaded':
            break
        if st in ('failed', 'unloaded', 'absent') and time.time() - t1 > 8 and not children():
            res, detail = 'load failed', json.dumps(raw)[:200]; break
        if time.time() - t1 > float(opt.get('load_timeout', 900)):
            res, detail = 'load timeout', st; break
        time.sleep(1)
    load_s = time.time() - t1
    if res == 'ok':
        req = {'model': mid, 'messages': [{'role': 'user', 'content': 'Explain in two sentences why the sky is blue.'}],
               'max_tokens': int(opt.get('ntok', 48)), 'temperature': 0}
        try:
            d = call('/v1/chat/completions', req, timeout=900)
            t = d.get('timings', {}); m = d['choices'][0]['message']
            text = ((m.get('reasoning_content') or '') + ' | ' + (m.get('content') or '')).replace('\n', ' ').strip()
            row = [t.get('prompt_n', ''), '%.0f' % t.get('prompt_per_second', 0), t.get('predicted_n', ''), '%.1f' % t.get('predicted_per_second', 0)]
            detail = text[:90]
            if not t.get('predicted_n'):
                res = 'no tokens'
        except urllib.error.HTTPError as e:
            res, detail = 'http %d' % e.code, e.read().decode(errors='ignore')[:200].replace('\n', ' ')
        except Exception as e:
            res, detail = 'request failed', str(e)[:200]
    if res != 'ok':
        lg = open(logname, errors='ignore').read().split('\n')[-400:]
        bad = [l for l in lg if re.search(r'GGML_ASSERT|abort|out of memory|error:|E srv|unknown|invalid|failed to', l)]
        detail += ' || ' + ' ; '.join(x[-170:] for x in bad[-3:])
        nfail += 1
    else:
        nok += 1
    print('%-9s %-46s load %4.0f s  pp %5s  tg %6s  vram %5d / %5d  %s' % (res.upper() if res != 'ok' else 'ok', mid, load_s, row[1], row[3], peak[0], peak[1], detail[:300]), flush=True)
    wr.writerow([mid, res, '%.0f' % load_s] + row + [peak[0], peak[1], detail[:400]]); out.flush()
    try:
        call('/models/unload', {'model': mid})
    except Exception:
        pass
    for _ in range(90):
        if not children():
            break
        time.sleep(1)
    for c in children():   # a child that did not go away: kill it by pid
        try:
            os.kill(int(c), signal.SIGKILL)
        except Exception:
            pass
    time.sleep(3)
stop()
print('### %s %s: %d ok, %d failed (%d min)' % (build, group, nok, nfail, (time.time() - t0) / 60))
print('S1_DONE')
