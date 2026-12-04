#!/usr/bin/env python3
# v7-smoke.py <build> <args file> <tag> [dev, default 0,1] [k=v ...] : smoke of one rung on one build through
# /v1/chat/completions, temperature 0: a short question, an ~8k-token prompt, then a follow-up turn of it (must reuse
# the prompt cache). Per request: prompt tokens processed / cached, prefill and decode t/s, draft acceptance, text
# head and md5; then peak VRAM per card and the error-like log lines. The preset's --slot-save-path is replaced by
# v31val/slots-smoke. Options: ntok=N (default 300), pchars=N (default 30000), add="<extra args>".
# One GPU job at a time; production must be stopped. Server log: v31val/v7-<tag>-<build>.log
import hashlib, json, os, re, signal, subprocess, sys, threading, time, urllib.request, urllib.error

BENCH = '/mnt/gguf/r9v/bench'
build, argsf, tag = sys.argv[1:4]
rest = sys.argv[4:]
dev = rest.pop(0) if rest and '=' not in rest[0] else '0,1'
opt = dict(x.split('=', 1) for x in rest)
PORT = 8092
URL = 'http://127.0.0.1:%d' % PORT
a = [x for x in open(argsf).read().split('\n') if x.strip()]
out, i = [], 0
while i < len(a):
    if a[i] in ('--slot-save-path', '--host', '--port', '--alias'):
        i += 2; continue
    out.append(a[i]); i += 1
os.makedirs(BENCH + '/v31val/slots-smoke', exist_ok=True)
out += ['--slot-save-path', BENCH + '/v31val/slots-smoke', '--host', '127.0.0.1', '--port', str(PORT)] + (opt.get('add') or '').split()
logname = '%s/v31val/v7-%s-%s.log' % (BENCH, tag, build)
B = '/opt/llamacpp/llama-cpp-mine-%s/build3/bin' % build
p = subprocess.Popen([B + '/llama-server'] + out, stdout=open(logname, 'w'), stderr=subprocess.STDOUT,
                     env=dict(os.environ, HIP_VISIBLE_DEVICES=dev, LD_LIBRARY_PATH=B), start_new_session=True)
peak = [0, 0]
def vram():
    while p.poll() is None:
        for k, c in enumerate(('0000:03:00.0', '0000:07:00.0')):
            peak[k] = max(peak[k], int(open('/sys/bus/pci/devices/%s/mem_info_vram_used' % c).read()) >> 20)
        time.sleep(0.5)
threading.Thread(target=vram, daemon=True).start()
def stop():
    try:
        os.killpg(p.pid, signal.SIGTERM); p.wait(timeout=40)
    except Exception:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass
    time.sleep(4)
t0 = time.time()
while True:
    try:
        urllib.request.urlopen(URL + '/health', timeout=2); break
    except Exception:
        if p.poll() is not None:
            print('### %s %s: server died at load (exit %s)' % (build, tag, p.returncode))
            lg = open(logname, errors='ignore').read().split('\n')
            for l in [l for l in lg if re.search(r'error|GGML_ASSERT|abort|out of memory|invalid|unknown', l, re.I)][-8:] or lg[-6:]:
                print('   ' + l[:260])
            sys.exit(1)
        if time.time() - t0 > 1500:
            print('### %s %s: no /health after 1500 s' % (build, tag)); stop(); sys.exit(1)
        time.sleep(2)
print('### %s %s (dev %s): loaded in %d s' % (build, tag, dev, time.time() - t0), flush=True)

def chat(messages, label):
    req = {'messages': messages, 'max_tokens': int(opt.get('ntok', 300)), 'temperature': 0, 'cache_prompt': True}
    r = urllib.request.Request(URL + '/v1/chat/completions', json.dumps(req).encode(), {'Content-Type': 'application/json'})
    try:
        d = json.load(urllib.request.urlopen(r, timeout=3600))
    except urllib.error.HTTPError as e:
        print('  %-9s HTTP %s %s' % (label, e.code, e.read().decode(errors='ignore')[:300])); return None
    except Exception as e:
        print('  %-9s request failed: %s (server alive: %s)' % (label, e, p.poll() is None)); return None
    t = d['timings']; m = d['choices'][0]['message']
    text = (m.get('reasoning_content') or '') + '|' + (m.get('content') or '')
    print('  %-9s prompt_n %6d cache_n %6d pp %7.1f t/s | gen %4d tok %6.2f t/s draft %s/%s | md5 %s' % (
        label, t.get('prompt_n', -1), t.get('cache_n', -1), t.get('prompt_per_second', 0), t.get('predicted_n', 0),
        t.get('predicted_per_second', 0), t.get('draft_n_accepted', '-'), t.get('draft_n', '-'),
        hashlib.md5(text.encode()).hexdigest()[:8]))
    print('            ' + text.replace('\n', ' ')[:int(opt.get('show', 230))], flush=True)
    return m

chat([{'role': 'user', 'content': 'Explain in a few sentences why the sky is blue.'}], 'short')
text = open(BENCH + '/prompt-32k.txt', errors='ignore').read()[:int(opt.get('pchars', 30000))]
m1 = [{'role': 'user', 'content': text + '\n\nSummarise the text above in five sentences.'}]
a1 = chat(m1, '8k')
if a1 is not None:
    chat(m1 + [{'role': 'assistant', 'content': a1.get('content') or ''},
               {'role': 'user', 'content': 'Now list the three most important facts of that text as short bullet points.'}], 'follow-up')
alive = p.poll() is None
stop()
lg = open(logname, errors='ignore').read().split('\n')
bad = [l for l in lg if re.search(r'GGML_ASSERT|abort|mismatch|failed to|out of memory|hipError|HIP error|forcing full prompt re-processing|E srv|E slot', l)]
print('  server alive at the end: %s, peak VRAM %d / %d MiB, suspicious log lines %d' % (alive, peak[0], peak[1], len(bad)))
for l in bad[:6]:
    print('     ' + l[:240])
print('V7_DONE')
