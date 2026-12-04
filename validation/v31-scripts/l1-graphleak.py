#!/usr/bin/env python3
# l1-graphleak.py <build> <args file> <tag> [k=v ...] : long VRAM watch of one rung on one build, looking for memory
# that grows with the number of requests (the ROCm kernarg leak behind hipGraphExecUpdate filled a card on 2026-10-13).
# Sends n requests (default 300) of varied prompt length and n_predict through /v1/chat/completions, par at a time
# (default: one, then all slots every 5th round), same seeded workload for every build. Prompts start at random
# offsets of prompt-32k.txt, so little is reused from the cache and the batch sizes keep changing.
# After each round: VRAM used per card (current, not peak), server RSS. At the end: a table every n/10 requests
# and the growth per 100 requests over the second half (warm-up excluded).
# Options: n=300 par=<slots> pmax=24000 (prompt chars) ntok=200 seed=1 temp=0.7 dev=0,1
# One GPU job at a time; production must be stopped. Log: v31val/l1-<tag>-<build>.log, samples in .csv
import json, os, random, re, signal, subprocess, sys, threading, time, urllib.request

BENCH = '/mnt/gguf/r9v/bench'
build, argsf, tag = sys.argv[1:4]
opt = dict(x.split('=', 1) for x in sys.argv[4:])
N, PMAX, NTOK = int(opt.get('n', 300)), int(opt.get('pmax', 24000)), int(opt.get('ntok', 200))
PORT = 8094
URL = 'http://127.0.0.1:%d' % PORT
CARDS = ('0000:03:00.0', '0000:07:00.0')

a = [x for x in open(argsf).read().split('\n') if x.strip()]
out, i = [], 0
while i < len(a):
    if a[i] in ('--slot-save-path', '--host', '--port', '--alias'):
        i += 2; continue
    out.append(a[i]); i += 1
slots = int(out[out.index('--parallel') + 1]) if '--parallel' in out else 1
PAR = int(opt.get('par', slots))
out += ['--host', '127.0.0.1', '--port', str(PORT)]
base = '%s/v31val/l1-%s-%s' % (BENCH, tag, build)
B = '/opt/llamacpp/llama-cpp-mine-%s/build3/bin' % build
p = subprocess.Popen([B + '/llama-server'] + out, stdout=open(base + '.log', 'w'), stderr=subprocess.STDOUT,
                     env=dict(os.environ, HIP_VISIBLE_DEVICES=opt.get('dev', '0,1'), LD_LIBRARY_PATH=B), start_new_session=True)

def vram():
    return [int(open('/sys/bus/pci/devices/%s/mem_info_vram_used' % c).read()) >> 20 for c in CARDS]
def rss():
    try:
        return int(re.search(r'VmRSS:\s+(\d+)', open('/proc/%d/status' % p.pid).read()).group(1)) >> 10
    except Exception:
        return -1
def stop():
    try:
        os.killpg(p.pid, signal.SIGTERM); p.wait(timeout=60)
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
            print('### %s %s: server died at load (exit %s)' % (build, tag, p.returncode)); sys.exit(1)
        if time.time() - t0 > 1500:
            print('### %s %s: no /health after 1500 s' % (build, tag)); stop(); sys.exit(1)
        time.sleep(2)
print('### %s %s: loaded in %d s, %d slots, VRAM %s MiB, RSS %d MiB' % (build, tag, time.time() - t0, slots, vram(), rss()), flush=True)

text = open(BENCH + '/prompt-32k.txt', errors='ignore').read()
rnd = random.Random(int(opt.get('seed', 1)))
fails = []
def one(k, off, plen, ntok):
    req = {'messages': [{'role': 'user', 'content': text[off:off + plen] + '\n\nRequest %d: summarise the text above.' % k}],
           'max_tokens': ntok, 'temperature': float(opt.get('temp', 0.7)), 'seed': k, 'cache_prompt': True}
    r = urllib.request.Request(URL + '/v1/chat/completions', json.dumps(req).encode(), {'Content-Type': 'application/json'})
    try:
        json.load(urllib.request.urlopen(r, timeout=3600))
    except Exception as e:
        fails.append('%d: %s' % (k, e))

csv = open(base + '.csv', 'w')
csv.write('requests,vram0,vram1,rss,seconds\n')
samples, done, rnd_no = [], 0, 0
while done < N and p.poll() is None:
    rnd_no += 1
    n = PAR if (rnd_no % 5 == 0 and PAR > 1) else 1
    ths = []
    for _ in range(min(n, N - done)):
        done += 1
        plen = rnd.choice((200, 800, 3000, 9000, PMAX))
        th = threading.Thread(target=one, args=(done, rnd.randrange(0, max(1, len(text) - plen)), plen, rnd.choice((16, 60, NTOK))))
        th.start(); ths.append(th)
    for th in ths:
        th.join()
    v = vram()
    samples.append((done, v[0], v[1], rss()))
    csv.write('%d,%d,%d,%d,%d\n' % (done, v[0], v[1], samples[-1][3], time.time() - t0)); csv.flush()
    if len(fails) > 5:
        break

alive = p.poll() is None
step = max(1, N // 10)
print('  requests   vram0   vram1     rss')
nxt = step
for s in samples:
    if s[0] >= nxt or s is samples[-1]:
        print('  %8d %7d %7d %7d' % s); nxt = s[0] + step
half = [s for s in samples if s[0] >= samples[-1][0] // 2]
if len(half) > 1 and half[-1][0] > half[0][0]:
    k = 100.0 / (half[-1][0] - half[0][0])
    print('  growth per 100 requests over the second half: vram0 %+.1f MiB, vram1 %+.1f MiB, rss %+.1f MiB' % (
        (half[-1][1] - half[0][1]) * k, (half[-1][2] - half[0][2]) * k, (half[-1][3] - half[0][3]) * k))
print('  max vram %d / %d MiB, server alive at the end: %s, failed requests %d, wall %d s' % (
    max(s[1] for s in samples), max(s[2] for s in samples), alive, len(fails), time.time() - t0))
for f in fails[:5]:
    print('     ' + f[:200])
stop()
lg = open(base + '.log', errors='ignore').read().split('\n')
for l in [l for l in lg if re.search(r'GGML_ASSERT|abort|out of memory|hipError|HIP error', l)][:6]:
    print('     ' + l[:240])
print('L1_DONE')
