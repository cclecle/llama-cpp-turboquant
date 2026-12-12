#!/usr/bin/env python3
# c1-ckpt.py <build> <args file> [turns=14] [chunk=3000] : context checkpoints and prompt-cache reuse of one long
# conversation on one load (port 8095). Each turn adds ~chunk characters of user text and a 48-token answer; then the
# conversation is resent cut after turn 3, after the middle turn and after the last but one, each with a new last
# message (going back to an earlier message). Per request: tokens processed (prompt_n), reused (cache_n), prompt ms.
# At the end: checkpoints created / erased as logged by the server and its RSS.
# One GPU job at a time; production must be stopped.
import json, os, re, signal, subprocess, sys, time, urllib.request
BENCH = '/mnt/cache/bench'
build, argsf = sys.argv[1:3]
turns = int(sys.argv[3]) if len(sys.argv) > 3 else 14
chunk = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
a = [x for x in open(argsf).read().split('\n') if x.strip()]
if '--slot-save-path' in a:
    a[a.index('--slot-save-path') + 1] = BENCH + '/v31val/slots-smoke'
B = '/opt/llamacpp/llama-cpp-mine-%s/build3/bin' % build
log = '%s/v31val/c1-%s.log' % (BENCH, build)
p = subprocess.Popen([B + '/llama-server'] + a + ['--host', '127.0.0.1', '--port', '8095'], stdout=open(log, 'w'), stderr=subprocess.STDOUT,
                     env=dict(os.environ, HIP_VISIBLE_DEVICES='0,1', LD_LIBRARY_PATH=B), start_new_session=True)
while True:
    try:
        urllib.request.urlopen('http://127.0.0.1:8095/health', timeout=2); break
    except Exception:
        if p.poll() is not None:
            sys.exit('server died at load')
        time.sleep(2)
text = open(BENCH + '/prompt-32k.txt', errors='ignore').read()
def ask(msgs, label):
    body = {'messages': msgs, 'max_tokens': 48, 'temperature': 0, 'cache_prompt': True}
    d = json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8095/v1/chat/completions',
        json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=900))
    t = d['timings']
    print('%-22s prompt_n %6d  cache_n %6d  prompt %7.0f ms' % (label, t['prompt_n'], t.get('cache_n', -1), t['prompt_ms']), flush=True)
    return d['choices'][0]['message'].get('content') or ''
msgs = []
for k in range(turns):
    msgs.append({'role': 'user', 'content': 'Part %d. %s\n\nIn one sentence, what is this part about?' % (k + 1, text[k * chunk:(k + 1) * chunk])})
    msgs.append({'role': 'assistant', 'content': ask(msgs, 'turn %d' % (k + 1))})
for cut in (3, turns // 2, turns - 1):
    back = msgs[:2 * cut] + [{'role': 'user', 'content': 'Forget the rest. Give me three keywords for what you have read so far.'}]
    ask(back, 'back to turn %d' % cut)
ask(msgs + [{'role': 'user', 'content': 'One more question: which part was the longest?'}], 'full again')
rss = int(re.search(r'VmRSS:\s+(\d+)', open('/proc/%d/status' % p.pid).read()).group(1)) >> 10
lg = open(log, errors='ignore').read()
print('checkpoint log lines: created %d, erased %d, restored %d | server RSS %d MiB' % (
    len(re.findall(r'created context checkpoint', lg)), len(re.findall(r'eras\w+ .*checkpoint', lg)), len(re.findall(r'restor\w+ .*checkpoint', lg)), rss))
m = re.findall(r'created context checkpoint (\d+) of (\d+)', lg)
if m:
    print('last "created context checkpoint N of M": %s of %s' % m[-1])
try:
    os.killpg(p.pid, signal.SIGTERM); p.wait(timeout=60)
except Exception:
    os.killpg(p.pid, signal.SIGKILL)
print('C1_DONE')
