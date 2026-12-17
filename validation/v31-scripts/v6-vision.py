#!/usr/bin/env python3
# v6-vision.py <build> <args file> <image png> : one load of a VISION rung (port 8093), the same image question twice
# (temperature 0; the second must reuse the prompt cache: few prompt tokens processed), answers printed.
# Optional 4th argument: another question. An empty answer prints the reasoning instead.
# The preset's --slot-save-path is replaced by v31val/slots-smoke. One GPU job at a time; production must be stopped.
import base64, json, os, signal, subprocess, sys, time, urllib.request
build, argsf, img = sys.argv[1:4]
a = [x for x in open(argsf).read().split('\n') if x.strip()]
if '--slot-save-path' in a:
    a[a.index('--slot-save-path') + 1] = '/mnt/cache/bench/v31val/slots-smoke'
B = '/opt/llamacpp/llama-cpp-mine-%s/build3/bin' % build
p = subprocess.Popen([B + '/llama-server'] + a + ['--host', '127.0.0.1', '--port', '8093'],
                     stdout=open('/mnt/cache/bench/v31val/v6-%s.log' % build, 'w'), stderr=subprocess.STDOUT,
                     env=dict(os.environ, HIP_VISIBLE_DEVICES='0,1', LD_LIBRARY_PATH=B), start_new_session=True)
while True:
    try:
        urllib.request.urlopen('http://127.0.0.1:8093/health', timeout=2); break
    except Exception:
        if p.poll() is not None:
            sys.exit('server died at load')
        time.sleep(2)
url = 'data:image/png;base64,' + base64.b64encode(open(img, 'rb').read()).decode()
body = {'max_tokens': 400, 'temperature': 0, 'cache_prompt': True, 'messages': [{'role': 'user', 'content': [
    {'type': 'image_url', 'image_url': {'url': url}},
    {'type': 'text', 'text': sys.argv[4] if len(sys.argv) > 4 else 'List the shapes in this image with their colours, one per line.'}]}]}
for k in (1, 2):
    d = json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8093/v1/chat/completions',
        json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=900))
    t = d['timings']
    print('%s request %d: prompt_n %d cache_n %d pp %.0f t/s tg %.1f t/s | %s' % (build, k, t['prompt_n'], t.get('cache_n', -1),
          t['prompt_per_second'], t['predicted_per_second'], ((d['choices'][0]['message'].get('content') or '') or 'reasoning only: ' + (d['choices'][0]['message'].get('reasoning_content') or '')).replace('\n', ' / ')[:300]))
os.killpg(p.pid, signal.SIGTERM)
try:
    p.wait(timeout=40)
except Exception:
    os.killpg(p.pid, signal.SIGKILL)
