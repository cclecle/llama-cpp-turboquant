#!/usr/bin/env python3
# v35-func.py <new> <reference> : function checks of a build on the production args (v31val/v7-*.args). Per rung:
# the reference saves a slot file after a 30k-character prompt, the new build restores it and must reuse the cells and
# answer the follow-up; 10 tool calls through the chat endpoint; on the :VISION rungs an image (a red disc and a blue
# square, drawn here) is described. One GPU job at a time; production must be stopped.
import base64, json, os, shutil, signal, struct, subprocess, sys, time, urllib.error, urllib.request, zlib
new, ref = sys.argv[1:3]
W = '/mnt/cache/bench/v31val'
U = 'http://127.0.0.1:8096'

def start(build, rung, dev, slots):
    a = [x for x in open('%s/v7-%s.args' % (W, rung)).read().split('\n') if x.strip()]
    a[a.index('--slot-save-path') + 1] = slots
    p = subprocess.Popen(['/opt/llamacpp/llama-cpp-mine-%s/build3/bin/llama-server' % build] + a + ['--host', '127.0.0.1', '--port', '8096'],
                         stdout=open('%s/func35-%s-%s.log' % (W, rung, build), 'w'), stderr=subprocess.STDOUT,
                         env=dict(os.environ, HIP_VISIBLE_DEVICES=dev), start_new_session=True)
    while True:
        try:
            urllib.request.urlopen(U + '/health', timeout=2); return p
        except Exception:
            if p.poll() is not None:
                print('  %s %s died at load' % (rung, build), flush=True); return None
            time.sleep(2)

def stop(p):
    try:
        os.killpg(p.pid, signal.SIGTERM); p.wait(timeout=60)
    except Exception:
        os.killpg(p.pid, signal.SIGKILL)
    time.sleep(4)

def post(path, body):
    try:
        return json.load(urllib.request.urlopen(urllib.request.Request(U + path, json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=1200))
    except urllib.error.HTTPError as e:
        return {'http': e.code, 'body': e.read().decode(errors='ignore')[:300]}

def png(n=448):
    rows = b''
    for y in range(n):
        rows += b'\0'
        for x in range(n):
            if (x - 120)**2 + (y - 220)**2 < 90**2: rows += b'\xe0\x10\x10'
            elif 260 < x < 410 and 150 < y < 300: rows += b'\x10\x20\xe0'
            else: rows += b'\xff\xff\xff'
    ch = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
    return b'\x89PNG\r\n\x1a\n' + ch(b'IHDR', struct.pack('>IIBBBBB', n, n, 8, 2, 0, 0, 0)) + ch(b'IDAT', zlib.compress(rows)) + ch(b'IEND', b'')

text = open('/mnt/cache/bench/prompt-32k.txt', errors='ignore').read()[:30000]
m1 = [{'role': 'user', 'content': text + '\n\nSummarise the text above in three sentences.'}]
tools = [{'type': 'function', 'function': {'name': 'search_email', 'description': 'Search the mailbox. Leave query empty to list everything.',
          'parameters': {'type': 'object', 'properties': {'query': {'type': 'string'}, 'unread_only': {'type': 'boolean'}}, 'required': ['query', 'unread_only']}}}]
def ans(d):
    return (d['choices'][0]['message'].get('content') or d['choices'][0]['message'].get('reasoning_content') or '').strip() if 'choices' in d else str(d)

for rung, dev in (('Qwen4-35B-A3B-XL-SHQ-VISION', '0'), ('Qwen3.8-Flash-Next-XL-VISION', '0,1')):
    print('### func %s' % rung, flush=True)
    slots = '%s/slots-func' % W
    shutil.rmtree(slots, ignore_errors=True); os.makedirs(slots)
    p = start(ref, rung, dev, slots)
    if not p: continue
    d = post('/v1/chat/completions', {'messages': m1, 'max_tokens': 150, 'temperature': 0, 'cache_prompt': True, 'id_slot': 0})
    a1 = d['choices'][0]['message'] if 'choices' in d else {}
    print('  %s: prompt_n %s' % (ref, d.get('timings', {}).get('prompt_n')), '| save', str(post('/slots/0?action=save', {'filename': 's.bin'}))[:200], flush=True)
    stop(p)
    p = start(new, rung, dev, slots)
    if not p: continue
    print('  %s restore:' % new, str(post('/slots/0?action=restore', {'filename': 's.bin'}))[:200])
    d = post('/v1/chat/completions', {'messages': m1 + [{'role': 'assistant', 'content': a1.get('content') or ''}, {'role': 'user', 'content': 'Now give a title for that text.'}],
                                      'max_tokens': 150, 'temperature': 0, 'cache_prompt': True, 'id_slot': 0})
    t = d.get('timings', {})
    print('  follow-up: prompt_n %s cache_n %s | %s' % (t.get('prompt_n'), t.get('cache_n'), ans(d)[:200].replace('\n', ' ')), flush=True)
    ok = bad = 0
    for seed in range(1000, 1010):
        d = post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'Summarise my unread emails.'}], 'tools': tools, 'temperature': 0.7, 'seed': seed, 'max_tokens': 400})
        calls = d['choices'][0]['message'].get('tool_calls') or [] if 'choices' in d else []
        for c in calls:
            try:
                good = 'unread_only' in json.loads(c['function']['arguments']) and '<parameter' not in c['function']['arguments']
            except ValueError:
                good = False
            ok += good; bad += not good
        bad += not calls
    print('  tool calls: %d clean, %d bad or missing' % (ok, bad), flush=True)
    d = post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(png()).decode()}},
              {'type': 'text', 'text': 'Which shapes and colours do you see, from left to right? One sentence.'}]}], 'max_tokens': 500, 'temperature': 0})
    print('  image:', ans(d)[-250:].replace('\n', ' '), flush=True)
    stop(p)
