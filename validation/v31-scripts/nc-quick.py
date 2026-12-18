#!/usr/bin/env python3
# nc-quick.py <build> <args file> [needle copies, default 4] : quick functional check of one rung on a fresh server (port 8090):
# a passphrase needle over <copies> x prompt-32k.txt, the 32k greedy request (decode and draft acceptance), 10 tool calls,
# and an image (a red disc left of a blue square) when the args carry --mmproj. Production must be stopped.
import base64, json, os, signal, struct, subprocess, sys, time, urllib.error, urllib.request, zlib

B = '/opt/llamacpp/llama-cpp-mine-%s/build3/bin' % sys.argv[1]
args = [x for x in open(sys.argv[2]).read().split('\n') if x.strip()]
copies = int(sys.argv[3]) if len(sys.argv) > 3 else 4
URL = 'http://127.0.0.1:8090'
log = open('/mnt/cache/bench/v31val/nc-quick.log', 'w')
p = subprocess.Popen([B + '/llama-server'] + args + ['--host', '127.0.0.1', '--port', '8090'], stdout=log, stderr=subprocess.STDOUT,
                     env=dict(os.environ, HIP_VISIBLE_DEVICES='0,1'), start_new_session=True)

def post(path, body, timeout=7200):
    try:
        return json.load(urllib.request.urlopen(urllib.request.Request(URL + path, json.dumps(body).encode(),
                                                {'Content-Type': 'application/json'}), timeout=timeout))
    except urllib.error.HTTPError as e:
        return {'http': e.code, 'body': e.read().decode(errors='ignore')[:300]}

def vram():
    return ' '.join('%d' % (int(open('/sys/bus/pci/devices/%s/mem_info_vram_used' % c).read()) >> 20) for c in ('0000:03:00.0', '0000:07:00.0'))

def stats(d):
    t = d.get('timings', {})
    steps = t.get('predicted_n', 0) - t.get('draft_n_accepted', 0)
    return 'prompt %s tok, prefill %.0f t/s, decode %.2f t/s, %.2f tok/step (draft %s/%s), vram %s MiB' % (
        t.get('prompt_n'), t.get('prompt_per_second', 0), t.get('predicted_per_second', 0), t.get('predicted_n', 0) / max(steps, 1),
        t.get('draft_n_accepted'), t.get('draft_n'), vram())

def ans(d):
    m = d['choices'][0]['message'] if 'choices' in d else {}
    return (m.get('content') or m.get('reasoning_content') or str(d)).strip()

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

try:
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen(URL + '/health', timeout=5); break
        except Exception:
            if p.poll() is not None:
                print('server died'); sys.exit(1)
            time.sleep(2)
    print('loaded in %.0f s, vram %s MiB' % (time.time() - t0, vram()), flush=True)
    body = open('/mnt/cache/bench/prompt-32k.txt', errors='ignore').read()
    code = 'BLUE-HARBOR-7731'
    d = post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'The secret passphrase is %s. Remember it.\n\n' % code + body * copies +
             '\n\nWhat is the secret passphrase given at the very beginning of this message? Answer with the passphrase only.'}],
             'max_tokens': 4096, 'temperature': 0, 'cache_prompt': False})
    m = d['choices'][0]['message'] if 'choices' in d else {}
    print('needle: %s | found %s | finish %s | content %r | reasoning tail %r' % (stats(d), code in (m.get('content') or ''),
          d['choices'][0].get('finish_reason') if 'choices' in d else d, (m.get('content') or '')[-120:],
          (m.get('reasoning_content') or '')[-200:]), flush=True)
    for r in range(2):
        d = post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': body}], 'max_tokens': 1024, 'temperature': 0, 'cache_prompt': False})
        print('32k greedy: %s' % stats(d), flush=True)
    tools = [{'type': 'function', 'function': {'name': 'search_email', 'description': 'Search the mailbox. Leave query empty to list everything.',
              'parameters': {'type': 'object', 'properties': {'query': {'type': 'string'}, 'unread_only': {'type': 'boolean'}}, 'required': ['query', 'unread_only']}}}]
    ok = bad = 0
    for seed in range(1000, 1010):
        d = post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'Summarise my unread emails.'}], 'tools': tools,
                 'temperature': 0.7, 'seed': seed, 'max_tokens': 1500})
        calls = (d['choices'][0]['message'].get('tool_calls') or []) if 'choices' in d else []
        for c in calls:
            try:
                good = 'unread_only' in json.loads(c['function']['arguments'])
            except ValueError:
                good = False
            ok += good; bad += not good
        bad += not calls
    print('tool calls: %d clean, %d bad or missing' % (ok, bad), flush=True)
    if '--mmproj' in args:
        d = post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': [
                 {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(png()).decode()}},
                 {'type': 'text', 'text': 'Which shapes and colours do you see, from left to right? One sentence.'}]}], 'max_tokens': 1500, 'temperature': 0})
        print('image: %s | %r' % (stats(d), ans(d)[-250:]), flush=True)
finally:
    os.killpg(p.pid, signal.SIGTERM); time.sleep(10)
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
print('NCQ_DONE')
