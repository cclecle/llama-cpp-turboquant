#!/usr/bin/env python3
# nc-soak.py <build> <args file> [minutes, default 20] : stability soak of one rung on a fresh server (port 8090): for the given
# time, a mix of requests with the server's own sampling - a growing multi-turn chat on the prompt cache, the 32k prompt
# with a new first word, a tool call, an image (if the args carry --mmproj), a long-context follow-up, and a slot save /
# restore followed by a continuation. Every answer is checked (not empty, a normal finish reason, no error); prints one
# line per request kind with counts, decode speed and failures, and the peak VRAM. Production must be stopped.
import base64, json, os, random, signal, struct, subprocess, sys, time, urllib.error, urllib.request, zlib

B = '/opt/llamacpp/llama-cpp-mine-%s/build3/bin' % sys.argv[1]
args = [x for x in open(sys.argv[2]).read().split('\n') if x.strip()]
minutes = float(sys.argv[3]) if len(sys.argv) > 3 else 20
URL = 'http://127.0.0.1:8090'
log = open('/mnt/cache/bench/v31val/nc-soak.log', 'w')
p = subprocess.Popen([B + '/llama-server'] + args + ['--host', '127.0.0.1', '--port', '8090'], stdout=log, stderr=subprocess.STDOUT,
                     env=dict(os.environ, HIP_VISIBLE_DEVICES='0,1'), start_new_session=True)
peak = [0, 0]


def vram():
    for i, c in enumerate(('0000:03:00.0', '0000:07:00.0')):
        peak[i] = max(peak[i], int(open('/sys/bus/pci/devices/%s/mem_info_vram_used' % c).read()) >> 20)


def post(path, body, timeout=3600):
    try:
        return json.load(urllib.request.urlopen(urllib.request.Request(URL + path, json.dumps(body).encode(),
                                                {'Content-Type': 'application/json'}), timeout=timeout))
    except urllib.error.HTTPError as e:
        return {'http': e.code, 'body': e.read().decode(errors='ignore')[:300]}
    except Exception as e:  # noqa: BLE001
        return {'exception': repr(e)[:300]}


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


stats = {}


def note(kind, d, check=None):
    s = stats.setdefault(kind, {'n': 0, 'fail': 0, 'tok': 0, 'ms': 0.0, 'why': []})
    s['n'] += 1
    ok = 'choices' in d
    why = ''
    if ok:
        m = d['choices'][0]['message']
        text = (m.get('content') or '') + (m.get('reasoning_content') or '')
        fr = d['choices'][0].get('finish_reason')
        if not (text.strip() or m.get('tool_calls')):
            ok, why = False, 'empty answer'
        elif fr not in ('stop', 'length', 'tool_calls'):
            ok, why = False, 'finish %s' % fr
        elif check and not check(m):
            ok, why = False, 'content check: %r' % text[-120:]
        t = d.get('timings', {})
        s['tok'] += t.get('predicted_n', 0); s['ms'] += t.get('predicted_ms', 0.0)
    else:
        why = str(d)[:200]
    if not ok:
        s['fail'] += 1; s['why'].append(why)
        print('FAIL %s: %s' % (kind, why), flush=True)
    vram()
    return ok


TOPICS = ['the printing press', 'heat pumps', 'the transistor', 'lighthouses', 'sourdough bread', 'the Roman roads', 'tides',
          'the bicycle', 'coral reefs', 'paper money']
tools = [{'type': 'function', 'function': {'name': 'search_email', 'description': 'Search the mailbox. Leave query empty to list everything.',
          'parameters': {'type': 'object', 'properties': {'query': {'type': 'string'}, 'unread_only': {'type': 'boolean'}}, 'required': ['query', 'unread_only']}}}]
try:
    while True:
        try:
            urllib.request.urlopen(URL + '/health', timeout=5); break
        except Exception:
            if p.poll() is not None:
                print('server died at load'); sys.exit(1)
            time.sleep(2)
    body = open('/mnt/cache/bench/prompt-32k.txt', errors='ignore').read()
    rnd = random.Random(7)
    t_end = time.time() + 60*minutes
    chat = []
    it = 0
    while time.time() < t_end:
        it += 1
        # a multi-turn chat, restarted every 6 turns
        if len(chat) >= 12:
            chat = []
        chat.append({'role': 'user', 'content': 'Tell me three surprising facts about %s, then ask me a question about it.' % rnd.choice(TOPICS)
                     if not chat else 'Interesting. Answer your own question in detail, then give one more fact.'})
        d = post('/v1/chat/completions', {'messages': chat, 'max_tokens': 400, 'cache_prompt': True, 'id_slot': 0})
        if note('chat turn', d):
            chat.append({'role': 'assistant', 'content': d['choices'][0]['message'].get('content') or '...'})
        else:
            chat = []
        if it % 3 == 0:
            d = post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'Summarise my unread emails.'}], 'tools': tools, 'max_tokens': 800})
            note('tool call', d, lambda m: bool(m.get('tool_calls')))
        if it % 4 == 0 and '--mmproj' in args:
            d = post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': [
                     {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(png()).decode()}},
                     {'type': 'text', 'text': 'Which shapes and colours do you see, from left to right? One sentence.'}]}], 'max_tokens': 800})
            note('image', d, lambda m: 'red' in ((m.get('content') or '') + (m.get('reasoning_content') or '')).lower())
        if it % 5 == 0:
            m32 = [{'role': 'user', 'content': '%s. %s\n\nSummarise the text above in five sentences.' % (rnd.choice(TOPICS), body)}]
            d = post('/v1/chat/completions', {'messages': m32, 'max_tokens': 500, 'cache_prompt': True, 'id_slot': 0})
            if note('32k prompt', d):
                # a follow-up on the cached 32k prompt, across a slot save and restore
                r1 = post('/slots/0?action=save', {'filename': 'nc-soak.bin'})
                r2 = post('/slots/0?action=restore', {'filename': 'nc-soak.bin'})
                s = stats.setdefault('slot save/restore', {'n': 0, 'fail': 0, 'tok': 0, 'ms': 0.0, 'why': []})
                s['n'] += 1
                if 'n_saved' not in r1 or 'n_restored' not in r2:
                    s['fail'] += 1; s['why'].append(str((r1, r2))[:200]); print('FAIL slot: %s' % str((r1, r2))[:200], flush=True)
                m32 += [{'role': 'assistant', 'content': d['choices'][0]['message'].get('content') or '...'},
                        {'role': 'user', 'content': 'Now give a short title for that text.'}]
                d = post('/v1/chat/completions', {'messages': m32, 'max_tokens': 300, 'cache_prompt': True, 'id_slot': 0})
                note('32k follow-up', d)
                t = d.get('timings', {})
                if t.get('prompt_n', 0) > 2000:
                    print('NOTE follow-up reprocessed %d prompt tokens (cache %s)' % (t.get('prompt_n'), t.get('cache_n')), flush=True)
        if p.poll() is not None:
            print('SERVER DIED during the soak'); break
    for kind, s in stats.items():
        print('%-18s %4d requests, %d failed%s' % (kind, s['n'], s['fail'], ', %.1f t/s' % (1000*s['tok']/s['ms']) if s['ms'] else ''))
    print('peak vram %d %d MiB, server %s' % (peak[0], peak[1], 'alive' if p.poll() is None else 'DEAD'))
finally:
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM); time.sleep(10)
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
print('SOAK_DONE')
