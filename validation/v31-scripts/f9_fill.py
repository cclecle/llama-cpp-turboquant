#!/usr/bin/env python3
# f9_fill.py <chunk tokens> <fill> [fill ...] : client of f9-fill.sh. A conversation on the server at 127.0.0.1:8090: before each fill a turn brings the cache to about that many tokens, then a measured turn adds <chunk tokens>. The text is prompt-32k.txt cut in parts with distinct headers (about 3.63 bytes per token). Each turn generates 16 tokens and is sent back as history, so the next turn only processes its new user message. Each line ends with the CLOCK_MONOTONIC ns of the request's start and end (the clock of the rocprofv3 trace, for k13_fill.py).
import json, sys, time, urllib.request

chunk, fills = int(sys.argv[1]), [int(x) for x in sys.argv[2:]]
doc = open('prompt-32k.txt', errors='ignore').read()
bpt = len(doc) / 32000.0
pos, part = 0, 0


def text(tokens):
    global pos, part
    n, out = int(tokens * bpt), []
    while n > 0:
        take = min(n, len(doc) - pos)
        part += 1
        out.append('\n\n=== part %d ===\n\n' % part + doc[pos:pos + take])
        pos = (pos + take) % len(doc); n -= take
    return ''.join(out)


msgs, fill = [], 0


def turn(tokens, kind):
    global fill
    msgs.append({'role': 'user', 'content': text(tokens)})
    req = {'messages': msgs, 'max_tokens': 16, 'temperature': 0, 'cache_prompt': True}
    t0 = time.monotonic_ns()
    d = json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8090/v1/chat/completions',
        json.dumps(req).encode(), {'Content-Type': 'application/json'}), timeout=3600))
    t, m = d['timings'], d['choices'][0]['message']
    msgs.append({'role': 'assistant', 'content': m.get('content') or '', 'reasoning_content': m.get('reasoning_content') or ''})
    vram = ' '.join('%d' % (int(open('/sys/bus/pci/devices/%s/mem_info_vram_used' % c).read()) >> 20)
                    for c in ('0000:03:00.0', '0000:07:00.0'))
    print('turn %-7s fill %6d  new %6d tokens  %7.0f ms  %6.0f t/s  vram %s MiB  mono %d %d' % (
        kind, fill, t['prompt_n'], t['prompt_ms'], t['prompt_per_second'], vram, t0, time.monotonic_ns()), flush=True)
    fill += t['prompt_n'] + t['predicted_n']
    time.sleep(3)


for f in fills:
    if f - fill > 256:
        turn(f - fill, 'fill')
    turn(chunk, 'measure')
