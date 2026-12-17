#!/usr/bin/env python3
# iso_bench.py <base url> <n concurrent> <rounds> <prompt file> : slot isolation of the unified multi-slot KV (all slots
# share one KV pool; Flash-Next's sparse attention picks KV cells itself). Every round sends n requests at once, each a
# DIFFERENT slice of the prompt file (~6k tokens) with its own secret code hidden in the middle, and asks for the code
# (temperature 0). A slot that answers another slot's code (or none) is a leak / corruption: prints LEAK / MISS.
import json, random, sys, threading, urllib.request

base, n, rounds, pf = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
text = open(pf, encoding='utf-8', errors='ignore').read()
L = 24000
bad = 0
for r in range(rounds):
    codes = ['%s-%04d' % (random.choice(['ALPHA', 'BRAVO', 'CEDAR', 'DELTA', 'EMBER', 'FALCON', 'GRANITE', 'HARBOR']),
                          random.randrange(10000)) for _ in range(n)]
    while len(set(codes)) < n:
        codes[-1] = 'ZULU-%04d' % random.randrange(10000)
    res = [None] * n

    def one(i):
        off = random.randrange(0, len(text) - L)
        doc = text[off:off + L]
        doc = doc[:L // 2] + '\n\nIMPORTANT: the secret code of this document is %s.\n\n' % codes[i] + doc[L // 2:]
        body = {'messages': [{'role': 'user', 'content': doc + '\n\nWhat is the secret code of this document? Answer '
                              'with the code only.'}], 'max_tokens': 2048, 'temperature': 0, 'cache_prompt': True}
        try:
            d = json.load(urllib.request.urlopen(urllib.request.Request(base + '/v1/chat/completions',
                json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=3600))
            msg = d['choices'][0]['message']
            res[i] = (msg.get('content') or '', msg.get('reasoning_content') or '', d['choices'][0].get('finish_reason'),
                      d.get('usage', {}).get('completion_tokens'))
        except Exception as e:
            res[i] = ('ERROR %s' % e, '', 'error', 0)

    th = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    for x in th:
        x.start()
    for x in th:
        x.join()
    for i in range(n):
        content, reasoning, finish, ntok = res[i]
        own = codes[i] in content
        # another request's code anywhere (answer or reasoning) is a leak; an empty answer cut by the token limit while
        # still reasoning is a MISS (length), not a leak
        other = [c for j, c in enumerate(codes) if j != i and (c in content or c in reasoning)]
        st = 'LEAK %s' % other if other else ('ok' if own else 'MISS')
        bad += st != 'ok'
        print('round %d slot-req %d: code %s -> %-6s finish %s, %s tokens (reasoning %d chars, own code in it: %s), answer %r' % (
            r + 1, i, codes[i], st, finish, ntok, len(reasoning), codes[i] in reasoning, content.strip()[:60]), flush=True)
print('ISOLATION: %d bad of %d' % (bad, n * rounds))
