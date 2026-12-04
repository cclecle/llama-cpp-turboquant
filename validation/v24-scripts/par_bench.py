#!/usr/bin/env python3
# par_bench.py <base url> <n concurrent> <rounds> <prompt file> <label> <results.jsonl> [max_tokens 2048] : the multi-slot
# rungs (:M np 2, :S np 4, unified KV) under full load: every round sends n requests AT ONCE (the 32k prompt with its
# own random first word each, so no request shares another's cache; prompt caching on; the preset's sampling) and waits
# for all. Per request the server's timings (decode t/s while the others decode too, prefill, accepted drafts) and the
# text length (a corrupted answer is 2,048 '/' = ~2k chars, a normal one ~8k); per round the summed decode t/s (the
# slots decode together, so the sum is the server's throughput) and the wall time.
import binascii, json, os, sys, threading, time, urllib.request

base, n, rounds, prompt_file, label, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]
max_tokens = int(sys.argv[7]) if len(sys.argv) > 7 else 2048
prompt = open(prompt_file, encoding='utf-8', errors='ignore').read()


def one(res, i):
    text = 'w%s %s' % (binascii.hexlify(os.urandom(4)).decode(), prompt)
    body = {'messages': [{'role': 'user', 'content': text}], 'max_tokens': max_tokens, 'cache_prompt': True}
    t0 = time.time()
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request(base + '/v1/chat/completions', json.dumps(body).encode(),
            {'Content-Type': 'application/json'}), timeout=3600))
    except Exception as e:
        res[i] = {'error': str(e), 'wall': time.time() - t0}
        return
    t = d.get('timings', {}); m = d['choices'][0]['message']
    txt = (m.get('reasoning_content') or '') + (m.get('content') or '')
    res[i] = {'decode_tps': t.get('predicted_per_second'), 'prefill_tps': t.get('prompt_per_second'),
              'tokens': t.get('predicted_n'), 'accepted': t.get('draft_n_accepted'), 'drafted': t.get('draft_n'),
              'chars': len(txt), 'finish': d['choices'][0].get('finish_reason'), 'wall': time.time() - t0}


for r in range(rounds):
    res = [None] * n
    th = [threading.Thread(target=one, args=(res, i)) for i in range(n)]
    t0 = time.time()
    for x in th:
        x.start()
    for x in th:
        x.join()
    wall = time.time() - t0
    ok = [x for x in res if x and 'error' not in x]
    agg = sum(x['decode_tps'] or 0 for x in ok)
    print('%s round %d: %d/%d ok, summed decode %.1f t/s, per request %s, prefill %s, chars %s, wall %.0f s' % (
        label, r + 1, len(ok), n, agg, ' '.join('%.1f' % (x['decode_tps'] or 0) for x in ok),
        ' '.join('%.0f' % (x['prefill_tps'] or 0) for x in ok), ' '.join(str(x['chars']) for x in ok), wall), flush=True)
    for x in res:
        if x and 'error' in x:
            print('  error: %s' % x['error'], flush=True)
    with open(out, 'a') as f:
        f.write(json.dumps({'label': '%s-r%d' % (label, r + 1), 'n': n, 'summed_decode_tps': agg, 'wall': wall,
                            'requests': res}) + '\n')
