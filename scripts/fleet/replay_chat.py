#!/usr/bin/env python3
# replay_chat.py <base url> <request.json> <results.jsonl> [runs 1] [concurrency 1]
# Replays a whole /v1/chat/completions request body (as a client sent it: messages, tools, kwargs) N times, C at a
# time, streaming, and records how each one ENDED: HTTP status + error body, finish_reason, the usage chunk, the
# number of content / reasoning / tool-call chunks, and "cut" = the stream closed without a finish_reason (a dead
# server instance looks like that). Prompt caching stays on, as clients use it.
# REPLAY_SET='{"model": "X", "max_tokens": 16}': JSON merged over the body (e.g. route to a preset, cap output).
# REPLAY_UNSET=max_tokens,tools: keys removed from the body.
# REPLAY_CANCEL_AFTER=secs: even-numbered runs close their connection that long after the request was sent (a client
#   that gives up mid-stream); odd-numbered runs read to the end. With concurrency 1 every cancel is followed by a
#   request that reuses the cancelled slot.
# REPLAY_MESSAGES=N: keep only the first N messages (to rebuild an earlier request of the same conversation).
# Prints one line per run and a summary; exits 1 if any run was cut or failed with HTTP >= 500.
import json, os, sys, threading, time, urllib.error, urllib.request

base, req_file, out = sys.argv[1:4]
runs = int(sys.argv[4]) if len(sys.argv) > 4 else 1
conc = int(sys.argv[5]) if len(sys.argv) > 5 else 1

body = json.load(open(req_file, encoding='utf-8'))
body.update(json.loads(os.environ.get('REPLAY_SET', '{}')))
for k in filter(None, os.environ.get('REPLAY_UNSET', '').split(',')):
    body.pop(k, None)
if os.environ.get('REPLAY_MESSAGES'):
    body['messages'] = body['messages'][:int(os.environ['REPLAY_MESSAGES'])]
stream = body.get('stream', True)
cancel_after = float(os.environ.get('REPLAY_CANCEL_AFTER', '0'))
if stream:
    body['stream_options'] = {'include_usage': True}

lock = threading.Lock()
results = []


def one(i):
    r = {'run': i, 'status': None, 'cut': False, 'finish': None, 'usage': None, 'n_content': 0, 'n_reasoning': 0,
         'n_tool': 0, 'error': None, 't0': time.time()}
    data = json.dumps(body).encode()
    req = urllib.request.Request(base + '/v1/chat/completions', data=data, headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=3600) as resp:
            r['status'] = resp.status
            if not stream:
                j = json.loads(resp.read())
                r['finish'] = j['choices'][0].get('finish_reason')
                r['usage'] = j.get('usage')
            else:
                done = False
                for raw in resp:
                    if cancel_after and i % 2 == 0 and time.time() - r['t0'] > cancel_after:
                        r['cancelled'] = True
                        resp.close()
                        break
                    line = raw.decode('utf-8', 'replace').strip()
                    if not line.startswith('data:'):
                        continue
                    payload = line[5:].strip()
                    if payload == '[DONE]':
                        done = True
                        break
                    j = json.loads(payload)
                    if j.get('usage'):
                        r['usage'] = j['usage']
                    for c in j.get('choices', []):
                        d = c.get('delta', {})
                        r['n_content'] += bool(d.get('content'))
                        r['n_reasoning'] += bool(d.get('reasoning_content'))
                        r['n_tool'] += bool(d.get('tool_calls'))
                        if c.get('finish_reason'):
                            r['finish'] = c['finish_reason']
                r['cut'] = not r.get('cancelled') and (not done or r['finish'] is None)
    except urllib.error.HTTPError as e:
        r['status'] = e.code
        r['error'] = e.read().decode('utf-8', 'replace')[:600]
    except Exception as e:  # connection reset / incomplete read mid-stream = cut
        r['cut'] = True
        r['error'] = repr(e)[:600]
    r['secs'] = round(time.time() - r['t0'], 1)
    with lock:
        results.append(r)
        print(json.dumps(r), flush=True)
        with open(out, 'a', encoding='utf-8') as f:
            f.write(json.dumps(r) + '\n')


todo = list(range(runs))
def worker():
    while True:
        with lock:
            if not todo:
                return
            i = todo.pop(0)
        one(i)

ths = [threading.Thread(target=worker) for _ in range(conc)]
for t in ths:
    t.start()
for t in ths:
    t.join()
bad = [r for r in results if r['cut'] or (r['status'] or 0) >= 500]
print(f'SUMMARY runs={len(results)} cut={sum(r["cut"] for r in results)} '
      f'http5xx={sum((r["status"] or 0) >= 500 for r in results)} '
      f'http4xx={sum(400 <= (r["status"] or 0) < 500 for r in results)}', flush=True)
sys.exit(1 if bad else 0)
