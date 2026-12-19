#!/usr/bin/env python3
# spec-parity.py <build> <reference args> <args>... : speculative decoding must not change a greedy text. One server per
# args file (port 8090), the same greedy requests on each (the 32k prompt, then 3 short prompts, SP_TOKENS tokens, default
# 600), and for every args file after the first: the number of leading tokens equal to the reference, per request.
# A late split is rounding (batched verify kernels), an early one is a state error. Production must be stopped.
import json, os, signal, subprocess, sys, time, urllib.request

B = '/opt/llamacpp/llama-cpp-mine-%s/build3/bin' % sys.argv[1]
URL = 'http://127.0.0.1:8090'
N = int(os.environ.get('SP_TOKENS', '600'))
body = open('/mnt/cache/bench/prompt-32k.txt', errors='ignore').read()
PROMPTS = [
    body + '\n\nSummarise the text above in detail.',
    'Explain how a transistor works, then how logic gates are built from transistors, in detail.',
    'Write a Python module that implements an LRU cache with a time-to-live per entry, with tests.',
    'Write a detailed essay on how the printing press changed Europe between 1450 and 1650.',
]


def run(args_file):
    args = [x for x in open(args_file).read().split('\n') if x.strip()]
    p = subprocess.Popen([B + '/llama-server'] + args + ['--host', '127.0.0.1', '--port', '8090'],
                         stdout=open('/mnt/cache/bench/v31val/spec-parity.log', 'w'), stderr=subprocess.STDOUT,
                         env=dict(os.environ, HIP_VISIBLE_DEVICES='0,1'), start_new_session=True)
    out = []
    try:
        while True:
            try:
                urllib.request.urlopen(URL + '/health', timeout=5); break
            except Exception:
                if p.poll() is not None:
                    print('server died: %s' % args_file); sys.exit(1)
                time.sleep(2)
        for text in PROMPTS:
            d = json.load(urllib.request.urlopen(urllib.request.Request(URL + '/completion', json.dumps(
                {'prompt': '[INST]' + text + '[/INST]', 'n_predict': N, 'temperature': 0, 'cache_prompt': False,
                 'return_tokens': True}).encode(), {'Content-Type': 'application/json'}), timeout=3600))
            t = d['timings']
            steps = t['predicted_n'] - t.get('draft_n_accepted', 0)
            out.append((d.get('tokens', []), t['predicted_per_second'], t['predicted_n'] / max(steps, 1)))
    finally:
        os.killpg(p.pid, signal.SIGTERM); time.sleep(10)
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        time.sleep(3)
    return out


ref = run(sys.argv[2])
print('%-28s %s' % (os.path.basename(sys.argv[2]), '  '.join('%d tok %.1f t/s' % (len(t), s) for t, s, _ in ref)), flush=True)
for f in sys.argv[3:]:
    cur = run(f)
    cells = []
    for (rt, _, _), (ct, s, tps) in zip(ref, cur):
        same = 0
        while same < min(len(rt), len(ct)) and rt[same] == ct[same]:
            same += 1
        cells.append('%d/%d same, %.1f t/s, %.2f tok/step' % (same, len(rt), s, tps))
    print('%-28s %s' % (os.path.basename(f), '  |  '.join(cells)), flush=True)
print('PARITY_DONE')
