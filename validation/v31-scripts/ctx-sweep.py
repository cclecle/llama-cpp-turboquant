#!/usr/bin/env python3
# ctx-sweep.py <build> <args file> <tokens>... : on one fresh server (port 8090), a greedy request per prompt size (words of
# prompt-32k.txt, roughly the given token count, then a question about the text) through /completion with the raw prompt,
# printing the start of the generated text with special tokens shown, to see at which context the output breaks.
import json, os, signal, subprocess, sys, time, urllib.request

B = '/opt/llamacpp/llama-cpp-mine-%s/build3/bin' % sys.argv[1]
args = [x for x in open(sys.argv[2]).read().split('\n') if x.strip()]
URL = 'http://127.0.0.1:8090'
log = open('/mnt/cache/bench/v31val/ctx-sweep.log', 'w')
p = subprocess.Popen([B + '/llama-server'] + args + ['--host', '127.0.0.1', '--port', '8090'], stdout=log, stderr=subprocess.STDOUT,
                     env=dict(os.environ, HIP_VISIBLE_DEVICES='0,1'), start_new_session=True)

def post(path, body):
    return json.load(urllib.request.urlopen(urllib.request.Request(URL + path, json.dumps(body).encode(),
                                            {'Content-Type': 'application/json'}), timeout=7200))

try:
    while True:
        try:
            urllib.request.urlopen(URL + '/health', timeout=5); break
        except Exception:
            if p.poll() is not None:
                print('server died'); sys.exit(1)
            time.sleep(2)
    words = open('/mnt/cache/bench/prompt-32k.txt', errors='ignore').read().split(' ')
    for n in [int(x) for x in sys.argv[3:]]:
        text = ' '.join(words[:int(n * 0.75)]) + '\n\nIn one sentence, what is the text above about?'
        prompt = '<s>[INST]' + text + '[/INST]'
        d = post('/completion', {'prompt': prompt, 'n_predict': 120, 'temperature': 0, 'cache_prompt': False, 'return_tokens': True})
        print('%7d tokens: %r' % (d['tokens_evaluated'], d['content'][:300]), flush=True)
        print('         ids: %s' % d.get('tokens', [])[:24], flush=True)
finally:
    os.killpg(p.pid, signal.SIGTERM); time.sleep(10)
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
print('SWEEP_DONE')
