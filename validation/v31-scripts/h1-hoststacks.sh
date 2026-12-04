#!/bin/bash
# h1-hoststacks.sh <build> [args, default fn-xl-final.args] [samples 80] : what the server's decode thread does during the SECOND greedy request of a load (32k prompt, 1,024 tokens; the n-gram drafters are primed by the first request, so drafts are long): gdb stack samples of the server, and for the thread inside update_slots the chain of llama/ggml/server frames, counted (the 7 outermost frames below update_slots). H1_WAIT: seconds from the start of the second request to the first sample (default 24, past the prefill). One GPU job at a time; production must already be stopped.
cd /mnt/gguf/r9v/bench
b=$1; a=${2:-fn-xl-final.args}; ns=${3:-80}
pgrep -a llama-server && { echo "a llama-server is running"; exit 1; }
out=h1-$b; rm -rf $out; mkdir -p $out
mapfile -t A < $a
HIP_VISIBLE_DEVICES=0,1 setsid /opt/llamacpp/llama-cpp-mine-$b/build3/bin/llama-server "${A[@]}" --host 127.0.0.1 --port 8090 > $out/server.log 2>&1 &
SRV=$!
until curl -sf -o /dev/null http://127.0.0.1:8090/health; do
  kill -0 $SRV 2>/dev/null || { echo "server died"; tail -20 $out/server.log; exit 1; }; sleep 2
done
python3 - > $out/body.json <<'PY'
import json
text = open('prompt-32k.txt', errors='ignore').read()
print(json.dumps({'messages': [{'role': 'user', 'content': text}], 'max_tokens': 1024, 'temperature': 0, 'cache_prompt': False}))
PY
curl -s http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' -d @$out/body.json > $out/answer1.json
curl -s http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' -d @$out/body.json > $out/answer.json &
REQ=$!
sleep ${H1_WAIT:-24}
for i in $(seq 1 $ns); do
  kill -0 $REQ 2>/dev/null || break
  timeout 20 gdb -p $SRV -batch -nx -ex 'set pagination off' -ex 'thread apply all bt 60' > $out/s$i.txt 2>/dev/null
done
wait $REQ
python3 -c "import json; d=json.load(open('$out/answer.json')); print('timings', {k: d['timings'].get(k) for k in ('predicted_n','predicted_per_second','draft_n','draft_n_accepted')})"
kill -TERM -- -$SRV; sleep 10; kill -KILL -- -$SRV 2>/dev/null
python3 - $out <<'PY'
import collections, glob, re, sys
ours = re.compile(r'(llama|ggml|common_|server_|gallocr|split_state|meta_|hip[A-Z])', re.I)
chains = collections.Counter(); n = 0
for f in sorted(glob.glob(sys.argv[1] + '/s*.txt')):
    for th in open(f, errors='ignore').read().split('\nThread ')[1:]:
        frames = re.findall(r'^#\d+\s+(?:0x[0-9a-f]+ in )?([^\s(]+)', th, re.M)
        idx = [i for i, fr in enumerate(frames) if 'update_slots' in fr]
        if not idx: continue
        n += 1
        mine = [fr for fr in frames[:idx[0]] if ours.search(fr)]
        chains[' < '.join(fr[-46:] for fr in mine[-7:][::-1])] += 1
print('%d samples of the decode thread' % n)
for k, v in chains.most_common(30):
    print('%4d  %s' % (v, k))
PY
