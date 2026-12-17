#!/bin/bash
# h3-syncstack.sh [build, default v24dev] [args file, default g2-P.args] [samples 40] : who calls hipStreamSynchronize
# ~337 times per 122B decode step (h1). Starts the server (65k ctx), sends a short prompt with 2,048 tokens to generate,
# and during the decode takes gdb samples of every thread; for the samples inside a stream/device synchronize, counts
# the chain of llama/ggml frames above it (innermost 6). Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v24dev}; a=${2:-g2-P.args}; ns=${3:-40}
B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin
out=h3-$b; rm -rf $out; mkdir -p $out
mapfile -t A < $a
for i in "${!A[@]}"; do [ "${A[$i]}" = --ctx-size ] && A[$((i + 1))]=65536; done
env GGML_CUDA_MOE_CACHE_SLOTS=8 HIP_VISIBLE_DEVICES=0,1 setsid $B/llama-server "${A[@]}" --host 127.0.0.1 --port 8095 > $out/server.log 2>&1 &
SRV=$!
until curl -sf -o /dev/null http://127.0.0.1:8095/health; do
  kill -0 $SRV 2>/dev/null || { echo "server died"; tail -20 $out/server.log; exit 1; }; sleep 2
done
python3 - > $out/body.json <<'PY'
import json
print(json.dumps({'messages': [{'role': 'user', 'content': 'Write a long, detailed essay about the history of the printing press.'}],
                  'max_tokens': 2048, 'temperature': 0, 'cache_prompt': False}))
PY
curl -s http://127.0.0.1:8095/v1/chat/completions -H 'Content-Type: application/json' -d @$out/body.json > $out/answer.json &
C=$!
sleep 8
for i in $(seq 1 $ns); do
  timeout 20 gdb -p $SRV -batch -nx -ex 'set pagination off' -ex 'thread apply all bt 40' > $out/s$i.txt 2>/dev/null
  sleep 0.3
done
wait $C
python3 -c "import json; t=json.load(open('$out/answer.json'))['timings']; print('timings', {k: t.get(k) for k in ('predicted_n','predicted_per_second','draft_n','draft_n_accepted')})"
kill -TERM -- -$SRV; sleep 10; kill -KILL -- -$SRV 2>/dev/null
python3 - $out <<'PY'
import collections, glob, re, sys
sync = re.compile(r'(hipStreamSynchronize|hipDeviceSynchronize|hipEventSynchronize|ihipStreamSynchronize|synchronize)', re.I)
ours = re.compile(r'(llama|ggml|common_|server_|slot|spec)', re.I)
chains = collections.Counter(); tops = collections.Counter(); n = 0
for f in sorted(glob.glob(sys.argv[1] + '/s*.txt')):
    for th in open(f, errors='ignore').read().split('\nThread ')[1:]:
        frames = re.findall(r'^#\d+\s+(?:0x[0-9a-f]+ in )?([^\s(]+)', th, re.M)
        if not frames or not any(ours.search(x) for x in frames):
            continue
        if not any('llama_decode' in x or 'ggml_backend_sched' in x or 'common_' in x for x in frames):
            continue
        n += 1
        mine = [x for x in frames if ours.search(x)]
        tops[(frames[0] if not ours.search(frames[0]) else '') + ' <- ' + (mine[0] if mine else '?')] += 1
        if any(sync.search(x) for x in frames[:12]):
            chains[' <- '.join(mine[:6])] += 1
print('%d decode-thread samples; innermost frame <- first of ours:' % n)
for k, v in tops.most_common(10):
    print('  %3d  %s' % (v, k[:200]))
print('inside a synchronize, by caller chain:')
for k, v in chains.most_common(12):
    print('  %3d  %s' % (v, k[:400]))
PY
echo H3_DONE
