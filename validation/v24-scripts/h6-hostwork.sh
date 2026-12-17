#!/bin/bash
# h6-hostwork.sh [build, default v24dev] [args, default g2-P.args] [samples 120] [ctx 262144] : where the decode thread's
# own work goes (not its waits for the GPU) on the 122B :XL: a 2,048-token request, gdb stacks of the server every
# ~0.3 s, and for the decode thread's samples outside any synchronize, the chains of llama/ggml frames, counted by the
# innermost 1, 2 and 4 of our frames. Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v24dev}; a=${2:-g2-P.args}; ns=${3:-120}; ctx=${4:-262144}
B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin
out=h6-$b; rm -rf $out; mkdir -p $out
mapfile -t A < $a
for i in "${!A[@]}"; do [ "${A[$i]}" = --ctx-size ] && A[$((i + 1))]=$ctx; done
env GGML_CUDA_MOE_CACHE_SLOTS=8 HIP_VISIBLE_DEVICES=0,1 setsid $B/llama-server "${A[@]}" --host 127.0.0.1 --port 8095 > $out/server.log 2>&1 &
SRV=$!
until curl -sf -o /dev/null http://127.0.0.1:8095/health; do
  kill -0 $SRV 2>/dev/null || { echo "server died"; tail -20 $out/server.log; exit 1; }; sleep 2
done
curl -s http://127.0.0.1:8095/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a long, detailed essay about the history of the printing press."}],"max_tokens":2048,"temperature":0,"cache_prompt":false}' > $out/answer.json &
C=$!
sleep 6
for i in $(seq 1 $ns); do
  timeout 20 gdb -p $SRV -batch -nx -ex 'set pagination off' -ex 'thread apply all bt 60' > $out/s$i.txt 2>/dev/null
  sleep 0.3
done
kill $C 2>/dev/null
kill -TERM -- -$SRV; sleep 10; kill -KILL -- -$SRV 2>/dev/null
python3 - $out <<'PY'
import collections, glob, re, sys
ours = re.compile(r'(llama|ggml|common_|server_|gallocr|split_state|meta_)', re.I)
c1, c2, c4 = collections.Counter(), collections.Counter(), collections.Counter()
n_dec = n_sync = 0
for f in sorted(glob.glob(sys.argv[1] + '/s*.txt')):
    for th in open(f, errors='ignore').read().split('\nThread ')[1:]:
        frames = re.findall(r'^#\d+\s+(?:0x[0-9a-f]+ in )?([^\s(]+)', th, re.M)
        if not any('llama_decode' in x for x in frames):
            continue
        n_dec += 1
        if any('synchronize' in x.lower() or 'WaitRelaxed' in x for x in frames):
            n_sync += 1
            continue
        mine = [x.split('::')[-1][:44] for x in frames if ours.search(x)]
        c1[' <- '.join(mine[:1])] += 1
        c2[' <- '.join(mine[:2])] += 1
        c4[' <- '.join(mine[:4])] += 1
print('%d decode-thread samples, %d waiting for the GPU, %d host work' % (n_dec, n_sync, n_dec - n_sync))
for name, c in (('innermost', c1), ('innermost 2', c2), ('innermost 4', c4)):
    print('-- by %s frame(s):' % name)
    for k, v in c.most_common(14):
        print('  %3d  %s' % (v, k[:230]))
PY
echo H6_DONE
