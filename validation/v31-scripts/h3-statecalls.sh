#!/bin/bash
# h3-statecalls.sh <build> [args, default fn-xl-final.args] [seconds 40] : who reads or writes many tensors at once during the SECOND greedy request of a load (the batched state reads / writes of checkpoints and restores): gdb breakpoints on ggml_backend_tensor_get_n / ggml_backend_tensor_set_n print the tensor count (6th argument, register r9: no debug info needed) and the callers, counted per call chain; the calls of llama_context::state_seq_get_data / state_seq_set_data are counted too (builds without the batched tensor calls). H3_WAIT: seconds from the start of the second request to the attach (default 24, past the prefill). One GPU job at a time; production must already be stopped.
cd /mnt/gguf/r9v/bench
b=$1; a=${2:-fn-xl-final.args}; secs=${3:-40}
pgrep -a llama-server && { echo "a llama-server is running"; exit 1; }
out=h3-$b; rm -rf $out; mkdir -p $out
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
sleep ${H3_WAIT:-24}
cat > $out/gdb.cmd <<'GDB'
set pagination off
set confirm off
break llama_context::state_seq_get_data
commands
silent
printf "HIT seq_get 0\n"
bt 6
continue
end
break llama_context::state_seq_set_data
commands
silent
printf "HIT seq_set 0\n"
bt 6
continue
end
continue
GDB
# the batched tensor calls exist only in newer builds, a missing symbol would stop the command file
if nm -D --defined-only /opt/llamacpp/llama-cpp-mine-$b/build3/bin/libggml-base.so | grep -q ggml_backend_tensor_get_n; then
  cat > $out/gdb.tmp <<'GDB'
break ggml_backend_tensor_get_n
commands
silent
printf "HIT get_n %lu\n", $r9
bt 9
continue
end
break ggml_backend_tensor_set_n
commands
silent
printf "HIT set_n %lu\n", $r9
bt 9
continue
end
GDB
  sed -i -e '/^set confirm off$/r '$out/gdb.tmp $out/gdb.cmd
fi
# H3_BREAKS: more functions to count by call chain (space separated), e.g. ggml_backend_meta_buffer_set_tensor
for f in ${H3_BREAKS:-}; do
  printf 'break %s\ncommands\nsilent\nprintf "HIT %s 0\\n"\nbt 9\ncontinue\nend\n' $f $f > $out/gdb.tmp
  sed -i -e '/^set confirm off$/r '$out/gdb.tmp $out/gdb.cmd
done
timeout -s INT $secs gdb -p $SRV -batch -nx -x $out/gdb.cmd > $out/gdb.out 2>&1
wait $REQ
kill -TERM -- -$SRV; sleep 10; kill -KILL -- -$SRV 2>/dev/null
python3 - $out/gdb.out <<'PY'
import collections, re, sys
chains = collections.Counter(); tens = collections.Counter()
for blk in open(sys.argv[1], errors='ignore').read().split('HIT ')[1:]:
    head = blk.split('\n', 1)[0].split()
    frames = re.findall(r'^#\d+\s+(?:0x[0-9a-f]+ in )?([^\s(]+)', blk, re.M)
    key = head[0][-28:] + ': ' + ' < '.join(f[-40:] for f in frames[1:8])
    chains[key] += 1; tens[key] += int(head[1])
for k, v in chains.most_common(12):
    print('%4d calls, %6.0f tensors per call  %s' % (v, tens[k] / v, k))
PY
