#!/bin/bash
# s1-shq.sh [build, default v27] : the :SHQ rungs (2026-10-12, the user's rule): the source rung with f16 K/V.
# :XL:SHQ(:VISION) keep 1 x 262144 and pay for the f16 KV by moving experts to host RAM (a smaller census hot set);
# :M:SHQ / :S:SHQ(:VISION) halve np and c (262144 -> 131072, f16), nothing else. The args are the measured args of the
# source rung (S1_RUNGS="tag|source args|np|ctx|hot set file|image ..."; np/ctx/hot "-" = unchanged). Per rung one load,
# 2 rounds of np concurrent 32k requests (par_bench.py), then a 1344x1344 image for VISION; peak VRAM per card.
# Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v27}; B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin; H=/opt/llamacpp-config/DUALGPU/hot
for r in $S1_RUNGS; do
  IFS='|' read tag src np ctx hot img <<< "$r"
  a=shq-$tag.args
  python3 - $src $a "$np" "$ctx" "$hot" <<'PY'
import sys
src, out, np, ctx, hot = sys.argv[1:6]
a = [x for x in open(src).read().split('\n') if x.strip()]
a[a.index('--cache-type-k') + 1] = 'f16'; a[a.index('--cache-type-v') + 1] = 'f16'
if np != '-': a[a.index('--parallel') + 1] = np
if ctx != '-': a[a.index('--ctx-size') + 1] = ctx
if hot != '-': a[a.index('--moe-hot-experts') + 1] = '/opt/llamacpp-config/DUALGPU/hot/' + hot
open(out, 'w').write('\n'.join(a) + '\n')
PY
  n=$(grep -A1 -- '--parallel' $a | tail -1)
  T=$b-s1-$tag
  mapfile -t A < $a
  HIP_VISIBLE_DEVICES=0,1 setsid $B/llama-server "${A[@]}" --host 127.0.0.1 --port 8090 > $T.log 2>&1 &
  SRV=$!
  ( while kill -0 $SRV 2>/dev/null; do
      echo "$(( $(cat /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used) >> 20 )) $(( $(cat /sys/bus/pci/devices/0000:07:00.0/mem_info_vram_used) >> 20 ))"
      sleep 1; done > $T.vram ) &
  until curl -sf -o /dev/null http://127.0.0.1:8090/health; do
    kill -0 $SRV 2>/dev/null || { echo "### $tag: server died"; grep -E 'out of memory|GGML_ASSERT|error' $T.log | grep -v '^#' | head -4; continue 2; }; sleep 2
  done
  echo "### $tag (np $n, ctx $(grep -A1 -- '--ctx-size' $a | tail -1), hot $(basename $(grep -A1 -- '--moe-hot-experts' $a | tail -1)))"
  python3 par_bench.py http://127.0.0.1:8090 $n 2 prompt-32k.txt $T results-s1.jsonl 2048
  if [ "$img" = 1 ]; then python3 - <<'PY'
import base64, json, struct, time, urllib.request, zlib
w = h = 1344
raw = b''.join(bytes([0]) + bytes(((x * 7 + y * 13) ^ (x * y)) & 255 for x in range(w * 3)) for y in range(h))
ch = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
png = b'\x89PNG\r\n\x1a\n' + ch(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + ch(b'IDAT', zlib.compress(raw, 6)) + ch(b'IEND', b'')
body = {'max_tokens': 32, 'temperature': 0, 'messages': [{'role': 'user', 'content': [
    {'type': 'text', 'text': 'Describe this image in one sentence.'},
    {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(png).decode()}}]}]}
t0 = time.time()
r = json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8090/v1/chat/completions', json.dumps(body).encode(),
    {'Content-Type': 'application/json'}), timeout=600))
print('  image request: %.1f s, prompt tokens %s' % (time.time() - t0, r.get('usage', {}).get('prompt_tokens')))
PY
  fi
  kill -TERM -- -$SRV; sleep 10; kill -KILL -- -$SRV 2>/dev/null; sleep 3
  echo "  peak VRAM $(sort -n -k1 $T.vram | tail -1 | cut -d' ' -f1) / $(sort -n -k2 $T.vram | tail -1 | cut -d' ' -f2) MiB (of 32624)"
done
echo S1_DONE
