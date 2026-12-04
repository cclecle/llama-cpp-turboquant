#!/bin/bash
# v2-vision-par.sh [build, default v27] : the :M:VISION / :S:VISION rungs = :M / :S (np 2 / 4, unified 262k KV, ub 1024:
# p3-parallel.sh) + the mmproj + mtmd-checkpoints, with the hot set lowered only where card 0 needs it (the mmproj and its
# encoder live there: +1.3 GiB on the 122B, +1.1 on Flash-Next at :XL). Per rung: one round of N concurrent 32k requests
# (par_bench.py), then a 1344x1344 image request; peak VRAM per card sampled every second (rule: >= 1 GB free).
# V2_RUNGS="<model>:<np>:<hot set file name> ...". Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 5
b=${1:-v27}; B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin; H=/opt/llamacpp-config/DUALGPU/hot
declare -A MMPROJ=([q35]=/mnt/gguf/mmproj-Qwen3.5-122B-A10B-BF16.gguf [fn]=/mnt/gguf/mmproj-Qwen3.8-Flash-Next.gguf)
for r in ${V2_RUNGS:-q35:2:Qwen3.5-122B-A10B-38g-census.txt q35:4:Qwen3.5-122B-A10B-37g-census.txt fn:2:Qwen3.8-Flash-Next-32.0g-census.txt fn:4:Qwen3.8-Flash-Next-31.0g-census.txt}; do
  IFS=: read m np hot <<< "$r"
  a=$m-np$np-vision-${hot%-census.txt}.args; a=${a//Qwen3.5-122B-A10B-/}; a=${a//Qwen3.8-Flash-Next-/}
  python3 - $m-np$np-ub1024-unified.args $a ${MMPROJ[$m]} $H/$hot <<'PY'
import sys
src, out, mmproj, hot = sys.argv[1:5]
a = [x for x in open(src).read().split('\n') if x.strip() and x != '--no-mmproj-auto']
a[a.index('--moe-hot-experts') + 1] = hot
a += ['--mmproj', mmproj, '--mtmd-checkpoints']
open(out, 'w').write('\n'.join(a) + '\n')
PY
  tag=$b-v2-$m-np$np-$(basename $hot .txt)
  mapfile -t A < $a
  HIP_VISIBLE_DEVICES=0,1 setsid $B/llama-server "${A[@]}" --host 127.0.0.1 --port 8090 > $tag.log 2>&1 &
  SRV=$!
  ( while kill -0 $SRV 2>/dev/null; do
      echo "$(( $(cat /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used) >> 20 )) $(( $(cat /sys/bus/pci/devices/0000:07:00.0/mem_info_vram_used) >> 20 ))"
      sleep 1; done > $tag.vram ) &
  until curl -sf -o /dev/null http://127.0.0.1:8090/health; do
    kill -0 $SRV 2>/dev/null || { echo "### $r: server died"; grep -E 'out of memory|GGML_ASSERT' $tag.log | grep -v '^#' | head -4; continue 2; }; sleep 2
  done
  echo "### $m :$([ $np = 2 ] && echo M || echo S):VISION (np $np, hot $hot, $a)"
  python3 par_bench.py http://127.0.0.1:8090 $np 1 prompt-32k.txt $tag results-v2.jsonl 2048
  python3 - <<'PY'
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
  kill -TERM -- -$SRV; sleep 10; kill -KILL -- -$SRV 2>/dev/null; sleep 3
  echo "  peak VRAM $(sort -n -k1 $tag.vram | tail -1 | cut -d' ' -f1) / $(sort -n -k2 $tag.vram | tail -1 | cut -d' ' -f2) MiB (of 32624)"
done
echo V2_DONE
