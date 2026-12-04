#!/bin/bash
# f3-census.sh [args file, default f1-h30.6s48.args] [build, default v24dev] [budget GiB, default 30.6] : decode route
# census of Qwen3.8-Flash-Next (GGML_CUDA_MOE_CENSUS) on the two prompt sets of v20's s10-census.sh (the 122B's), neither
# the benchmark prompt: set A to build hot sets from, set B to score them on. The shipped :XL (48 cache slots), the
# preset's sampling, up to 1,536 tokens each. Then moe_hotset.py at the rung's budget: from census A (uniform, greedy)
# and from R9V's catalog (today's hot sets), each scored on census B. Stops production, leaves it stopped.
cd /mnt/gguf/r9v/bench
A_FILE=${1:-f1-h30.6s48.args}; b=${2:-v24dev}; G=${3:-30.6}
B=/opt/llamacpp/llama-cpp-mine-$b/build3/bin
T=/opt/llamacpp/llama-cpp-mine-$b
systemctl stop llamacpp-0 llamacpp-1 llamacpp-both; sleep 3
for set in A B; do
  rm -f census-fn-$set.txt
  mapfile -t A < $A_FILE
  GGML_CUDA_MOE_CENSUS=$PWD/census-fn-$set.txt HIP_VISIBLE_DEVICES=0,1 setsid \
    $B/llama-server "${A[@]}" --host 127.0.0.1 --port 8093 > census-fn-$set.log 2>&1 &
  SRV=$!
  until curl -sf -o /dev/null http://127.0.0.1:8093/health; do sleep 3; kill -0 $SRV 2>/dev/null || { echo "server died"; tail census-fn-$set.log; exit 1; }; done
  python3 - $set <<'PY'
import json, sys, time, urllib.request
s = sys.argv[1]
cpp = open('/root/ppl.txt', errors='ignore').read()
py = open('q35-corpus-heldout.txt', errors='ignore').read()
asks = {
 'A': [('code', cpp[300000:314000], 'Explain what this C++ code does, then propose three concrete improvements with code.'),
       ('code', cpp[600000:614000], 'Find the bugs or risky constructs in this code and explain each one.'),
       ('q', '', 'Explain the causes and consequences of the fall of the Western Roman Empire, in depth.'),
       ('q', '', 'Solve step by step: a tank fills in 6 h with pipe A and empties in 9 h with pipe B; with both open and a leak that empties it in 18 h, how long to fill it? Then generalise.'),
       ('q', '', 'Write a 1500-word short story about a lighthouse keeper who receives letters from the future.'),
       ('code', cpp[900000:914000], 'Rewrite the core of this code in modern, idiomatic C++20, explaining each change.'),
       ('q', '', 'Design a REST API for a library management system: resources, endpoints, error handling, and an example session.'),
       ('q', '', 'Compare TCP and QUIC in detail: handshake, congestion control, head-of-line blocking, and deployment.')],
 'B': [('code', py[100000:114000], 'Explain what this Python code does, module by module.'),
       ('code', py[500000:514000], 'Write unit tests (pytest) for the main functions of this code and explain the coverage.'),
       ('q', '', 'Explain how photosynthesis works, from photons to sugars, for an undergraduate.'),
       ('q', '', 'Prove that there are infinitely many primes, then explain two other proofs and compare them.'),
       ('q', '', 'Write a detailed project plan to migrate a monolith to microservices, with risks and milestones.'),
       ('code', py[900000:914000], 'Refactor this code for readability and performance; show the new code and justify it.'),
       ('q', '', 'Discuss the economic effects of the printing press in early modern Europe.'),
       ('q', '', 'Explain the transformer architecture and how mixture-of-experts layers change it.')],
}[s]
for kind, ctx, q in asks:
    content = (ctx + '\n\n' + q) if ctx else q
    b = {'messages': [{'role': 'user', 'content': content}], 'max_tokens': 1536, 'cache_prompt': True}
    t0 = time.time()
    try:
        j = json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8093/v1/chat/completions',
            data=json.dumps(b).encode(), headers={'Content-Type': 'application/json'}), timeout=3600))
        t = j['timings']
        print('%s %-4s prompt %5d gen %4d  %.1f t/s  (%.0f s)' % (s, kind, t['prompt_n'], t['predicted_n'], t['predicted_per_second'], time.time() - t0), flush=True)
    except Exception as e:
        print(s, kind, 'FAIL', e, flush=True)
PY
  kill -TERM -- -$SRV; for i in $(seq 1 60); do kill -0 $SRV 2>/dev/null || break; sleep 2; done; kill -KILL -- -$SRV 2>/dev/null
  echo "census-fn-$set.txt: $(wc -l < census-fn-$set.txt 2>/dev/null) lines"
done
M=/mnt/gguf/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf
CAT=/mnt/gguf/r9v/src/packages/placements/qwen38-flash-next/ud-iq4-xs/dual-r9700/wmma-prefill-r2/qualified-128k-r9/catalog.json
for src in census-fn-A.txt $CAT; do
  for pol in uniform greedy; do
    tag=$( [ $src = $CAT ] && echo catalog || echo censusA )
    /root/venv/bin/python3 $T/scripts/fleet/moe_hotset.py --model $M --counts $src --eval census-fn-B.txt --budget-gib $G --policy $pol       -o hot-fn-${G}g-$pol-$tag.txt 2>/dev/null | sed 's#^.*: hot#hot#; s#^#'"$tag $pol: "'#'
  done
done
echo F3_DONE
