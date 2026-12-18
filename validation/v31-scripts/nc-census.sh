#!/bin/bash
# nc-census.sh <build> <args file> <out prefix> : decode route census (--moe-census) of a tiered-expert rung on two prompt
# sets that do not include the benchmark prompt: A to build hot sets from, B to score them on. One server per set (the census
# is written when the model is freed), ~4k-token prompts from /root/ppl.txt or plain questions, up to 1,536 tokens each, the
# server's default sampling. Writes <out prefix>-A.txt / -B.txt and v31val/nc-census.out, ends with CENSUS_DONE.
# The args file must select the <device>_TIERED buffer type and must not carry --moe-census. Production must be stopped.
cd /mnt/cache/bench
B=/opt/llamacpp/llama-cpp-mine-$1/build3/bin; args=$2; out=$3
{
for set in A B; do
  rm -f $out-$set.txt
  mapfile -t A < $args
  HIP_VISIBLE_DEVICES=0,1 setsid $B/llama-server "${A[@]}" --moe-census $out-$set.txt --host 127.0.0.1 --port 8093 > v31val/nc-census-$set.log 2>&1 &
  SRV=$!
  until curl -sf -o /dev/null http://127.0.0.1:8093/health; do sleep 3; kill -0 $SRV 2>/dev/null || { echo "server died"; tail -5 v31val/nc-census-$set.log; exit 1; }; done
  python3 - $set <<'PY'
import json, sys, time, urllib.request
s = sys.argv[1]
src = open('/root/ppl.txt', errors='ignore').read()
asks = {
 'A': [('code', src[300000:314000], 'Explain what this code does, then propose three concrete improvements with code.'),
       ('code', src[600000:614000], 'Find the bugs or risky constructs in this code and explain each one.'),
       ('q', '', 'Explain the causes and consequences of the fall of the Western Roman Empire, in depth.'),
       ('q', '', 'Solve step by step: a tank fills in 6 h with pipe A and empties in 9 h with pipe B; with both open and a leak that empties it in 18 h, how long to fill it? Then generalise.'),
       ('q', '', 'Write a 1500-word short story about a lighthouse keeper who receives letters from the future.'),
       ('code', src[900000:914000], 'Rewrite the core of this code in modern, idiomatic style, explaining each change.'),
       ('q', '', 'Design a REST API for a library management system: resources, endpoints, error handling, and an example session.'),
       ('q', '', 'Compare TCP and QUIC in detail: handshake, congestion control, head-of-line blocking, and deployment.')],
 'B': [('code', src[100000:114000], 'Explain what this code does, part by part.'),
       ('code', src[450000:464000], 'Write unit tests for the main functions of this code and explain the coverage.'),
       ('q', '', 'Explain how photosynthesis works, from photons to sugars, for an undergraduate.'),
       ('q', '', 'Prove that there are infinitely many primes, then explain two other proofs and compare them.'),
       ('q', '', 'Write a detailed project plan to migrate a monolith to microservices, with risks and milestones.'),
       ('code', src[750000:764000], 'Refactor this code for readability and performance; show the new code and justify it.'),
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
  echo "$out-$set.txt: $(wc -l < $out-$set.txt 2>/dev/null) lines"
done
echo CENSUS_DONE
} > v31val/nc-census.out 2>&1
