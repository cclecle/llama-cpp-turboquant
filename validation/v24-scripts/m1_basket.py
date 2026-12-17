#!/usr/bin/env python3
# m1_basket.py <url> <label> <out.jsonl> [repeats=2] [max_tokens=768] : the MTP tuning basket (3 code + 3 general
# prompts, a single prompt is not trustworthy for speculative decoding) against a running llama-server, with the
# server's own sampling (the preset's), prompt caching on and a random first word per request (so a repeat is a new
# request). One JSON line per request; prints the pooled decode per category and overall.
import json, random, sys, time, urllib.request

BASKET = [
    ('code', 'Write a Python module that implements an LRU cache with a time-to-live per entry, thread safe, with '
             'get/put/delete/clear, statistics (hits, misses, evictions) and full type hints. Add unit tests with pytest '
             'covering expiry, eviction order and concurrent access.'),
    ('code', 'Here is a C++ function:\n\nstd::vector<int> f(const std::vector<int>& a, int k) {\n  std::vector<int> r;\n'
             '  for (size_t i = 0; i + k <= a.size(); ++i) {\n    int m = a[i];\n    for (int j = 1; j < k; ++j) m = std::max(m, a[i + j]);\n'
             '    r.push_back(m);\n  }\n  return r;\n}\n\nExplain what it computes and its complexity, then rewrite it in O(n) with a '
             'monotonic deque, keeping the same interface, and explain every step of the new version.'),
    ('code', 'Write a bash script that backs up a list of directories to a remote host with rsync over ssh, keeps 7 daily '
             'and 4 weekly snapshots using hard links, logs to syslog, refuses to run twice at the same time, and exits '
             'non-zero with a clear message on any failure. Then write the matching systemd service and timer units.'),
    ('general', 'Write a detailed essay on how the printing press changed science, religion and politics in Europe '
                'between 1450 and 1650, with concrete examples, and end with what it suggests about the internet.'),
    ('general', 'Explain to a curious teenager how a transistor works, how transistors make logic gates, and how logic '
                'gates make a CPU that runs a program. Use analogies but stay accurate.'),
    ('general', 'Compare three ways of heating a house in a cold climate: a heat pump, a gas boiler and a wood pellet '
                'stove. Cover running cost, installation cost, emissions, maintenance and comfort, and give a '
                'recommendation for a 120 m2 house with average insulation.'),
]
WORDS = 'apple river stone cloud maple ember harbor violet copper meadow falcon quartz'.split()

url, label, out = sys.argv[1], sys.argv[2], sys.argv[3]
rep = int(sys.argv[4]) if len(sys.argv) > 4 else 2
max_tokens = int(sys.argv[5]) if len(sys.argv) > 5 else 768
agg = {}
with open(out, 'a') as f:
    for r in range(rep):
        for cat, prompt in BASKET:
            req = {'messages': [{'role': 'user', 'content': '%s. %s' % (random.choice(WORDS).capitalize(), prompt)}],
                   'max_tokens': max_tokens, 'cache_prompt': True}
            t0 = time.time()
            d = json.load(urllib.request.urlopen(urllib.request.Request(url + '/v1/chat/completions',
                json.dumps(req).encode(), {'Content-Type': 'application/json'}), timeout=1800))
            t = d['timings']
            f.write(json.dumps({'label': label, 'cat': cat, 'timings': t, 'wall_s': time.time() - t0}) + '\n')
            for k in (cat, 'all'):
                a = agg.setdefault(k, [0, 0.0, 0])
                a[0] += t['predicted_n']; a[1] += t['predicted_ms']; a[2] += t['predicted_n'] - t.get('draft_n_accepted', 0)
print('%-24s' % label + '  '.join('%s %.2f t/s %.2f tok/step' % (k, 1000 * n / ms, n / max(steps, 1))
                                  for k, (n, ms, steps) in sorted(agg.items())), flush=True)
