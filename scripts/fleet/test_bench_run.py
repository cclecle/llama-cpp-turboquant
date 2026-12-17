#!/usr/bin/env python3
# test_bench_run.py - bench_run.py against two fake router services (no GPU, no systemd, a scratch config dir):
#   python3 test_bench_run.py
# Checks the prompt size (pct % of c / np), one request per slot when parallel, one otherwise, the image only on vision
# rungs, distinct prompts per request, the header written above the rung next to its "; @vram" line, rewritten in place
# (never duplicated) by a second run, the VRAM line ("via=bench") written next to it, the embedding rung skipped, a failing
# request written as FAILED (VRAM line too), --slots capping
# the requests at once, gen = the tokens really generated.
import http.server, io, json, os, re, shutil, signal, sys, tempfile, threading, time, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_run  # noqa: E402
import vram_measure as vm  # noqa: E402

CHARS_PER_TOKEN = 3.0
IMAGE_TOKENS = 300


class Router(http.server.BaseHTTPRequestHandler):
    models = {}       # name -> {'args': [...], 'loaded': bool}
    requests = []     # (name, prompt chars, has image, max_tokens)
    fail = set()
    short = {}       # model -> tokens it generates before stopping (default: the cap asked for)
    delay = {}       # model -> seconds a benchmark request (max_tokens > 1) takes to answer
    lock = threading.Lock()

    def log_message(self, *a):
        pass

    def reply(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        with self.lock:
            data = [{'id': n, 'status': {'value': 'loaded' if m['loaded'] else 'unloaded', 'args': m['args']}}
                    for n, m in self.models.items()]
        self.reply(200, {'data': data})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path in ('/models/load', '/models/unload'):
            with self.lock:
                self.models[body['model']]['loaded'] = self.path.endswith('/load')
            return self.reply(200, {'success': True})
        content = body['messages'][0]['content']
        parts = content if isinstance(content, list) else [{'type': 'text', 'text': content}]
        text = ''.join(p.get('text', '') for p in parts)
        image = any(p['type'] == 'image_url' for p in parts)
        with self.lock:
            self.requests.append((body['model'], len(text), image, body['max_tokens'], text[:200]))
        if body['model'] in self.fail and body['max_tokens'] > 1:
            return self.reply(500, {'error': 'boom'})
        if body['max_tokens'] > 1 and body['model'] in self.delay:
            time.sleep(self.delay[body['model']])
        n = int(len(text) / CHARS_PER_TOKEN) + (IMAGE_TOKENS if image else 0)
        gen = min(body['max_tokens'], self.short.get(body['model'], body['max_tokens']))
        self.reply(200, {'usage': {'prompt_tokens': n, 'completion_tokens': gen},
                         'timings': {'prompt_n': n, 'prompt_ms': n / 2.0, 'predicted_n': gen, 'predicted_ms': gen * 20.0}})


def serve(models):
    """A fake router of its own (own model states, shared request log)."""
    handler = type('Handler', (Router,), {'models': models})
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    srv.models = models
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def fresh_models():
    return {
        'chat:S': {'args': ['--ctx-size', '40000', '--parallel', '2', '--ubatch-size', '512'], 'loaded': False},
        'vis:S': {'args': ['--ctx-size', '20000', '--parallel', '1', '--mmproj', '/x/p.gguf'], 'loaded': False},
        'emb:S': {'args': ['--ctx-size', '2048', '--embeddings', '--pooling', 'mean'], 'loaded': False},
    }


INI = '''[*]
c = 1000
np = 1

; a comment
; @vram 2026-10-14 10:00 old load=1 peak=2 free=3
[chat:S]
model = /x/a.gguf
c = 40000
np = 2

[vis:S]
model = /x/b.gguf
c = 20000
np = 1
mmproj = /x/p.gguf

[emb:S]
model = /x/e.gguf
c = 2048
'''


class BenchTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.dir, 'SINGLEGPU'))
        open(os.path.join(self.dir, 'SINGLEGPU', 'm.ini'), 'w', newline='\n').write(INI)
        open(os.path.join(self.dir, 'SINGLEGPU', 'main.ini'), 'w', newline='\n').write('[*]\nc = 1000\nnp = 1\ninclude = m.ini\n')
        self.servers = [serve(fresh_models()), serve(fresh_models())]
        Router.requests.clear()
        Router.fail.clear()
        Router.short.clear()
        Router.delay.clear()
        vm.STOP.clear()
        by_port = {srv.server_address[1]: srv for srv in self.servers}
        vm.SERVICES = {'SINGLEGPU': [('u0', self.servers[0].server_address[1], [0]),
                                     ('u1', self.servers[1].server_address[1], [1])], 'DUALGPU': []}
        vm.unload_all = lambda port, cards: [m.update(loaded=False) for m in by_port[port].models.values()] or True
        vm.set_units = lambda want: None
        vm.restore_units = lambda before: None
        vm.active = lambda unit: False
        vm.take_job_lock = lambda: None
        vm.build_of = lambda unit: 'fake-build'
        vm.LOAD_TIMEOUT = 20
        bench_run.SETTLE = 0
        # VRAM sources: 1000 / 1200 MiB at load, 5000 more once a request has come in; no journal
        vm.vram_used = lambda card: 1000 + 200 * card + (5000 if Router.requests else 0)
        vm.cards_info = lambda: {0: (None, 32000), 1: (None, 32000)}
        vm.memory_map = lambda unit, since, port, load: {'gpu_w': 900, 'kv': 100}

    def tearDown(self):
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        vm.STOP.clear()
        for s in self.servers:
            s.shutdown()
        shutil.rmtree(self.dir, ignore_errors=True)

    def run_bench(self, *extra):
        sys.argv = ['bench_run.py', '--config', self.dir, *extra, 'chat:S', 'vis:S', 'emb:S']
        bench_run.main()
        return open(os.path.join(self.dir, 'SINGLEGPU', 'm.ini')).read()

    def header(self, ini, name):
        lines = ini.split('\n')
        i = lines.index(f'[{name}]')
        out = []
        while lines[i - 1].startswith('; @'):
            i -= 1
            out.insert(0, lines[i])
        return out

    def test_parallel_with_image(self):
        ini = self.run_bench('--pct', '25')
        chat = self.header(ini, 'chat:S')
        self.assertEqual([l.split()[1] for l in chat], ['@vram', '@bench'], chat)
        b = dict(kv.split('=') for kv in chat[1].split()[4:] if '=' in kv)
        self.assertEqual((b['pct'], b['par'], b['img'], b['gen']), ('25', '2', '0', '256'))
        # 25% of 40000 / 2 = 5000 tokens per request, within a few %
        self.assertAlmostEqual(int(b['ptok']), 5000, delta=150)
        self.assertEqual(float(b['tg']), 50.0)           # 256 tokens in 5120 ms
        self.assertEqual(float(b['tgsum']), 100.0)
        self.assertEqual(int(b['pp']), 4000)             # 2 requests x 2000 t/s
        big = [r for r in Router.requests if r[0] == 'chat:S' and r[3] == 256]
        self.assertEqual(len(big), 2)
        self.assertNotEqual(big[0][4], big[1][4])        # distinct prompts
        vis = self.header(ini, 'vis:S')
        self.assertEqual([l.split()[1] for l in vis], ['@vram', '@bench'])
        v = dict(kv.split('=') for kv in vis[-1].split()[4:] if '=' in kv)
        self.assertEqual((v['img'], v['par']), ('1', '1'))
        self.assertAlmostEqual(int(v['ptok']), 5000, delta=150)     # the image's tokens are part of the 25%
        self.assertTrue(all(r[2] for r in Router.requests if r[0] == 'vis:S'))
        self.assertFalse(any(r[2] for r in Router.requests if r[0] == 'chat:S'))
        self.assertEqual(self.header(ini, 'emb:S'), [])            # skipped: no header
        self.assertFalse([r for r in Router.requests if r[0] == 'emb:S'])
        self.assertIn('; a comment', ini)

    def test_single_request_no_image_and_rewrite_in_place(self):
        self.run_bench('--pct', '10')
        Router.requests.clear()
        ini = self.run_bench('--pct', '50', '--parallel', '0', '--image', '0')
        self.assertEqual(ini.count('; @bench'), 2)                 # chat:S and vis:S, once each
        self.assertEqual(ini.count('; @vram'), 2)                  # chat:S (the old probe line replaced) and vis:S
        chat = self.header(ini, 'chat:S')
        self.assertEqual([l.split()[1] for l in chat], ['@vram', '@bench'])
        b = dict(kv.split('=') for kv in chat[1].split()[4:] if '=' in kv)
        self.assertEqual((b['pct'], b['par']), ('50', '1'))
        self.assertAlmostEqual(int(b['ptok']), 10000, delta=300)
        v = dict(kv.split('=') for kv in self.header(ini, 'vis:S')[-1].split()[4:] if '=' in kv)
        self.assertEqual(v['img'], '0')
        self.assertTrue(Router.requests)
        self.assertFalse(any(r[2] for r in Router.requests))

    def test_slots_cap_and_generated_tokens(self):
        Router.short['chat:S'] = 100                  # stops after 100 tokens
        ini = self.run_bench('--slots', '1')
        b = dict(kv.split('=') for kv in self.header(ini, 'chat:S')[-1].split()[4:] if '=' in kv)
        self.assertEqual((b['par'], b['gen']), ('1', '100'))
        self.assertAlmostEqual(int(b['ptok']), 5000, delta=150)     # 25% of ONE slot's context (40000 / 2), whatever --slots says
        self.assertEqual(len([r for r in Router.requests if r[0] == 'chat:S' and r[3] == 256]), 1)
        Router.requests.clear()
        ini = self.run_bench('--slots', '8')          # more than the rung has: its own 2 slots
        b = dict(kv.split('=') for kv in self.header(ini, 'chat:S')[-1].split()[4:] if '=' in kv)
        self.assertEqual((b['par'], b['gen']), ('2', '100'))

    def test_generation_length(self):
        ini = self.run_bench('--gen', '1024')
        self.assertEqual({r[3] for r in Router.requests if r[0] == 'chat:S'}, {1, 1024})   # calibration (1), then 1024
        b = dict(kv.split('=') for kv in self.header(ini, 'chat:S')[-1].split()[4:] if '=' in kv)
        self.assertEqual(b['gen'], '1024')
        Router.requests.clear()
        ini = self.run_bench('--gen', '16384')       # leaves ~3.5k of the 20k slot for the prompt: it is cut to fit
        b = dict(kv.split('=') for kv in self.header(ini, 'chat:S')[-1].split()[4:] if '=' in kv)
        self.assertEqual(b['gen'], '16384')
        self.assertLess(int(b['ptok']) + 16384, 20000)

    def test_vram_line_is_written_too(self):
        ini = self.run_bench()
        chat = self.header(ini, 'chat:S')
        self.assertEqual([l.split()[1] for l in chat], ['@vram', '@bench'])
        self.assertRegex(chat[0], r'^; @vram \S+ \S+ fake-build load=1000 peak=\d+ free=\d+ via=bench mem gpu_w=900 kv=100$')
        self.assertEqual(int(chat[0].split('peak=')[1].split()[0]), 6000)   # sampled DURING the benchmark, not at load
        self.assertEqual(self.header(ini, 'emb:S'), [])                    # the embedding rung: no line at all
        vis = self.header(ini, 'vis:S')
        self.assertEqual([l.split()[1] for l in vis], ['@vram', '@bench'])  # a rung with no line before gets one

    def test_vram_line_is_replaced_not_duplicated(self):
        self.run_bench()
        ini = self.run_bench()
        self.assertEqual(ini.count('; @vram'), 2)                          # chat:S and vis:S, once each
        self.assertNotIn('2026-10-14 10:00 old', ini)                      # the old probe line was replaced

    def test_failure_is_written(self):
        Router.fail.add('chat:S')
        ini = self.run_bench()
        self.assertRegex(self.header(ini, 'chat:S')[-1], r'@bench .* pct=25 par=\? FAILED .*HTTP 500')
        self.assertRegex(self.header(ini, 'chat:S')[0], r'@vram .* FAILED .*HTTP 500')    # the instance failed a request
        self.assertNotIn('FAILED', self.header(ini, 'vis:S')[0])
        self.assertNotIn('FAILED', self.header(ini, 'vis:S')[-1])

    def test_stop_keeps_the_finished_rungs_and_lists_the_rest(self):
        # chat:S and emb:S (skipped) finish on u0 while vis:S is still answering on u1 when STOP arrives
        Router.delay['vis:S'] = 3
        threading.Timer(1.5, vm.request_stop).start()
        out = io.StringIO()
        real, sys.stdout = sys.stdout, out
        try:
            with self.assertRaises(SystemExit) as stopped:
                self.run_bench()
        finally:
            sys.stdout = real
        self.assertEqual(stopped.exception.code, vm.STOPPED)
        ini = open(os.path.join(self.dir, 'SINGLEGPU', 'm.ini')).read()
        self.assertEqual([l.split()[1] for l in self.header(ini, 'chat:S')], ['@vram', '@bench'])   # kept
        self.assertEqual(self.header(ini, 'vis:S'), [])                       # abandoned: nothing written
        self.assertIn('remaining: SINGLEGPU/vis:S\n', out.getvalue())          # the skipped embedding counts as done
        self.assertIn('stopped: 2 of 3 rung(s) done, 1 not done', out.getvalue())
        self.assertFalse(any(m['loaded'] for srv in self.servers for m in srv.models.values()))   # unloaded

    def test_stop_before_a_group_starts_runs_nothing_more(self):
        vm.STOP.set()
        out = io.StringIO()
        real, sys.stdout = sys.stdout, out
        try:
            with self.assertRaises(SystemExit) as stopped:
                self.run_bench()
        finally:
            sys.stdout = real
        self.assertEqual(stopped.exception.code, vm.STOPPED)
        self.assertEqual(Router.requests, [])
        self.assertIn('remaining: SINGLEGPU/chat:S SINGLEGPU/vis:S SINGLEGPU/emb:S\n', out.getvalue())


if __name__ == '__main__':
    unittest.main()
