#!/usr/bin/env python3
# test_apply_pending_stop.py - the STOP / RESUME path of apply_pending.py against a fake tool (no GPU, no systemd):
#   python3 test_apply_pending_stop.py
# A stopped run ends the job "stopped" with the rungs it did not do; RESUME (scope job:<id>) runs exactly those, with the
# settings of the run it continues; a job that was not stopped cannot be resumed; a stop that comes before the tool
# started runs nothing; SIGTERM reaches the tool (POSIX only).
import json, os, shutil, signal, subprocess, sys, tempfile, textwrap, threading, types, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if 'fcntl' not in sys.modules:
    try:
        import fcntl  # noqa: F401
    except ImportError:           # Windows: apply_pending.py only needs it in main()
        sys.modules['fcntl'] = types.ModuleType('fcntl')
import apply_pending as ap  # noqa: E402

INI = '[a:S]\nmodel = /x/a.gguf\nc = 4096\n\n[b:S]\nmodel = /x/b.gguf\nc = 4096\n\n[c:S]\nmodel = /x/c.gguf\nc = 4096\n'

FAKE_TOOL = '''
import json, os, signal, sys, time
args = sys.argv[1:]
rungs = [a for a in args if '/' in a and not a.startswith('/') and ':' in a]
open(os.environ['FAKE_TOOL_LOG'], 'w').write(json.dumps(args))
mode = os.environ.get('FAKE_TOOL_MODE', 'stop-after-one')
if mode == 'wait-for-term':
    def term(*_):
        print('stopped: 1 of %d rung(s) done' % len(rungs), flush=True)
        print('remaining: ' + ' '.join(rungs[1:]), flush=True)
        sys.exit(3)
    signal.signal(signal.SIGTERM, term)
    print('benchmarking', rungs[0], flush=True)
    time.sleep(30)
    sys.exit(0)
if mode == 'done':
    print('%d rung(s) benchmarked, 0 failed' % len(rungs))
    sys.exit(0)
print('1 rung(s) benchmarked, 0 failed')
print('stopped: 1 of %d rung(s) done, %d not done' % (len(rungs), len(rungs) - 1))
print('remaining: ' + ' '.join(rungs[1:]))
sys.exit(3)
'''


class StopResumeTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.config = os.path.join(self.dir, 'config')
        self.store = os.path.join(self.dir, 'store')
        self.tools = os.path.join(self.dir, 'tools')
        for d in (os.path.join(self.config, 'SINGLEGPU'), os.path.join(self.config, 'DUALGPU'), self.store, self.tools):
            os.makedirs(d)
        open(os.path.join(self.config, 'SINGLEGPU', 'm.ini'), 'w', newline='\n').write(INI)
        subprocess.run(['git', 'init', '-q', self.config], check=True)
        subprocess.run(['git', '-C', self.config, '-c', 'user.email=t@t', '-c', 'user.name=t', 'add', '-A'], check=True)
        subprocess.run(['git', '-C', self.config, '-c', 'user.email=t@t', '-c', 'user.name=t', 'commit', '-qm', 'init'],
                       check=True)
        for tool in ('bench_run.py', 'vram_measure.py'):
            open(os.path.join(self.tools, tool), 'w').write(textwrap.dedent(FAKE_TOOL))
        self.log = os.path.join(self.dir, 'tool.log')
        os.environ['FAKE_TOOL_LOG'] = self.log
        os.environ.pop('FAKE_TOOL_MODE', None)
        self._here, ap.HERE = ap.HERE, self.tools
        ap._stop.update(requested=False, child=None)
        json.dump({'pct': 50, 'image': True, 'parallel': True, 'slots': 0, 'gen': 2048},
                  open(os.path.join(self.store, 'settings.json'), 'w'))

    def tearDown(self):
        ap.HERE = self._here
        ap._stop.update(requested=False, child=None)
        shutil.rmtree(self.dir, ignore_errors=True)

    def args(self):
        return types.SimpleNamespace(config=self.config, store=self.store, no_measure=False)

    def run_job(self, jid, scope):
        mode, rest = scope.split(':', 1)
        job = ap.Job(self.store, jid, scope)
        rc = ap.measure_scope(self.args(), job, mode, rest)
        return rc, json.load(open(os.path.join(self.store, 'jobs', f'{jid}.json')))

    def tool_args(self):
        return json.load(open(self.log))

    def test_a_stopped_run_records_what_is_left(self):
        rc, job = self.run_job('a' * 16, 'bench:all')
        self.assertEqual(rc, 0)
        self.assertEqual(job['state'], 'stopped')
        self.assertEqual(job['remaining'], ['SINGLEGPU/b:S', 'SINGLEGPU/c:S'])
        self.assertEqual(job['resume_mode'], 'bench')
        self.assertEqual(job['settings']['pct'], 50)
        self.assertIn('stopped: 1 of 3 rung(s) benchmarked, 2 left', job['message'])

    def test_resume_runs_exactly_the_rest_with_the_old_settings(self):
        self.run_job('a' * 16, 'bench:all')
        # the page settings changed since: RESUME must keep the run's own
        json.dump({'pct': 10, 'image': False, 'parallel': False, 'slots': 0, 'gen': 256},
                  open(os.path.join(self.store, 'settings.json'), 'w'))
        os.environ['FAKE_TOOL_MODE'] = 'done'
        rc, job = self.run_job('b' * 16, 'bench:job:' + 'a' * 16)
        self.assertEqual((rc, job['state']), (0, 'done'))
        args = self.tool_args()
        self.assertEqual([x for x in args if x.startswith('SINGLEGPU/')], ['SINGLEGPU/b:S', 'SINGLEGPU/c:S'])
        self.assertEqual(args[args.index('--pct') + 1], '50')
        self.assertEqual(args[args.index('--gen') + 1], '2048')
        self.assertEqual(job['resume_of'], 'a' * 16)

    def test_a_job_that_was_not_stopped_cannot_be_resumed(self):
        os.environ['FAKE_TOOL_MODE'] = 'done'
        self.run_job('a' * 16, 'bench:all')
        rc, job = self.run_job('b' * 16, 'bench:job:' + 'a' * 16)
        self.assertEqual((rc, job['state']), (1, 'failed'))
        self.assertIn('not a stopped job', job['message'])

    def test_a_rung_gone_from_the_presets_is_dropped_from_the_resume(self):
        self.run_job('a' * 16, 'bench:all')
        ini = os.path.join(self.config, 'SINGLEGPU', 'm.ini')
        open(ini, 'w', newline='\n').write(INI.replace('[c:S]', '[d:S]'))
        os.environ['FAKE_TOOL_MODE'] = 'done'
        self.run_job('b' * 16, 'bench:job:' + 'a' * 16)
        self.assertEqual([x for x in self.tool_args() if x.startswith('SINGLEGPU/')], ['SINGLEGPU/b:S'])

    def test_a_stop_before_the_tool_starts_runs_nothing(self):
        ap._stop['requested'] = True
        rc, job = self.run_job('a' * 16, 'update:all')
        self.assertEqual(job['state'], 'stopped')
        self.assertEqual(job['remaining'], ['SINGLEGPU/a:S', 'SINGLEGPU/b:S', 'SINGLEGPU/c:S'])
        self.assertFalse(os.path.exists(self.log))

    @unittest.skipIf(sys.platform == 'win32', 'SIGTERM to a child terminates it outright on Windows')
    def test_sigterm_reaches_the_tool(self):
        os.environ['FAKE_TOOL_MODE'] = 'wait-for-term'
        threading.Timer(1.0, ap.request_stop).start()
        rc, job = self.run_job('a' * 16, 'bench:all')
        self.assertEqual(job['state'], 'stopped')
        self.assertEqual(job['remaining'], ['SINGLEGPU/b:S', 'SINGLEGPU/c:S'])


if __name__ == '__main__':
    unittest.main()
