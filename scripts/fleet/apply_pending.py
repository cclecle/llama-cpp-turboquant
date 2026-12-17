#!/usr/bin/env python3
# apply_pending.py [--config DIR] [--store DIR] [--no-measure] <scope> <job id>
# The APPLY buttons of profiles.php: applies pending value edits (edits.json) to the preset .ini files, then measures the
# rungs it changed with vram_measure.py exactly like a manual run, and leaves a status file profiles.php polls.
#   scope = rung:GROUP/name        one rung (the APPLY of a row)
#           file:GROUP/file.ini    every rung of that file that has a pending edit (APPLY ALL of a file)
#           all                    every rung that has a pending edit (the global APPLY ALL)
#           update:file:GROUP/file.ini | update:all   UPDATE ALL: no edit is applied (pending edits stay pending), every
#                                  rung of the file / of all files is measured again to refresh its measurement
#           bench:rung:GROUP/name | bench:file:GROUP/file.ini | bench:all   BENCH: no edit is applied, the rung / every
#                                  rung of the file / of all files is benchmarked (bench_run.py: pp / tg speed) with the
#                                  global settings of <store>/settings.json (prompt % of the slot, image, parallel)
#           bench:job:<id> | update:job:<id>   RESUME: the rungs a STOPPED job did not do, benchmarked with the settings
#                                  that job used / measured again
# STOP (the STOP button: profiles-apply stop <id> sends SIGTERM to this process): the tool running (vram_measure.py /
# bench_run.py) is told to stop - the rung(s) in progress are abandoned, the finished ones committed, the GPU units put
# back - and the job ends "stopped" with "remaining" = the rungs not done, which RESUME runs later.
# Runs as root (started by /usr/local/sbin/profiles-apply through sudo + systemd-run), so it trusts nothing the web
# page sent: the scope, the keys and the values are validated again here.
#
# Steps (each logged to <store>/jobs/<job id>.json):
#   1. take the job lock (<store>/job.lock; vram_measure.py takes it too) - one job at a time - and refuse when a
#      measurement run (vram_measure.py / rung_fit.py) or production (llamacpp-ha) is active;
#   2. git: commit whatever is uncommitted in the config repo first ("commit before applying");
#   3. edit, rung by rung: ONLY the edited keys of that rung's section change; every line outside the section is checked
#      to be byte-identical before the file is replaced; the new file is written beside it and renamed over it (atomic).
#      A rung whose edit is refused (nothing to change, a value not allowed, ...) is SKIPPED, with the reason, and its
#      edit stays pending; the other rungs are applied;
#   4. git: one commit of the files changed;
#   5. measure all the applied rungs in ONE vram_measure.py call (it runs SINGLEGPU rungs two at a time, one per card,
#      then DUALGPU rungs one at a time; --commit); a rung that does not load stays as typed, FAILED;
#   6. the applied edits are removed from edits.json (each only if it is still the one that was applied), logged in
#      edits.log and archived in <store>/applied-edits-web.jsonl.
import argparse, fcntl, glob, json, os, re, signal, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ini_edit import IniFile, Preset  # noqa: E402

# the same keys and patterns as EDITABLE / validEditValue() in profiles_lib.php
EDITABLE = {
    'model': 'text', 'np': 'num', 'kv-unified': ('', '0', '1'), 'c': 'num', 'n-cpu-kv-cells': 'num',
    'spec-draft-cpu-kv-cells': ('', 'on'), 'b': 'num', 'ub': 'num', 'temp': 'decimal', 'spec-type': 'text',
}
BUSY = 75
SCOPE = re.compile(r'((update|bench):)?(file:(SINGLEGPU|DUALGPU)/[A-Za-z0-9._-]+\.ini|all)|(bench:)?rung:(SINGLEGPU|DUALGPU)/[A-Za-z0-9._:-]+'
                   r'|(update|bench):job:[0-9a-f]{16}')
STOPPED = 3              # the exit status of vram_measure.py / bench_run.py when they were stopped
_stop = {'requested': False, 'child': None}


def request_stop(signum=None, frame=None):
    """SIGTERM (the STOP button): pass it on to the tool running, if any; the job checks the flag between steps."""
    _stop['requested'] = True
    child = _stop['child']
    if child is not None and child.poll() is None:
        child.send_signal(signal.SIGTERM)
SETTINGS_DEFAULT = {'pct': 25, 'image': True, 'parallel': True, 'slots': 0, 'gen': 256}
GENS = (256, 512, 1024, 2048, 4096, 8192, 16384)


def valid(key, value):
    kind = EDITABLE.get(key)
    if kind is None or len(value) > 400 or re.search(r'[\r\n]', value):
        return False
    if kind == 'num':
        return re.fullmatch(r'\d*', value) is not None
    if kind == 'decimal':
        return re.fullmatch(r'(\d+(\.\d+)?)?', value) is not None
    if isinstance(kind, tuple):
        return value in kind
    return True


class Job:
    def __init__(self, store, jid, scope):
        self.path = os.path.join(store, 'jobs', f'{jid}.json')
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.d = {'id': jid, 'rung': scope, 'state': 'running', 'step': 'starting', 'log': [],
                  'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'finished': None, 'message': ''}
        self.write()

    def write(self):
        self.d['log'] = self.d['log'][-40:]
        tmp = self.path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.d, f)
        os.chmod(tmp, 0o644)
        os.replace(tmp, self.path)

    def step(self, name, line=''):
        self.d['step'] = name
        if line:
            self.d['log'].append(line)
        self.write()

    def end(self, state, message):
        self.d.update(state=state, message=message, finished=time.strftime('%Y-%m-%d %H:%M:%S'))
        self.write()

    def stopped(self, mode, total, remaining, done_word):
        """The job was stopped: what RESUME needs (the rungs not done, the mode, the settings already in the status)."""
        self.d.update(resume_mode=mode, remaining=remaining)
        self.end('stopped', f'stopped: {total - len(remaining)} of {total} rung(s) {done_word}, {len(remaining)} left '
                            f'(RESUME runs them)')


def run_tool(a, job, tool, extra, rungs):
    """Run vram_measure.py / bench_run.py on the rungs, its output into the job log.
    -> (exit status, last line, failed count, remaining rungs or None when the run was not stopped)."""
    if _stop['requested']:
        return STOPPED, 'stopped before the run started', 0, list(rungs)
    env = dict(os.environ, PROFILES_JOB_LOCK_HELD='1')
    proc = subprocess.Popen([sys.executable, os.path.join(HERE, tool), '--config', a.config, '--commit', *extra, *rungs],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    _stop['child'] = proc
    if _stop['requested']:              # the stop came while the tool was starting
        proc.send_signal(signal.SIGTERM)
    last, failed, left = '', 0, None
    try:
        for line in proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            last = line
            job.step('stopping' if _stop['requested'] else 'measuring', line[:200])
            m = re.match(r'^\d+ rung\(s\) (measured|benchmarked), (\d+) failed', line)
            failed = int(m.group(2)) if m else failed
            if line.startswith('remaining:'):
                left = line[len('remaining:'):].split()
        rc = proc.wait()
    finally:
        _stop['child'] = None
    if rc == STOPPED and left is None:
        left = list(rungs)
    return rc, last, failed, left if rc == STOPPED else None


def resume_rungs(a, jid):
    """The rungs a stopped job left (those still in the presets) and that job's status."""
    old = {}
    try:
        with open(os.path.join(a.store, 'jobs', f'{jid}.json')) as f:
            old = json.load(f)
    except (OSError, ValueError):
        pass
    if old.get('state') != 'stopped' or not isinstance(old.get('remaining'), list):
        raise ValueError(f'job {jid} is not a stopped job with rungs left')
    present = set(rungs_in_scope(a.config, 'all'))
    return [r for r in old['remaining'] if isinstance(r, str) and r in present], old


def git(config, *args):
    return subprocess.run(['git', '-C', config, *args], capture_output=True, text=True, check=True).stdout


def _body_range(lines, name):
    tmp = IniFile.__new__(IniFile)
    tmp.lines = lines
    return tmp.body(name)


def edit_atomically(config, rung, values):
    """Set the edited keys in the rung's section and replace the file atomically. Returns (path, [(key, old, new)])."""
    group, name = rung.split('/', 1)
    p = Preset(config)
    ini = p.file_of(group, name)
    old_lines = list(ini.lines)
    old_vals = ini.values(name)
    changes = []
    for k, v in values.items():
        changes.append((k, old_vals.get(k, ''), v))
        ini.set(name, k, v if v != '' else '-')
    if ini.lines == old_lines:
        raise RuntimeError('the edit changes nothing in the file (that value is inherited from main.ini [*])')
    # nothing outside the section may differ: compare what is before and after its keys
    a0, b0 = _body_range(old_lines, name)
    a1, b1 = _body_range(ini.lines, name)
    if a0 != a1 or old_lines[:a0] != ini.lines[:a1] or old_lines[b0:] != ini.lines[b1:]:
        raise RuntimeError('refused: the edit would change lines outside the rung\'s keys')
    st = os.stat(ini.path)
    tmp = ini.path + f'.tmp-{os.getpid()}'
    with open(tmp, 'w') as f:
        f.write('\n'.join(ini.lines))
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp, st.st_mode)
    os.chown(tmp, st.st_uid, st.st_gid)
    os.replace(tmp, ini.path)
    return ini.path, changes


def header_line(config, rung):
    group, name = rung.split('/', 1)
    ini = Preset(config).file_of(group, name)
    start, h, _ = ini.span(name)
    return next((l for l in ini.lines[start:h] if l.startswith('; @vram')), '')


def in_scope(config, scope, rung):
    """Is this rung (GROUP/name) part of the scope?"""
    if scope == 'all':
        return True
    if scope.startswith('rung:'):
        return scope[5:] == rung
    group, name = rung.split('/', 1)
    return scope[5:] == f'{group}/' + os.path.basename(Preset(config).file_of(group, name).path)


def rungs_in_scope(config, scope):
    """Every GROUP/name of a rung / a file / all files (UPDATE ALL, BENCH), main.ini [*] excluded."""
    if scope.startswith('rung:'):
        return [scope[5:]]
    out = []
    for group in ('SINGLEGPU', 'DUALGPU'):
        for f in sorted(glob.glob(os.path.join(config, group, '*.ini'))):
            if os.path.basename(f) == 'main.ini' or (scope != 'all' and scope[5:] != f'{group}/' + os.path.basename(f)):
                continue
            out += [f'{group}/{n}' for _, n in IniFile(f).headers() if n != '*']
    return out


def settings(store):
    """The bench settings (profiles_settings.php writes them), checked again: {pct 1..90, image, parallel, slots 0..64 (0 = all), gen = one of GENS}."""
    out = dict(SETTINGS_DEFAULT)
    try:
        with open(os.path.join(store, 'settings.json')) as f:
            raw = json.load(f)
        if isinstance(raw.get('pct'), int) and 1 <= raw['pct'] <= 90:
            out['pct'] = raw['pct']
        for k in ('image', 'parallel'):
            if isinstance(raw.get(k), bool):
                out[k] = raw[k]
        if isinstance(raw.get('slots'), int) and not isinstance(raw['slots'], bool) and 0 <= raw['slots'] <= 64:
            out['slots'] = raw['slots']
        if raw.get('gen') in GENS and not isinstance(raw['gen'], bool):
            out['gen'] = raw['gen']
    except (OSError, ValueError, AttributeError):
        pass
    return out


def measure_scope(a, job, mode, scope):
    """UPDATE ALL (mode 'update', vram_measure.py) / BENCH (mode 'bench', bench_run.py): run the tool on every rung of the
    scope (no edit applied), commit the refreshed headers (the tool does). scope "job:<id>" = RESUME of that stopped job."""
    old = None
    if scope.startswith('job:'):
        try:
            rungs, old = resume_rungs(a, scope[4:])
        except ValueError as e:
            job.end('failed', str(e))
            return 1
        job.d['resume_of'] = scope[4:]
        if not rungs:
            job.end('failed', 'nothing left to resume (the rungs it left are not in the presets any more)')
            return 1
    else:
        rungs = rungs_in_scope(a.config, scope)
    if not rungs:
        job.end('failed', 'no rung in this scope')
        return 1
    job.step('git', 'committing what is uncommitted in the config repo')
    if git(a.config, 'status', '--porcelain').strip():
        git(a.config, 'add', '-A')
        git(a.config, 'commit', '-q', '-m', f'snapshot before {"benchmarking" if mode == "bench" else "updating the measurements of"} {scope} (profiles.php)')
    tool, extra, done = 'vram_measure.py', [], 'measured'
    if mode == 'bench':
        # RESUME benchmarks with the settings of the run it continues, so the numbers compare
        st = dict(old['settings']) if old and isinstance(old.get('settings'), dict) else settings(a.store)
        job.d['settings'] = st
        tool, done = 'bench_run.py', 'benchmarked'
        extra = ['--pct', str(st['pct']), '--image', str(int(st['image'])), '--parallel', str(int(st['parallel'])),
                 '--slots', str(st['slots']), '--gen', str(st['gen'])]
        job.step('measuring', f'{tool}: {len(rungs)} rung(s), prompt {st["pct"]}% of the slot, up to {st["gen"]} tokens generated, image {"on" if st["image"] else "off"}, '
                              f'{("at most " + str(st["slots"]) + " slots" if st["slots"] else "all slots") + " at once" if st["parallel"] else "one request"}')
    else:
        job.step('measuring', f'{tool}: {len(rungs)} rung(s), SINGLEGPU two at a time (one per card)')
    if a.no_measure:
        job.end('done', f'would run {tool} on {len(rungs)} rung(s) {" ".join(extra)}')
        return 0
    rc, last, failed, left = run_tool(a, job, tool, extra, rungs)
    if left is not None:
        job.stopped(mode, len(rungs), left, done)
        return 0
    if rc != 0:
        job.end('failed', f'{tool} failed: ' + last[:200])
        return 1
    job.end('done', f'{done} {len(rungs)} rung(s){" again" if mode == "update" else ""} ({failed} failed to load or answer)')
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='/opt/llamacpp-config')
    ap.add_argument('--store', default='/var/lib/llamacpp-profiles')
    ap.add_argument('--no-measure', action='store_true', help='apply and commit only (tests)')
    ap.add_argument('scope')
    ap.add_argument('jid')
    a = ap.parse_args()
    if not SCOPE.fullmatch(a.scope) or not re.fullmatch(r'[0-9a-f]{16}', a.jid):
        print('bad arguments')
        return 2
    job = Job(a.store, a.jid, a.scope)
    signal.signal(signal.SIGTERM, request_stop)
    lock = open(os.path.join(a.store, 'job.lock'), 'a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        job.end('failed', 'another job is running (nothing was changed)')
        return BUSY
    applied = {}          # rung -> (entry as pending, values applied)
    skipped = []
    try:
        job.step('checking', 'job lock taken')
        busy = subprocess.run(['pgrep', '-f', r'vram_measure\.py|bench_run\.py|rung_fit\.py'], capture_output=True, text=True).stdout.split()
        if [pid for pid in busy if int(pid) != os.getpid()]:
            job.end('failed', 'a measurement run (vram_measure.py / bench_run.py / rung_fit.py) is in progress (nothing was changed)')
            return BUSY
        if subprocess.run(['systemctl', 'is-active', '-q', 'llamacpp-ha']).returncode == 0:
            job.end('failed', 'llamacpp-ha is active: production traffic would skew the measurement (nothing was changed)')
            return BUSY
        for mode in ('update', 'bench'):
            if a.scope.startswith(mode + ':'):
                return measure_scope(a, job, mode, a.scope[len(mode) + 1:])
        # the pending edits, read under the same lock the page uses
        edits_path = os.path.join(a.store, 'edits.json')
        with open(edits_path) as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            edits = json.load(f)
        pending = {}
        for key, entry in edits.items():
            m = re.fullmatch(r'rung:((SINGLEGPU|DUALGPU)/[A-Za-z0-9._:-]+)', key)
            if not m or not entry.get('values'):
                continue
            try:
                if in_scope(a.config, a.scope, m.group(1)):
                    pending[m.group(1)] = entry
            except KeyError:
                skipped.append((m.group(1), 'not in the presets any more'))
        if not pending:
            job.end('failed', 'no pending edit in this scope (nothing was changed)')
            return 1

        job.step('git', 'committing what is uncommitted in the config repo')
        if git(a.config, 'status', '--porcelain').strip():
            git(a.config, 'add', '-A')
            git(a.config, 'commit', '-q', '-m', f'snapshot before applying the edits of {a.scope} (profiles.php)')

        job.step('editing', f'{len(pending)} rung(s) with pending edits')
        paths, summaries = set(), []
        for rung, entry in pending.items():
            values = entry['values']
            if not all(valid(k, v) for k, v in values.items()):
                skipped.append((rung, 'a key or a value that is not allowed'))
                continue
            cur = Preset(a.config).effective(rung)
            values = {k: v for k, v in values.items() if cur.get(k, '') != v}
            if not values:
                skipped.append((rung, 'the pending values already equal the current ones'))
                continue
            try:
                path, changes = edit_atomically(a.config, rung, values)
            except Exception as e:  # this rung only: nothing of it was written
                skipped.append((rung, str(e)))
                continue
            paths.add(path)
            applied[rung] = (entry, values)
            s = ', '.join(f'{k}: {o or "(unset)"} -> {n or "(unset)"}' for k, o, n in changes)
            summaries.append(f'{rung}: {s}')
            job.step('editing', f'applied {rung.split("/", 1)[1]}: {s}')
        for rung, why in skipped:
            job.step('editing', f'SKIPPED {rung.split("/", 1)[1]}: {why}')
        if not applied:
            job.end('failed', 'nothing was applied: ' + '; '.join(f'{r}: {w}' for r, w in skipped)[:400])
            return 1

        job.step('git', 'committing the edited files')
        git(a.config, 'add', '--', *sorted(paths))
        git(a.config, 'commit', '-q', '-m', f'apply {len(applied)} pending edit(s) (profiles.php, {a.scope}): ' +
            '; '.join(summaries)[:1500])

        failed, left = 0, None
        if not a.no_measure:
            job.step('measuring', f'vram_measure.py: {len(applied)} rung(s), SINGLEGPU two at a time (one per card)')
            rc, last, failed, left = run_tool(a, job, 'vram_measure.py', [], sorted(applied))
            if left is None and rc != 0:
                raise RuntimeError('vram_measure.py failed: ' + last[:200])

        # the edits are done: remove each one that is still the one applied (the user may have saved another meanwhile)
        with open(edits_path, 'r+') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            cur_edits = json.load(f)
            for rung, (entry, _) in applied.items():
                if cur_edits.get('rung:' + rung) == entry:
                    del cur_edits['rung:' + rung]
            f.seek(0)
            f.truncate()
            f.write(json.dumps(cur_edits, indent=4, ensure_ascii=False) + '\n')
        stamp = time.strftime('%Y-%m-%d %H:%M:%S')
        with open(os.path.join(a.store, 'edits.log'), 'a') as f, \
                open(os.path.join(a.store, 'applied-edits-web.jsonl'), 'a') as arch:
            for rung, (entry, values) in applied.items():
                f.write(json.dumps({'at': stamp, 'key': 'rung:' + rung, 'applied': values}) + '\n')
                arch.write(json.dumps({'at': stamp, 'key': 'rung:' + rung, 'entry': entry, 'applied': values}) + '\n')
        if left is not None:            # stopped while measuring: the edits ARE applied; RESUME measures the rest
            job.stopped('update', len(applied), left, 'measured')
            return 0
        msg = f'applied {len(applied)} rung(s), skipped {len(skipped)}'
        if not a.no_measure:
            msg += f', measured ({failed} failed to load or answer)'
        if len(applied) == 1:
            msg += '; ' + header_line(a.config, next(iter(applied)))[len('; @vram '):][:200]
        job.end('done', msg)
        return 0
    except Exception as e:  # report, never hide: what was changed, what was not
        job.end('failed', f'{e} ({str(len(applied)) + " rung(s) WERE applied to the .ini files" if applied else "nothing was changed"})')
        return 1
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)


if __name__ == '__main__':
    sys.exit(main())
