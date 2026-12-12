#!/usr/bin/env python3
# vram_measure.py [options] PROFILE...
# Measures the VRAM each preset rung really uses, through the official router services, and writes it as a one-line
# header right above the rung's [section] in its .ini file (profiles.php shows it):
#     ; @vram 2026-10-13 21:05 llama-cpp-mine-v27 load=31508 peak=31620 free=1004
# MiB per card (DUALGPU rungs: "a/b" for card 0 / card 1). load = after the model is ready; peak = the maximum
# sampled (every 2 ms, sysfs) from the load request to 2 s after the measuring inference; free = card total - peak.
# A rung that does not load or answer gets "; @vram <date> <HH:MM> <build> FAILED <what>" (with the numbers it reached).
# A measured rung also gets its memory map, from the instance's own load lines (presets need lv = 4), MiB summed over
# the cards, zero parts left out: "mem gpu_w= cpu_w= exp_gpu= exp_host= kv= kv_host= rs= draft= compute=
# compute_host= staging= mmproj= other=" (weights in VRAM / host RAM, experts hot / cold, KV in VRAM / host,
# recurrent state, MTP draft KV + RS, compute buffers, cold-expert prefill staging, projector, and other = the
# measured load VRAM minus every VRAM part: driver, pools, expert cache).
#
# Measuring inference, thinking disabled at request level (chat_template_kwargs.enable_thinking = false), 8 tokens:
# ub filler words (" hello", one token each) then "say exactly this: hello", so the first ubatch is full and the
# largest compute / flash-attention buffers the rung can use are allocated (a short prompt left the peak to chance:
# 0.3 to 3.2 GB apart on near-identical gemma-4-12B rungs); vision rungs (an --mmproj in the args) get the same text
# plus a 1x1 PNG; embedding and reranker rungs get /v1/embeddings or /v1/rerank with ub - 32 filler words.
#
# Services: SINGLEGPU rungs run two at a time, llamacpp-0 (card 0, :20000) and llamacpp-1 (card 1, :20001);
# DUALGPU rungs one at a time on llamacpp-both (:20002) with -0/-1 stopped. Units are started/stopped as each phase
# needs and put back as they were at the end. Refuses to run while llamacpp-ha is active (live traffic would skew the
# numbers) unless --force. Each rung is measured alone on its card(s): anything loaded on the router is unloaded first
# and the card must be back near idle.
#
# PROFILE: a rung name, a glob ('Qwen3.8-27B:*'), optionally prefixed by its group ('SINGLEGPU/gemma-4-12B:XS');
# --all: every rung. --dry-run: list what would be measured. --commit: commit the .ini files it wrote (only those) in
# the config repo.
#
# STOP (SIGTERM or SIGINT: the STOP button of the profile pages, through apply_pending.py, or Ctrl-C): no new rung is
# started, the rung(s) being measured are abandoned (their model is unloaded, nothing is written for them), the rungs
# already done are committed as usual and the units are put back as they were. The run then prints
# "remaining: GROUP/name ..." (the rungs not done, for RESUME) and exits with STOPPED (3).
import argparse, base64, datetime, fnmatch, glob, json, os, queue, re, signal, subprocess, sys, threading, time
import urllib.error, urllib.request

CONFIG = '/opt/llamacpp-config'
SERVICES = {
    'SINGLEGPU': [('llamacpp-0', 20000, [0]), ('llamacpp-1', 20001, [1])],
    'DUALGPU': [('llamacpp-both', 20002, [0, 1])],
}
ALL_UNITS = ['llamacpp-0', 'llamacpp-1', 'llamacpp-both']
PNG_1PX = ('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==')
PROMPT = 'say exactly this: hello'
IDLE_MIB = 400          # a card counts as idle below this
LOAD_TIMEOUT = 900      # seconds for a rung to load
MIB = 1048576
write_lock = threading.Lock()
print_lock = threading.Lock()
STOP = threading.Event()   # set by the stop signal: no new rung, the current one abandoned
STOPPED = 3                # exit status of a run that was stopped
_busy_ports = set()        # the routers of the group being measured (the stop unloads what they hold)


def log(*a):
    with print_lock:
        print(time.strftime('%H:%M:%S'), *a, flush=True)


# ---------------------------------------------------------------- VRAM (sysfs, HIP device index = rocm-smi card index)
def card_files():
    bus = json.loads(subprocess.check_output(['rocm-smi', '--showbus', '--json']))
    files = {}
    for card, d in bus.items():
        idx = int(card.replace('card', ''))
        base = f'/sys/bus/pci/devices/{d["PCI Bus"]}'
        files[idx] = (f'{base}/mem_info_vram_used', int(open(f'{base}/mem_info_vram_total').read()) // MIB)
    return files


_cards = None


def cards_info():
    """{HIP index: (sysfs vram_used file, total MiB)}, read from rocm-smi on first use (so bench_run.py and the tests can
    import this module on a box without a GPU)."""
    global _cards
    if _cards is None:
        _cards = card_files()
    return _cards


def vram_used(card):
    return int(open(cards_info()[card][0]).read()) // MIB


class Sampler(threading.Thread):
    """Peak VRAM of some cards, sampled every 2 ms until stop(): an image encode holds a ~2.5 GB buffer for well under
    0.1 s, which a 0.1 s sampler caught one time in three (a sysfs read costs microseconds)."""
    def __init__(self, cards):
        super().__init__(daemon=True)
        self.cards, self.peak, self.done = cards, dict.fromkeys(cards, 0), threading.Event()

    def run(self):
        while not self.done.is_set():
            for c in self.cards:
                self.peak[c] = max(self.peak[c], vram_used(c))
            time.sleep(0.002)

    def stop(self):
        self.done.set()
        self.join()
        return self.peak


# ---------------------------------------------------------------- router API
def http(url, body=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode('utf-8', 'replace')
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode('utf-8', 'replace')
    except OSError as e:     # URLError included: router not listening (yet), connection dropped, timeout
        return 0, repr(e)


def models(port):
    code, txt = http(f'http://127.0.0.1:{port}/models')
    return {m['id']: m for m in json.loads(txt)['data']} if code == 200 else {}


def status(m):
    s = m.get('status', {})
    return 'failed' if s.get('failed') else s.get('value', '?')


def unload_all(port, cards):
    for name, m in models(port).items():
        if status(m) in ('loaded', 'loading', 'sleeping'):
            http(f'http://127.0.0.1:{port}/models/unload', {'model': name})
    t0 = time.time()
    while time.time() - t0 < 120:
        busy = [n for n, m in models(port).items() if status(m) in ('loaded', 'loading', 'sleeping')]
        if not busy and all(vram_used(c) < IDLE_MIB for c in cards):
            return True
        time.sleep(1)
    return False


def filler(n):
    return ' '.join(['hello'] * n)


def arg(args, name, default):
    return args[args.index(name) + 1] if name in args else default


def request_for(args):
    """(path, body) of the measuring inference for a rung, from its spawned args: a prompt of ub filler words
    (" hello" is one token in these vocabularies) then the instruction, so the first ubatch is full and the largest
    compute / flash-attention buffers the rung can use are really allocated; embedding / rerank inputs stay just
    under ub (a non-causal batch must fit in one ubatch)."""
    a = ' '.join(args)
    ub = int(arg(args, '--ubatch-size', '512'))
    small = min(ub, 512) - 32   # embed / rerank: tiny models, and a ~4k-token input was refused ("increase the
    if re.search(r'--(rerank|reranking)\b|--pooling rank', a):          # physical batch size")
        return '/v1/rerank', {'query': 'hello', 'documents': [filler(small)]}
    if re.search(r'--embeddings?\b', a):
        return '/v1/embeddings', {'input': filler(small)}
    content = filler(ub) + '\n\n' + PROMPT
    if '--mmproj' in args:
        content = [{'type': 'text', 'text': content},
                   {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + PNG_1PX}}]
    return '/v1/chat/completions', {'messages': [{'role': 'user', 'content': content}], 'max_tokens': 8,
                                    'temperature': 0, 'stream': False,
                                    'chat_template_kwargs': {'enable_thinking': False}}


# the instance's load lines (lv >= 4) that make the memory map
# device: ROCm0, ROCm0_UVA, ROCm_Host, CPU_Mapped, ... or Meta(ROCm0,ROCm1) under -sm tensor, whose size is PER CARD
# (DUALGPU Qwen3.6-27B:HQ: 15,870 weights + 8,192 KV + 898 RS + 1,266 compute = 26,226 of the 27,080 MiB each card
# holds at load; as a total, 28 GB would be left over)
BUF = re.compile(r'([\w(),]+) (model|KV|RS|compute) buffer size = +([\d.]+) MiB')
TIERED = re.compile(r'tiered experts on \w+: \d+ tensors, ([\d.]+) GiB hot \(VRAM\), ([\d.]+) GiB cold')
STAGING = re.compile(r'prefill staging of the cold experts on \w+: \d+ layers, (\d+) x ([\d.]+) MiB')
MEM_KEYS = ('gpu_w', 'cpu_w', 'exp_gpu', 'exp_host', 'kv', 'kv_host', 'rs', 'draft', 'compute', 'compute_host',
            'staging', 'mmproj')
GPU_KEYS = ('gpu_w', 'exp_gpu', 'kv', 'rs', 'draft', 'compute', 'staging', 'mmproj')


def on_gpu(dev):
    return dev.startswith(('ROCm', 'Meta(')) and not dev.endswith(('_Host', '_UVA', '_TIERED'))


def cards_of(dev):
    """How many cards one logged buffer size covers: Meta(ROCm0,ROCm1) gives it per card."""
    return dev.count(',') + 1 if dev.startswith('Meta(') else 1


def buffer_key(dev, kind, ctx):
    """Memory-map key of one "<dev> <kind> buffer size" line, None to skip it (tiered model buffers: the tiered
    line gives their hot / cold split)."""
    if kind == 'model':
        if dev.endswith('_TIERED'):
            return None
        if dev.endswith('_UVA'):
            return 'exp_host'
        return 'gpu_w' if on_gpu(dev) else 'cpu_w'
    if kind == 'compute':
        return 'compute' if on_gpu(dev) else 'compute_host'
    if not on_gpu(dev):
        return 'kv_host'
    if ctx > 0:
        return 'draft'          # contexts after the first: the MTP draft
    return 'kv' if kind == 'KV' else 'rs'


def add_special(line, mem):
    """The parts that are not "<dev> <kind> buffer size" lines: projector, tiered experts, cold-expert staging."""
    if 'load_hparams: model size:' in line:
        mem['mmproj'] += float(line.split()[-2])
    if t := TIERED.search(line):
        mem['exp_gpu'] += float(t.group(1)) * 1024
        mem['exp_host'] += float(t.group(2)) * 1024
    if s := STAGING.search(line):
        mem['staging'] += int(s.group(1)) * float(s.group(2))


def memory_map(unit, since, port, load_vram):
    """MiB by kind from the instance's own load lines (needs lv >= 4; its lines carry "[<port>] "), summed over the
    devices; compute buffers count the largest per device per context (a re-reserve repeats the line); other = the
    measured VRAM at load minus every VRAM part (driver, pools, the expert cache)."""
    out = subprocess.run(['journalctl', '-u', unit, '--since', f'@{int(since)}', '--no-pager', '-o', 'cat'],
                         capture_output=True, text=True, errors='replace').stdout   # the journal can hold stray bytes
    mem, ctx, compute = dict.fromkeys(MEM_KEYS, 0.0), -1, {}
    for line in (l for l in out.splitlines() if l.startswith(f'[{port}] ')):
        ctx += 'llama_context: constructing llama_context' in line
        add_special(line, mem)
        m = BUF.search(line)
        key = buffer_key(m.group(1), m.group(2), ctx) if m else None
        mib = float(m.group(3)) * cards_of(m.group(1)) if m else 0.0
        if key in ('compute', 'compute_host'):
            compute[(key, ctx, m.group(1))] = max(compute.get((key, ctx, m.group(1)), 0.0), mib)
        elif key:
            mem[key] += mib
    for (key, _, _), mib in compute.items():
        mem[key] += mib
    if any(mem[k] for k in GPU_KEYS):
        mem['other'] = load_vram - sum(mem[k] for k in GPU_KEYS)
    return {k: round(v) for k, v in mem.items() if round(v) != 0}


def measure(unit, port, cards, name):
    res = {'load': None, 'peak': None, 'error': None}
    if not unload_all(port, cards):
        res['error'] = 'card not idle'
        return res
    sampler = Sampler(cards)
    sampler.start()
    t0 = time.time()
    code, txt = http(f'http://127.0.0.1:{port}/models/load', {'model': name})
    if code != 200:
        sampler.stop()
        res['error'] = f'load HTTP {code}'
        return res
    m = {}
    while time.time() - t0 < LOAD_TIMEOUT and not STOP.is_set():
        m = models(port).get(name, {})
        if status(m) in ('loaded', 'failed') or (status(m) == 'unloaded' and time.time() - t0 > 5):
            break
        time.sleep(1)
    if status(m) != 'loaded':
        peak = sampler.stop()
        res['peak'] = peak
        res['error'] = f'load ({status(m)}, exit {m.get("status", {}).get("exit_code", "?")})'
        return res
    time.sleep(2)
    res['load'] = {c: vram_used(c) for c in cards}
    res['load_s'] = round(time.time() - t0)
    path, body = request_for(m.get('status', {}).get('args', []))
    body['model'] = name
    code, txt = http(f'http://127.0.0.1:{port}{path}', body, timeout=600)
    if code != 200:
        res['error'] = f'inference HTTP {code}: {txt[:120]}'
    else:
        usage = json.loads(txt).get('usage') or {}
        res['prompt_tokens'] = usage.get('prompt_tokens', usage.get('total_tokens'))
    time.sleep(2)
    res['peak'] = sampler.stop()
    if not res['error']:
        instance_port = arg(m.get('status', {}).get('args', []), '--port', '?')
        res['mem'] = memory_map(unit, t0 - 1, instance_port, sum(res['load'].values()))
    unload_all(port, cards)
    return res


# ---------------------------------------------------------------- presets
def rungs(config):
    """[(group, name, file)] of every [section] in the group .ini files (main.ini [*] excluded)."""
    out = []
    for group in SERVICES:
        for f in sorted(glob.glob(os.path.join(config, group, '*.ini'))):
            for line in open(f):
                m = re.match(r'^\s*\[(.+)\]\s*$', line)
                if m and m.group(1) != '*':
                    out.append((group, m.group(1), f))
    return out


def select(all_rungs, patterns):
    """The rungs matching any 'GROUP/glob' or 'glob' pattern."""
    def match(group, name, p):
        g, _, pat = p.rpartition('/')
        return (not g or g == group) and fnmatch.fnmatchcase(name, pat)
    return [r for r in all_rungs if any(match(r[0], r[1], p) for p in patterns)]


def header(res, cards, stamp, build, via=None):
    def per_card(d):
        return '/'.join(str(d[c]) for c in cards)
    parts = [f'; @vram {stamp} {build}']
    if res['load']:
        parts.append(f'load={per_card(res["load"])}')
    if res['peak'] and any(res['peak'].values()):
        parts.append(f'peak={per_card(res["peak"])}')
        parts.append('free=' + '/'.join(str(cards_info()[c][1] - res['peak'][c]) for c in cards))
    if via:
        parts.append(f'via={via}')          # who measured: absent = the vram_measure.py probe, bench = bench_run.py
    if res.get('mem'):
        parts.append('mem ' + ' '.join(f'{k}={v}' for k, v in res['mem'].items()))
    if res['error']:
        parts.append('FAILED ' + res['error'].replace('\n', ' '))
    return ' '.join(parts)


def write_header(path, name, line):
    """Put a "; @vram ..." / "; @bench ..." line right above the rung's [section]: it replaces the line of the same kind
    among the "; @" lines directly above the section, else it is added (the vram line first, the bench line last)."""
    kind = line.split(' ', 2)[1]
    with write_lock:
        lines = open(path).read().split('\n')
        i = next(i for i, l in enumerate(lines) if l.strip() == f'[{name}]')
        j = i
        while j > 0 and lines[j - 1].startswith('; @'):
            j -= 1
        for k in range(j, i):
            if lines[k].split(' ', 2)[1:2] == [kind]:
                lines[k] = line
                break
        else:
            lines.insert(j if kind == '@vram' else i, line)
        open(path, 'w').write('\n'.join(lines))


# ---------------------------------------------------------------- units
def active(unit):
    return subprocess.run(['systemctl', 'is-active', '-q', unit]).returncode == 0


def set_units(want):
    """Stop the units not wanted, then start the wanted ones and wait for their routers."""
    for u in ALL_UNITS:
        if u not in want and active(u):
            subprocess.run(['systemctl', 'stop', u], check=True)
    for u in want:
        if not active(u):
            subprocess.run(['systemctl', 'start', u], check=True)
    for u, port, _ in [s for g in SERVICES.values() for s in g if s[0] in want]:
        for _ in range(60):
            if models(port):
                break
            time.sleep(1)
        else:
            sys.exit(f'{u}: router on :{port} not answering')


def build_of(unit):
    exe = subprocess.check_output(['systemctl', 'show', '-p', 'ExecStart', '--value', unit], text=True)
    m = re.search(r'/opt/llamacpp/([^/]+)/', exe)
    return m.group(1) if m else '?'


JOB_LOCK = '/var/lib/llamacpp-profiles/job.lock'
_lock_file = None


def take_job_lock():
    """One measurement job at a time on the box: the APPLY button of profiles.php (apply_pending.py, which already
    holds the lock and says so in PROFILES_JOB_LOCK_HELD) and a manual run exclude each other. No store, no lock."""
    global _lock_file
    if os.environ.get('PROFILES_JOB_LOCK_HELD') or not os.path.isdir(os.path.dirname(JOB_LOCK)):
        return
    import fcntl
    _lock_file = open(JOB_LOCK, 'a+')
    try:
        fcntl.flock(_lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit('another measurement job holds ' + JOB_LOCK + ' (an APPLY from profiles.php?): not started')


def restore_units(before):
    for u in ALL_UNITS:
        if not before[u] and active(u):
            subprocess.run(['systemctl', 'stop', u])
    for u in ALL_UNITS:
        if before[u] and not active(u):
            subprocess.run(['systemctl', 'start', u])


# ---------------------------------------------------------------- stop
def request_stop(signum=None, frame=None):
    """The stop signal: no new rung, and whatever the routers of the current group hold is unloaded so the rung being
    measured fails at once instead of running to its end (its result is thrown away, see the workers)."""
    if STOP.is_set():
        return
    STOP.set()
    log('STOP requested: no new rung; the rung(s) in progress are abandoned, the finished ones are kept')
    for port in list(_busy_ports):
        for name, m in models(port).items():
            if status(m) in ('loaded', 'loading', 'sleeping'):
                http(f'http://127.0.0.1:{port}/models/unload', {'model': name}, timeout=30)


def install_stop_handler():
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)


def remaining(todo, done):
    """GROUP/name of every rung of the run not in done (a set of (group, name)), in the run's order."""
    return [f'{g}/{n}' for g, n, _ in todo if (g, n) not in done]


def report_stop(todo, done):
    """After a stopped run: the line apply_pending.py reads (RESUME runs exactly these)."""
    left = remaining(todo, done)
    print(f'stopped: {len(todo) - len(left)} of {len(todo)} rung(s) done, {len(left)} not done')
    print('remaining: ' + ' '.join(left))


# ---------------------------------------------------------------- one group: its services pull rungs from one queue
def worker(unit, port, cards, q, ctx):
    while not STOP.is_set():
        try:
            _, name, f, served = q.get_nowait()
        except queue.Empty:
            return
        log(f'{unit}: measuring {name}')
        res = measure(unit, port, cards, served)
        if STOP.is_set():                     # abandoned half way: its numbers mean nothing, nothing is written
            log(f'{unit}: {name}: abandoned (stop)')
            return
        line = header(res, cards, time.strftime('%Y-%m-%d %H:%M'), ctx['build'])   # server clock, to the minute
        write_header(f, name, line)
        ctx['results'].append((ctx['group'], name, line))
        log(f'{unit}: {name}: {line[len("; @vram "):]}'
            + (f' ({res["load_s"]} s to load, {res.get("prompt_tokens")} prompt tokens)' if res.get('load_s') else ''))


def run_group(group, services, items, date, results, work=None, config=None, skipped=None):
    if STOP.is_set():
        return
    set_units([s[0] for s in services])
    # the router may change a name's case ([Qwen3.6-40B:Code] is served as Qwen3.6-40B:CODE): match without case
    known = {k.lower(): k for k in models(services[0][1])}
    q = queue.Queue()
    for t in items:
        if t[1].lower() in known:
            q.put((*t, known[t[1].lower()]))
        else:
            log(f'{group}/{t[1]}: not in the router presets (does main.ini include {os.path.basename(t[2])}?)')
    ctx = {'group': group, 'date': date, 'build': build_of(services[0][0]), 'results': results, 'config': config,
           'skipped': skipped if skipped is not None else []}
    _busy_ports.update(s[1] for s in services)
    ths = [threading.Thread(target=work or worker, args=(*s, q, ctx)) for s in services]
    try:
        for t in ths:
            t.start()
        for t in ths:
            while t.is_alive():         # a timed join, so the stop signal is handled at once
                t.join(0.5)
    finally:
        _busy_ports.difference_update(s[1] for s in services)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='Measure the VRAM of preset rungs through the router services and '
                                             'write it as a "; @vram" header above each rung.')
    ap.add_argument('profiles', nargs='*')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--config', default=CONFIG)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--commit', action='store_true')
    ap.add_argument('--force', action='store_true', help='run even if llamacpp-ha is active')
    o = ap.parse_args()

    todo = select(rungs(o.config), ['*'] if o.all else o.profiles)
    if not todo:
        sys.exit('no rung matches')
    for group in SERVICES:
        n = [t[1] for t in todo if t[0] == group]
        if n:
            print(f'{group}: {len(n)} rung(s): {", ".join(n)}')
    if o.dry_run:
        return
    take_job_lock()
    if active('llamacpp-ha') and not o.force:
        sys.exit('llamacpp-ha is active: stop it first (live traffic would skew the numbers) or pass --force')

    install_stop_handler()
    before = {u: active(u) for u in ALL_UNITS}
    date = datetime.date.today().isoformat()
    results = []
    try:
        for group, services in SERVICES.items():
            items = [t for t in todo if t[0] == group]
            if items and not STOP.is_set():
                run_group(group, services, items, date, results)
    finally:
        restore_units(before)

    failed = [r for r in results if 'FAILED' in r[2]]
    print(f'\n{len(results)} rung(s) measured, {len(failed)} failed')
    for g, n, l in failed:
        print(f'  {g}/{n}: {l}')
    if o.commit and results:
        commit(o.config, todo, results, failed, date)
    if STOP.is_set():
        report_stop(todo, {(g, n) for g, n, _ in results})
        sys.exit(STOPPED)


def commit(config, todo, results, failed, date):
    """Commit only the .ini files this run wrote."""
    written = sorted({f for _, n, f in todo if any(r[1] == n for r in results)})
    subprocess.run(['git', '-C', config, 'add', '--'] + written, check=True)
    msg = f'VRAM measured ({date}): {len(results)} rung(s)' + (f', {len(failed)} failed' if failed else '')
    subprocess.run(['git', '-C', config, 'commit', '-q', '-m', msg], check=True)
    print('committed:', msg)


if __name__ == '__main__':
    main()
