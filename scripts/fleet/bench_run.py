#!/usr/bin/env python3
# bench_run.py [options] PROFILE...
# Measures the speed (prompt processing pp, token generation tg) of preset rungs through the official router services,
# like vram_measure.py measures their VRAM, and writes it as a one-line header right above the rung's [section] (next to
# its "; @vram" line), which profiling.php and profiles.php show:
#     ; @bench 2026-10-14 16:40 llama-cpp-mine-v29 pct=25 par=4 img=1 ptok=16384 gen=256 pp=1834 tg=45.6 tgsum=170.2
# pct = the prompt is that % of the rung's context per slot (c / np); par = requests sent at the same time (all the
# slots, at most --slots of them, or 1 without --parallel);
# img = an image went with each prompt (vision rungs only); ptok = prompt tokens per request (image included);
# gen = tokens really generated per request (mean; --gen is the cap, a model may stop earlier); pp = prompt tokens / s, all requests together; tg = generated tokens / s per request
# (mean); tgsum = tg of all the requests added. A rung that does not load or answer gets "FAILED <what>" instead.
# The benchmark also writes the rung's VRAM line ("; @vram ... via=bench": load, peak sampled every 2 ms from the load to
# 2 s after the last answer, free, and the memory map from the instance's load lines), exactly like vram_measure.py: the
# benchmark exercises everything (full prompts in every slot, the image, a long generation), so its peak is the rung's
# real one. Both ways stay possible (vram_measure.py / UPDATE ALL is the lighter probe); the later run wins. A request the
# instance fails (HTTP error) also marks the VRAM line FAILED.
# The rates are the server's own (the "timings" of each response), so they do not include HTTP or tokenization.
#
# The prompt is real source text (the Python standard library of the box, a different slice per request, so no request
# can reuse another's prompt cache), followed by a request for a long technical review of it; thinking is disabled
# at request level and the sampling is the rung's own. The number of characters is calibrated on the rung's tokenizer
# by two small requests (they also warm the instance up) so the prompt really has pct % of the slot's tokens.
#
# Services, job lock, refusing while llamacpp-ha is active, one rung alone on its card(s), SINGLEGPU rungs two at a
# time (llamacpp-0 / -1) then DUALGPU rungs one at a time (llamacpp-both): exactly as vram_measure.py (it is imported).
# Embedding and reranker rungs are skipped (no chat). --image / --parallel take 1 or 0; --slots N (0 = every slot) caps
# the number of requests sent at once; --gen N (256 .. 16384, doubling) is the most tokens each request may generate.
# STOP (SIGTERM / SIGINT) as vram_measure.py: the rung(s) in progress are abandoned, the finished ones are committed,
# "remaining: GROUP/name ..." lists the rungs not done (a skipped embedding / reranker rung counts as done), exit 3.
import argparse, base64, json, os, queue, re, struct, subprocess, sys, threading, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vram_measure as vm  # noqa: E402
from ini_edit import Preset  # noqa: E402

TASK = 'Write a detailed technical review of the code above, as long and as thorough as you can.'
CAL_CHARS = 12000          # the calibration prompt
GENS = (256, 512, 1024, 2048, 4096, 8192, 16384)     # the generation lengths (max_tokens) a bench may ask for
SETTLE = 2                 # seconds the card is left to settle after the load and after the last answer (VRAM sampling)
HEADROOM = 64              # tokens kept free in the slot besides the prompt and the generation
SETTINGS = {'pct': 25, 'image': True, 'parallel': True, 'slots': 0, 'gen': 256}


# ---------------------------------------------------------------- the prompt
def png(size=672):
    """A deterministic size x size RGB PNG (gradients and an XOR texture) for the vision rungs."""
    rows = []
    for y in range(size):
        row = bytearray([0])
        for x in range(size):
            row += bytes(((x * 255) // size, (y * 255) // size, (x ^ y) & 255))
        rows.append(bytes(row))
    raw = b''.join(rows)

    def chunk(kind, data):
        body = kind + data
        return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body) & 0xffffffff)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', size, size, 8, 2, 0, 0, 0)) +
            chunk(b'IDAT', zlib.compress(raw, 1)) + chunk(b'IEND', b''))


def corpus(chars):
    """At least `chars` characters of the Python standard library source, in a fixed order."""
    root = os.path.dirname(os.__file__)
    parts, n = [], 0
    for base, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in ('site-packages', 'dist-packages', '__pycache__', 'test', 'tests'))
        for f in sorted(files):
            if not f.endswith('.py'):
                continue
            try:
                text = open(os.path.join(base, f), encoding='utf-8').read()
            except (OSError, UnicodeDecodeError):
                continue
            parts.append(f'# file: {os.path.relpath(os.path.join(base, f), root)}\n{text}\n')
            n += len(parts[-1])
            if n >= chars:
                return ''.join(parts)
    if n < chars:
        raise RuntimeError(f'the standard library has {n} characters of source, {chars} are needed')
    return ''.join(parts)


def message(doc, image_b64):
    text = (doc + '\n\n' if doc else '') + TASK
    if image_b64 is None:
        return [{'role': 'user', 'content': text}]
    return [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + image_b64}},
                                         {'type': 'text', 'text': text}]}]


def chat(port, name, doc, image_b64, max_tokens, timeout=3600):
    body = {'model': name, 'messages': message(doc, image_b64), 'max_tokens': max_tokens, 'stream': False,
            'chat_template_kwargs': {'enable_thinking': False}}
    code, txt = vm.http(f'http://127.0.0.1:{port}/v1/chat/completions', body, timeout=timeout)
    if code != 200:
        raise ServerError(f'HTTP {code}: {txt[:160]}')
    return json.loads(txt)


# ---------------------------------------------------------------- one rung
def int_arg(args, names, default):
    for n in names:
        if n in args:
            try:
                return int(args[args.index(n) + 1])
            except (ValueError, IndexError):
                pass
    return default


def per_slot_ctx(args, preset, rung):
    """(context per slot, slots) of the running instance (its spawned args; the preset when they do not say)."""
    eff = preset.effective(rung)
    c = int_arg(args, ['--ctx-size', '-c'], int(eff.get('c', 0) or 0))
    np_ = max(1, int_arg(args, ['--parallel', '-np'], int(eff.get('np', 1) or 1)))
    return c // np_, np_


def run_bench(port, name, args, ctx_slot, slots, cfg):
    """Send the benchmark to a loaded instance: dict {par, img, ptok, gen, pp, tg, tgsum}; raises on any failure."""
    image = png() if cfg['image'] and '--mmproj' in args else None
    image_b64 = base64.b64encode(image).decode() if image else None
    par = (min(slots, cfg['slots']) if cfg['slots'] else slots) if cfg['parallel'] else 1
    target = int(ctx_slot * cfg['pct'] / 100)
    # calibration: tokens of the bare task (+ image), then of CAL_CHARS characters of source
    cal_text = corpus(CAL_CHARS)[:CAL_CHARS]
    base = chat(port, name, '', image_b64, 1)['usage']['prompt_tokens']
    cal = chat(port, name, cal_text, image_b64, 1)['usage']['prompt_tokens']
    per_char = max(cal - base, 1) / CAL_CHARS
    room = ctx_slot - cfg['gen'] - HEADROOM - base
    n_text = min(target - base, room)
    if n_text < 256:
        raise RuntimeError(f'the context per slot ({ctx_slot}) is too small for a prompt of {cfg["pct"]}%')
    chars = int(n_text / per_char)
    text = corpus(CAL_CHARS + par * chars)      # same order: the first CAL_CHARS are the calibration text
    docs = [text[CAL_CHARS + i * chars: CAL_CHARS + (i + 1) * chars] for i in range(par)]
    out, errs = [None] * par, []

    def one(i):
        try:
            out[i] = chat(port, name, docs[i], image_b64, cfg['gen'])
        except Exception as e:  # reported below
            errs.append(f'request {i + 1}/{par}: {e}')
    ths = [threading.Thread(target=one, args=(i,)) for i in range(par)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    if errs:
        raise ServerError('; '.join(errs)[:300])
    t = [o.get('timings') for o in out]
    if not all(t):
        raise RuntimeError('the response has no timings')
    pp = [x['prompt_n'] / x['prompt_ms'] * 1000 for x in t if x.get('prompt_ms')]
    tg = [x['predicted_n'] / x['predicted_ms'] * 1000 for x in t if x.get('predicted_ms')]
    if not pp or not tg:
        raise RuntimeError('timings without prompt or generation time (a prompt fully cached or no token generated)')
    return {'par': par, 'img': int(image is not None),
            'gen': round(sum(x['predicted_n'] for x in t) / len(t)),
            'ptok': round(sum(o['usage']['prompt_tokens'] for o in out) / par),
            'pp': sum(pp), 'tg': sum(tg) / len(tg), 'tgsum': sum(tg)}


class ServerError(RuntimeError):
    """The instance failed a request (HTTP error, dropped connection): a real failure of the rung under load, which the
    VRAM header records too. Other errors (prompt does not fit the slot, no timings) say nothing about the rung's VRAM."""


def bench_rung(unit, port, cards, name, group, rung, preset, cfg):
    """Load one rung alone, benchmark it, unload it. Returns {'bench': result | {'error': ...} | {'skip': why},
    'vram': {load, peak, mem, error} | None}: the benchmark exercises everything (full prompts in every slot, the image,
    the generation), so the VRAM sampled around it is the rung's real load; vram_measure.py's probe is the lighter way."""
    if not vm.unload_all(port, cards):
        return {'bench': {'error': 'card not idle'}, 'vram': None}
    sampler = vm.Sampler(cards)
    sampler.start()
    t0 = time.time()
    code, _ = vm.http(f'http://127.0.0.1:{port}/models/load', {'model': name})
    if code != 200:
        peak = sampler.stop()
        return {'bench': {'error': f'load HTTP {code}'}, 'vram': {'load': None, 'peak': peak, 'error': f'load HTTP {code}'}}
    m = {}
    while time.time() - t0 < vm.LOAD_TIMEOUT and not vm.STOP.is_set():
        m = vm.models(port).get(name, {})
        if vm.status(m) in ('loaded', 'failed') or (vm.status(m) == 'unloaded' and time.time() - t0 > 5):
            break
        time.sleep(1)
    if vm.status(m) != 'loaded':
        why = f'load ({vm.status(m)}, exit {m.get("status", {}).get("exit_code", "?")})'
        return {'bench': {'error': why}, 'vram': {'load': None, 'peak': sampler.stop(), 'error': why}}
    time.sleep(SETTLE)
    vram = {'load': {c: vm.vram_used(c) for c in cards}, 'error': None}
    args = m.get('status', {}).get('args', [])
    try:
        if re.search(r'--(rerank|reranking|embeddings?)\b|--pooling', ' '.join(args)):
            sampler.stop()
            return {'bench': {'skip': 'embedding / reranker: no chat to benchmark'}, 'vram': None}
        ctx_slot, slots = per_slot_ctx(args, preset, f'{group}/{rung}')
        result = run_bench(port, name, args, ctx_slot, slots, cfg)
    except ServerError as e:
        result = {'error': str(e)[:300]}
        vram['error'] = result['error']
    except Exception as e:
        result = {'error': str(e)[:300]}
    time.sleep(SETTLE)
    vram['peak'] = sampler.stop()
    if not vram['error']:
        vram['mem'] = vm.memory_map(unit, t0 - 1, vm.arg(args, '--port', '?'), sum(vram['load'].values()))
    vm.unload_all(port, cards)
    return {'bench': result, 'vram': vram}


def header(res, stamp, build, cfg):
    parts = [f'; @bench {stamp} {build}', f'pct={cfg["pct"]}']
    if 'error' in res:
        parts.append('par=' + str(res.get('par', '?')))
        return ' '.join(parts) + ' FAILED ' + res['error'].replace('\n', ' ')
    parts += [f'par={res["par"]}', f'img={res["img"]}', f'ptok={res["ptok"]}', f'gen={res["gen"]}',
              f'pp={res["pp"]:.0f}', f'tg={res["tg"]:.1f}', f'tgsum={res["tgsum"]:.1f}']
    return ' '.join(parts)


# ---------------------------------------------------------------- the services pull rungs from one queue
def worker(unit, port, cards, q, ctx):
    preset = Preset(ctx['config'])
    while not vm.STOP.is_set():
        try:
            _, name, f, served = q.get_nowait()
        except queue.Empty:
            return
        vm.log(f'{unit}: benchmarking {name}')
        out = bench_rung(unit, port, cards, served, ctx['group'], name, preset, SETTINGS)
        if vm.STOP.is_set():                  # abandoned half way: nothing is written for it
            vm.log(f'{unit}: {name}: abandoned (stop)')
            return
        res = out['bench']
        if 'skip' in res:
            vm.log(f'{unit}: {name}: skipped ({res["skip"]})')
            ctx['skipped'].append((ctx['group'], name))
            continue
        stamp = time.strftime('%Y-%m-%d %H:%M')
        if out['vram']:                       # the rung's VRAM as the benchmark loaded it (same line as vram_measure.py)
            vline = vm.header(out['vram'], cards, stamp, ctx['build'], via='bench')
            vm.write_header(f, name, vline)
            vm.log(f'{unit}: {name}: {vline[len("; @vram "):]}')
        line = header(res, stamp, ctx['build'], SETTINGS)
        vm.write_header(f, name, line)
        ctx['results'].append((ctx['group'], name, line))
        vm.log(f'{unit}: {name}: {line[len("; @bench "):]}')


def commit(config, todo, results, failed, date):
    written = sorted({f for _, n, f in todo if any(r[1] == n for r in results)})
    subprocess.run(['git', '-C', config, 'add', '--'] + written, check=True)
    msg = f'speed benchmarked ({date}, {SETTINGS["pct"]}%): {len(results)} rung(s)' + (f', {len(failed)} failed' if failed else '')
    subprocess.run(['git', '-C', config, 'commit', '-q', '-m', msg], check=True)
    print('committed:', msg)


def main():
    ap = argparse.ArgumentParser(description='Benchmark the speed (pp / tg) of preset rungs through the router services '
                                             'and write it as a "; @bench" header above each rung.')
    ap.add_argument('profiles', nargs='*')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--config', default=vm.CONFIG)
    ap.add_argument('--pct', type=int, default=25, help='prompt = this %% of the context per slot (1..90)')
    ap.add_argument('--image', type=int, choices=(0, 1), default=1, help='send an image with the prompt (vision rungs)')
    ap.add_argument('--parallel', type=int, choices=(0, 1), default=1, help='fill the slots at the same time')
    ap.add_argument('--slots', type=int, default=0, help='at most this many requests at once (0 = every slot)')
    ap.add_argument('--gen', type=int, choices=GENS, default=256, help='most tokens generated per request')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--commit', action='store_true')
    ap.add_argument('--force', action='store_true', help='run even if llamacpp-ha is active')
    o = ap.parse_args()
    if not 1 <= o.pct <= 90:
        sys.exit('--pct must be 1..90')
    if not 0 <= o.slots <= 64:
        sys.exit('--slots must be 0..64')
    SETTINGS.update(pct=o.pct, image=bool(o.image), parallel=bool(o.parallel), slots=o.slots, gen=o.gen)

    todo = vm.select(vm.rungs(o.config), ['*'] if o.all else o.profiles)
    if not todo:
        sys.exit('no rung matches')
    for group in vm.SERVICES:
        n = [t[1] for t in todo if t[0] == group]
        if n:
            print(f'{group}: {len(n)} rung(s): {", ".join(n)}')
    print(f'prompt {o.pct}% of the context per slot, image {"on" if o.image else "off"}, '
          f'{("at most " + str(o.slots) + " slots" if o.slots else "every slot") + " at once" if o.parallel else "one request"}')
    if o.dry_run:
        return
    vm.take_job_lock()
    if vm.active('llamacpp-ha') and not o.force:
        sys.exit('llamacpp-ha is active: stop it first (live traffic would skew the numbers) or pass --force')

    vm.install_stop_handler()
    before = {u: vm.active(u) for u in vm.ALL_UNITS}
    date = time.strftime('%Y-%m-%d')
    results, skipped = [], []
    try:
        for group, services in vm.SERVICES.items():
            items = [t for t in todo if t[0] == group]
            if items and not vm.STOP.is_set():
                vm.run_group(group, services, items, date, results, work=worker, config=o.config, skipped=skipped)
    finally:
        vm.restore_units(before)

    failed = [r for r in results if 'FAILED' in r[2]]
    print(f'\n{len(results)} rung(s) benchmarked, {len(failed)} failed')
    for g, n, l in failed:
        print(f'  {g}/{n}: {l}')
    if o.commit and results:
        commit(o.config, todo, results, failed, date)
    if vm.STOP.is_set():
        vm.report_stop(todo, {(g, n) for g, n, _ in results} | set(skipped))
        sys.exit(vm.STOPPED)


if __name__ == '__main__':
    main()
