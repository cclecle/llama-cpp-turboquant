#!/usr/bin/env python3
# rung_fit.py [--config DIR] [--min-free MiB] <command> GROUP/rung...
# Fits preset rungs to the VRAM they have: changes one parameter in the .ini, measures the rung with vram_measure.py
# (the official services, two rungs at a time for SINGLEGPU) and searches until the rung leaves --min-free MiB (default
# 1024) free on its tightest card. Every rung of one call is measured in the same round. The .ini ends on the best
# value found and its "; @vram" header is the measurement of exactly that.
#   measure                      just measure the rungs
#   ub-max  [--max 4096] [--step 512]       the largest ub with the margin (searched by bisection; a rung already below
#                                the margin gets the largest ub that does leave it, if any)
#   c-max   [--cap N|trained|current] [--step 4096]  the largest c (total, all slots) up to the cap ("trained" = the
#                                model's trained context, "current" = each rung's c now: it can only shrink) with the margin; the step is multiplied by np when the KV is not
#                                unified (c is split in np equal parts)
#   slots   [--np N]             np slots of the trained context each (c = np x trained; without --np: np = what the
#                                current c holds), measured; when it does not leave the margin: np - 1 and so on, or
#                                with --np, the KV is unified and c is cut to what fits (a shared pool)
# Needs ini_edit.py and vram_measure.py next to it; run as root on the server (it starts the router units).
import argparse, math, os, re, struct, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ini_edit import Preset  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
VRAM_RE = re.compile(r'^; @vram (\S+) (\S+)(.*)$')


def log(*a):
    print(time_stamp(), *a, flush=True)


def time_stamp():
    import time
    return time.strftime('%H:%M:%S')


# ---------------------------------------------------------------- measurements
def header_of(preset, rung):
    """The "; @vram" header of a rung as {free, peak, load, mem, failed}: free = tightest card."""
    group, name = rung.split('/', 1)
    ini = preset.file_of(group, name)
    start, h, _ = ini.span(name)
    line = next((l for l in ini.lines[start:h] if l.startswith('; @vram')), '')
    info = {'free': None, 'peak': None, 'mem': {}, 'failed': 'FAILED' in line, 'line': line}
    if m := re.search(r' free=(\S+)', line):
        info['free'] = min(int(x) for x in m.group(1).split('/'))
    if m := re.search(r' peak=(\S+)', line):
        info['peak'] = m.group(1)
    if m := re.search(r' mem (.*?)(?: FAILED.*)?$', line):
        info['mem'] = {k: int(v) for k, v in (kv.split('=') for kv in m.group(1).split())}
    return info


def measure(config, rungs):
    """Measure the rungs (one vram_measure.py call: both cards busy), return {rung: header info}."""
    done = subprocess.run([sys.executable, os.path.join(HERE, 'vram_measure.py'), '--config', config, *rungs],
                          stdout=subprocess.DEVNULL)
    if done.returncode != 0:
        raise SystemExit(f'vram_measure.py failed (exit {done.returncode}) on {rungs}: nothing to trust')
    preset = Preset(config)
    out = {r: header_of(preset, r) for r in rungs}
    for r, i in out.items():
        log(f'  {r}: {i["line"][len("; @vram "):][:150]}')
    return out


def trained_ctx(path):
    """<arch>.context_length of a GGUF (first shard), read straight from its header."""
    with open(path, 'rb') as f:
        assert f.read(4) == b'GGUF'
        f.read(4)
        _, n_kv = struct.unpack('<QQ', f.read(16))
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def rstr():
            n, = struct.unpack('<Q', f.read(8))
            return f.read(n).decode(errors='ignore')

        def skip(t):
            if t == 8:
                f.seek(struct.unpack('<Q', f.read(8))[0], 1)
            elif t == 9:
                sub, n = struct.unpack('<IQ', f.read(12))
                for _ in range(n) if sub == 8 else []:
                    f.seek(struct.unpack('<Q', f.read(8))[0], 1)
                if sub != 8:
                    f.seek(n * sizes[sub], 1)
            else:
                f.seek(sizes[t], 1)
        arch = None
        for _ in range(n_kv):
            key = rstr()
            t, = struct.unpack('<I', f.read(4))
            if key == 'general.architecture':
                arch = rstr()
            elif arch and key == f'{arch}.context_length':
                return struct.unpack('<I' if t == 4 else '<Q', f.read(4 if t == 4 else 8))[0]
            else:
                skip(t)
    raise ValueError(f'no context_length in {path}')


# ---------------------------------------------------------------- the searches
def ub_max(config, rungs, min_free, max_ub, step):
    p = Preset(config)
    cands = list(range(step, max_ub + 1, step))
    st = {r: {'lo': None, 'hi': None, 'ub': int(p.effective(r)['ub']), 'lo_free': None} for r in rungs}
    log('ub-max: measuring the current state')
    res = measure(config, rungs)
    for r, s in st.items():
        ok = feasible(res[r], min_free)
        s['lo' if ok else 'hi'] = s['ub']
        s['lo_free'] = res[r]['free'] if ok else None
    while True:
        todo = {}
        for r, s in st.items():
            between = [u for u in cands if (s['lo'] or 0) < u < (s['hi'] or 10 ** 9)]
            if between:
                todo[r] = between[-1] if s['hi'] is None else between[len(between) // 2]
        if not todo:
            break
        p = Preset(config)
        for r, u in todo.items():
            p.set(r, ub=u)
            st[r]['ub'] = u
        p.save()
        log('ub-max: trying', {r: u for r, u in todo.items()})
        res = measure(config, list(todo))
        for r, u in todo.items():
            ok = feasible(res[r], min_free)
            st[r]['lo' if ok else 'hi'] = u
            if ok:
                st[r]['lo_free'] = res[r]['free']
    final = {r: s['lo'] for r, s in st.items()}
    p = Preset(config)
    redo = []
    for r, s in st.items():
        if s['lo'] is None:
            log(f'ub-max: {r}: no ub leaves {min_free} MiB free; left at {step}')
            s['lo'] = step
        if s['ub'] != s['lo']:
            p.set(r, ub=s['lo'])
            redo.append(r)
    p.save()
    if redo:
        log('ub-max: back to the best ub for', redo)
        measure(config, redo)
    return final


def feasible(info, min_free):
    """Loaded, answered and left the margin (a FAILED header's free is only the peak before it died)."""
    return not info['failed'] and info['free'] is not None and info['free'] >= min_free


def per_cell(info, c, np_, host):
    """MiB of KV (main + draft) per cell kept in VRAM, from the measured memory map."""
    cells = max(1, c - np_ * host)
    kv = info['mem'].get('kv', 0) + info['mem'].get('draft', 0)
    return max(kv / cells, 0.001) if kv else 0.1


def c_max(config, rungs, min_free, caps, step):
    p = Preset(config)
    st = {}
    for r in rungs:
        e = p.effective(r)
        unified = e.get('kv-unified', '0').lower() in ('1', 'on', 'true', 'yes')
        np_ = int(e.get('np', '1'))
        st[r] = {'c': int(e['c']), 'np': np_, 'host': int(e.get('n-cpu-kv-cells', '0') or 0),
                 'unit': step if unified else step * np_, 'best': None, 'bad': None, 'cap': caps[r], 'done': False}
    log('c-max: measuring the current state')
    res = measure(config, rungs)
    for rounds in range(12):
        todo = {}
        for r, s in st.items():
            if s['done']:
                continue
            info = res[r]
            free = info['free']
            ok = feasible(info, min_free)
            if ok:
                s['best'] = max(s['best'] or 0, s['c'])
            else:
                s['bad'] = min(s['bad'] or 10 ** 9, s['c'])
            pc = per_cell(info, s['c'], s['np'], s['host'])
            if ok:
                room = int((free - min_free) / pc * 0.9) // s['unit'] * s['unit']
                want = min(s['c'] + room, s['cap'] // s['unit'] * s['unit'])
                if s['bad']:
                    want = min(want, s['bad'] - s['unit'])
            elif info['failed']:     # no memory map to estimate from: 12% less c per round
                want = max(s['unit'], s['c'] - math.ceil(s['c'] * 0.12 / s['unit']) * s['unit'])
                if s['best']:
                    want = max(want, s['best'])
            else:
                over = math.ceil((min_free - (free if free is not None else 0)) / pc / s['unit']) * s['unit']
                want = max(s['unit'], s['c'] - over)
                if s['best']:
                    want = max(want, s['best'])
            if want == s['c'] or (ok and want <= s['c']) or (not ok and s['c'] <= s['unit']):
                s['done'] = True
            else:
                todo[r] = want
        if not todo:
            break
        p = Preset(config)
        for r, c in todo.items():
            p.set(r, c=c)
            st[r]['c'] = c
        p.save()
        log(f'c-max round {rounds + 1}: trying', todo)
        got = measure(config, list(todo))
        res.update(got)
    p = Preset(config)
    redo = []
    for r, s in st.items():
        best = s['best'] or s['c']
        if s['best'] is None:
            log(f'c-max: {r}: no c leaves {min_free} MiB free (smallest tried {s["c"]})')
        if s['c'] != best:
            p.set(r, c=best)
            s['c'] = best
            redo.append(r)
    p.save()
    if redo:
        log('c-max: back to the best c for', redo)
        measure(config, redo)
    return {r: s['c'] for r, s in st.items()}


def slots(config, rungs, min_free, np_fixed, step):
    p = Preset(config)
    trained = {r: trained_ctx(p.effective(r)['model']) for r in rungs}
    npv = {r: np_fixed or max(1, int(p.effective(r)['c']) // trained[r]) for r in rungs}
    active = list(rungs)
    final = {}
    while active:
        p = Preset(config)
        for r in active:
            p.set(r, np=npv[r], c=npv[r] * trained[r])
        p.save()
        log('slots: trying', {r: f'np {npv[r]} c {npv[r] * trained[r]}' for r in active})
        res = measure(config, active)
        nxt = []
        for r in active:
            if res[r]['free'] is not None and res[r]['free'] >= min_free:
                final[r] = (npv[r], npv[r] * trained[r])
            elif np_fixed:
                p = Preset(config)
                p.set(r, **{'kv-unified': 1})
                p.save()
                log(f'slots: {r}: np {npv[r]} x trained does not fit: unified pool, c-max up to {npv[r] * trained[r]}')
                final[r] = (npv[r], c_max(config, [r], min_free, {r: npv[r] * trained[r]}, step)[r])
            elif npv[r] > 1:
                npv[r] -= 1
                nxt.append(r)
            else:
                log(f'slots: {r}: not even one slot of the trained context fits; c-max up to {trained[r]}')
                final[r] = (1, c_max(config, [r], min_free, {r: trained[r]}, step)[r])
        active = nxt
    return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='/opt/llamacpp-config')
    ap.add_argument('--min-free', type=int, default=1024)
    ap.add_argument('command', choices=['measure', 'ub-max', 'c-max', 'slots'])
    ap.add_argument('rungs', nargs='+')
    ap.add_argument('--max', type=int, default=4096)
    ap.add_argument('--step', type=int, default=None)
    ap.add_argument('--cap', default='trained')
    ap.add_argument('--np', type=int, default=None)
    a = ap.parse_args()
    p = Preset(a.config)
    if a.command == 'measure':
        measure(a.config, a.rungs)
    elif a.command == 'ub-max':
        print(ub_max(a.config, a.rungs, a.min_free, a.max, a.step or 512))
    elif a.command == 'c-max':
        caps = {r: trained_ctx(p.effective(r)['model']) if a.cap == 'trained' else
                int(p.effective(r)['c']) if a.cap == 'current' else int(a.cap) for r in a.rungs}
        print(c_max(a.config, a.rungs, a.min_free, caps, a.step or 4096))
    else:
        print(slots(a.config, a.rungs, a.min_free, a.np, a.step or 4096))


if __name__ == '__main__':
    main()
