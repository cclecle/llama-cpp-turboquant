#!/usr/bin/env python3
# ini_edit.py [--config /opt/llamacpp-config] <command> ...
#   drop  GROUP/rung...                    remove each rung: its [section], its keys and the comment lines directly above
#                                          it (the "; @vram" header included), plus the blank line that separated it
#   set   GROUP/rung key=value...          set keys in the rung's own section (value "-" removes the key); c / np / ub
#                                          also match their long names (ctx-size, parallel, ubatch-size); a new key goes
#                                          right after np (or at the end of the section)
#   copy  GROUP/src GROUP/dst [key=value...]  dst becomes an exact copy of src's keys (a new section if dst does not
#                                          exist), then the key=value overrides (np=2 ...); one comment line says so
#   show  GROUP/rung...                    the rung's effective values (main.ini [*] defaults + its own section)
# Also importable (rung_fit.py): Preset(config).
import argparse, glob, os, re, sys

ALIASES = {'ctx-size': 'c', 'parallel': 'np', 'ubatch-size': 'ub', 'batch-size': 'b'}
HEADER = re.compile(r'^\s*\[(.+?)\]\s*$')
KEYVAL = re.compile(r'^(\s*)([A-Za-z0-9-]+)(\s*=\s*)(.*?)(\s+;.*)?$')


def canon(k):
    return ALIASES.get(k, k)


class IniFile:
    """One preset file as a list of lines; sections found by their header line."""
    def __init__(self, path):
        self.path = path
        self.lines = open(path).read().split('\n')

    def save(self):
        open(self.path, 'w').write('\n'.join(self.lines))

    def headers(self):
        return [(i, HEADER.match(l).group(1)) for i, l in enumerate(self.lines) if HEADER.match(l)]

    def block_start(self, h):
        """First line of the comment block directly above header line h (no blank line in between)."""
        b = h
        while b > 0 and self.lines[b - 1].lstrip().startswith(';'):
            b -= 1
        return b

    def span(self, name):
        """(block start, body end exclusive) of a rung: comment block + header + keys up to the next block."""
        hs = self.headers()
        for n, (h, nm) in enumerate(hs):
            if nm == name:
                end = self.block_start(hs[n + 1][0]) if n + 1 < len(hs) else len(self.lines)
                return self.block_start(h), h, end
        raise KeyError(name)

    def has(self, name):
        return any(nm == name for _, nm in self.headers())

    def body(self, name):
        _, h, end = self.span(name)
        while end > h + 1 and self.lines[end - 1].strip() == '':
            end -= 1
        return h + 1, end          # key lines of the section: [first, end)

    def values(self, name):
        a, b = self.body(name)
        out = {}
        for l in self.lines[a:b]:
            m = KEYVAL.match(l)
            if m and not l.lstrip().startswith(';'):
                out[canon(m.group(2))] = m.group(4).strip()
        return out

    def drop(self, name):
        start, _, end = self.span(name)
        del self.lines[start:end]
        if start == len(self.lines) and start > 0 and self.lines[start - 1].strip() == '':
            pass               # a last rung dropped: the file keeps its final blank line
        return True

    def copy_rung(self, src, dst, note):
        """Make [dst] an exact copy of [src]'s keys: replaces dst's comment block and keys (a new section goes at the
        end of the file); one comment line says where it came from. The "; @vram" header is not copied."""
        a, b = self.body(src)
        new = [f'; {note}', f'[{dst}]'] + self.lines[a:b] + ['']
        if self.has(dst):
            start, _, end = self.span(dst)
            self.lines[start:end] = new
        else:
            while self.lines and self.lines[-1].strip() == '':
                self.lines.pop()
            self.lines += [''] + new

    def set(self, name, key, value):
        a, b = self.body(name)
        for i in range(a, b):
            m = KEYVAL.match(self.lines[i])
            if m and not self.lines[i].lstrip().startswith(';') and canon(m.group(2)) == canon(key):
                if value == '-':
                    del self.lines[i]
                else:
                    self.lines[i] = f'{m.group(1)}{m.group(2)}{m.group(3)}{value}{m.group(5) or ""}'
                return
        if value == '-':
            return
        at = b
        for i in range(a, b):
            m = KEYVAL.match(self.lines[i])
            if m and not self.lines[i].lstrip().startswith(';') and canon(m.group(2)) == 'np':
                at = i + 1
        self.lines.insert(at, f'{key} = {value}')


class Preset:
    """All preset files of a config dir: find a rung by GROUP/name, edit it, read its effective values."""
    def __init__(self, config='/opt/llamacpp-config'):
        self.config = config
        self.files = {}

    def file_of(self, group, name):
        for f in sorted(glob.glob(os.path.join(self.config, group, '*.ini'))):
            if os.path.basename(f) == 'main.ini':
                continue
            ini = self.files.setdefault(f, IniFile(f))
            if ini.has(name):
                return ini
        raise KeyError(f'{group}/{name}')

    def defaults(self, group):
        ini = self.files.setdefault(os.path.join(self.config, group, 'main.ini'),
                                    IniFile(os.path.join(self.config, group, 'main.ini')))
        a, b = ini.body('*')
        return {canon(m.group(2)): m.group(4).strip() for l in ini.lines[a:b]
                if (m := KEYVAL.match(l)) and not l.lstrip().startswith(';')}

    def effective(self, rung):
        group, name = rung.split('/', 1)
        return {**self.defaults(group), **self.file_of(group, name).values(name)}

    def set(self, rung, **kv):
        group, name = rung.split('/', 1)
        ini = self.file_of(group, name)
        for k, v in kv.items():
            ini.set(name, k.replace('_', '-'), str(v))

    def drop(self, rung):
        group, name = rung.split('/', 1)
        self.file_of(group, name).drop(name)

    def copy(self, src, dst, **overrides):
        """GROUP/src -> GROUP/dst (same preset file), then the overrides (np=2 ...) on the copy."""
        group, sname = src.split('/', 1)
        dname = dst.split('/', 1)[1]
        ini = self.file_of(group, sname)
        extra = ' '.join(f'{k}={v}' for k, v in overrides.items())
        ini.copy_rung(sname, dname, f'copy of {sname}' + (f' with {extra}' if extra else ''))
        self.set(dst, **overrides)

    def save(self):
        for ini in self.files.values():
            ini.save()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='/opt/llamacpp-config')
    ap.add_argument('command', choices=['drop', 'set', 'show', 'copy'])
    ap.add_argument('rung', nargs='+')
    a = ap.parse_args()
    p = Preset(a.config)
    if a.command == 'copy':
        p.copy(a.rung[0], a.rung[1], **dict(kv.split('=', 1) for kv in a.rung[2:]))
        p.save()
        return 0
    if a.command == 'set':
        rung, kvs = a.rung[0], a.rung[1:]
        p.set(rung, **dict(kv.split('=', 1) for kv in kvs))
    for rung in a.rung if a.command != 'set' else []:
        if a.command == 'drop':
            p.drop(rung)
            print('dropped', rung)
        else:
            print(rung, p.effective(rung))
    p.save()


if __name__ == '__main__':
    sys.exit(main())
