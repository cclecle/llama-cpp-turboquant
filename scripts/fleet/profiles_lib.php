<?php
// profiles_lib.php - what profiles.php and profiles_ext.php share: reading the presets of /opt/llamacpp-config
// (SINGLEGPU, DUALGPU) merged like the router does (the folder's main.ini [*] block, then the rung's own section,
// then a same-named section of main.ini: main.ini wins per key), the "; @vram" header scripts/fleet/vram_measure.py
// writes above each rung, the model files (quant, size, trained context) and the rung sort order.
// Deployed next to the pages in /var/www/html.
declare(strict_types=1);

const CONFIG_DIR = '/opt/llamacpp-config';
// the user's comments: {"rung:GROUP/rung" | "file:GROUP/file.ini": {"text": ..., "updated": "YYYY-mm-dd HH:MM:SS"}},
// written by
// profiles_comment.php (the web server's user owns the directory); every save is also appended to comments.log
const COMMENTS_DIR = '/var/lib/llamacpp-profiles';
const COMMENTS_FILE = COMMENTS_DIR . '/comments.json';
const COMMENTS_LOG = COMMENTS_DIR . '/comments.log';
const EDITS_FILE = COMMENTS_DIR . '/edits.json';
const EDITS_LOG = COMMENTS_DIR . '/edits.log';
const TIME_FORMAT = 'Y-m-d H:i:s';
const ALIASES = ['ctx-size' => 'c', 'parallel' => 'np', 'ubatch-size' => 'ub', 'batch-size' => 'b'];
const GROUPS = ['SINGLEGPU', 'DUALGPU'];

// [section => [key => value]] of one .ini file; ";" comments, "include" lines ignored. The last "; @vram ..." line
// (vram_measure.py) and the last "; @bench ..." line (bench_run.py) before a [section] are kept as the section's
// '@vram' and '@bench' values (null when there is none).
function parseIni(string $path): array
{
    $sections = [];
    $cur = null;
    $headers = ['@vram' => null, '@bench' => null];
    foreach (file($path, FILE_IGNORE_NEW_LINES) ?: [] as $raw) {
        if (preg_match('/^;\s*(@vram|@bench)\s+(.*)$/', $raw, $m)) {
            $headers[$m[1]] = trim($m[2]);
            continue;
        }
        $line = trim(preg_replace('/\s;.*$/', '', $raw));
        if (preg_match('/^\[(.+)\]$/', $line, $m)) {
            $cur = $m[1];
            $sections[$cur] ??= [];
            $sections[$cur] = $headers + $sections[$cur];
            $headers = ['@vram' => null, '@bench' => null];
            continue;
        }
        if ($line === '' || $line[0] === ';' || $line[0] === '#') {
            continue;
        }
        if ($cur === null || !str_contains($line, '=')) {
            continue;
        }
        [$k, $v] = array_map('trim', explode('=', $line, 2));
        $sections[$cur][ALIASES[$k] ?? $k] = $v;
    }
    return $sections;
}

// [group => [file name => [rung name => ['r' => merged values, 'own' => the rung's own section]]]], files in natural
// order, rungs in rungSortKey order
function presetTables(): array
{
    $tables = [];
    foreach (GROUPS as $group) {
        $dir = CONFIG_DIR . '/' . $group;
        $main = is_file("$dir/main.ini") ? parseIni("$dir/main.ini") : [];
        $defaults = $main['*'] ?? [];
        $files = glob("$dir/*.ini") ?: [];
        sort($files, SORT_NATURAL | SORT_FLAG_CASE);
        foreach ($files as $file) {
            $rungs = basename($file) === 'main.ini' ? [] : array_diff_key(parseIni($file), ['*' => 1]);
            uksort($rungs, fn(string $a, string $b): int => rungSortKey($a) <=> rungSortKey($b));
            foreach ($rungs as $name => $own) {
                $tables[$group][basename($file)][$name] = ['r' => array_merge($defaults, $own, $main[$name] ?? []),
                                                           'own' => $own];
            }
        }
    }
    return $tables;
}

class CommentStoreException extends RuntimeException
{
}

function loadJson(string $file): array
{
    $json = @file_get_contents($file);
    $data = $json === false ? [] : json_decode($json, true);
    return is_array($data) ? $data : [];
}

// set (or, with a null entry, remove) one key of a JSON file under an exclusive lock and append the change to its
// log (one JSON line: time, key, what was saved); returns the entry
function storeEntry(string $file, string $log, string $key, ?array $entry, array $logged): ?array
{
    $f = fopen($file, 'c+');
    if ($f === false || !flock($f, LOCK_EX)) {
        throw new CommentStoreException('cannot lock ' . $file);
    }
    $data = json_decode(stream_get_contents($f) ?: '{}', true) ?: [];
    if ($entry === null) {
        unset($data[$key]);
    } else {
        $data[$key] = $entry;
    }
    ksort($data, SORT_NATURAL | SORT_FLAG_CASE);
    ftruncate($f, 0);
    rewind($f);
    fwrite($f, json_encode($data, JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE) . "\n");
    fflush($f);
    flock($f, LOCK_UN);
    fclose($f);
    file_put_contents($log, json_encode(['at' => date(TIME_FORMAT), 'key' => $key] + $logged,
        JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE) . "\n", FILE_APPEND | LOCK_EX);
    return $entry;
}

function loadComments(): array
{
    return loadJson(COMMENTS_FILE);
}

// set (or, with an empty text, remove) one comment; the saved entry, null if removed
function saveComment(string $key, string $text): ?array
{
    $entry = trim($text) === '' ? null : ['text' => $text, 'updated' => date(TIME_FORMAT)];
    return storeEntry(COMMENTS_FILE, COMMENTS_LOG, $key, $entry, ['text' => $text]);
}

// the values a rung can be edited on profiles.php, with their input type; the edits are PENDING: recorded in
// edits.json as {"rung:GROUP/name": {"values": {key: new value, "" = remove the key}, "updated": ...}} for the
// reviewer to apply to the presets (never applied automatically)
const EDITABLE = [
    'model' => ['label' => 'model file', 'type' => 'text'],
    'np' => ['label' => 'np (slots)', 'type' => 'num'],
    'kv-unified' => ['label' => 'kv unified', 'type' => 'select', 'options' => ['', '0', '1']],
    'c' => ['label' => 'c (total ctx)', 'type' => 'num'],
    'n-cpu-kv-cells' => ['label' => 'host KV cells (n-cpu-kv-cells, per slot)', 'type' => 'num'],
    'spec-draft-cpu-kv-cells' => ['label' => 'draft KV in host RAM', 'type' => 'select', 'options' => ['', 'on']],
    'b' => ['label' => 'b (batch-size; ub is clamped to it)', 'type' => 'num'],
    'ub' => ['label' => 'ub', 'type' => 'num'],
    'temp' => ['label' => 'temp', 'type' => 'decimal'],
    'spec-type' => ['label' => 'spec-type', 'type' => 'text'],
];

function loadEdits(): array
{
    return loadJson(EDITS_FILE);
}

// APPLY jobs (scripts/fleet/apply_pending.py, run as root): a job holds an exclusive flock on job.lock for as long as
// it runs, so "running" is read from the lock itself and a crashed job cannot leave the page stuck; its progress is
// in jobs/<id>.json
const JOB_LOCK = COMMENTS_DIR . '/job.lock';
const JOBS_DIR = COMMENTS_DIR . '/jobs';

function jobRunning(): bool
{
    $f = @fopen(JOB_LOCK, 'r');
    if ($f === false) {
        return false;
    }
    $free = flock($f, LOCK_SH | LOCK_NB);
    if ($free) {
        flock($f, LOCK_UN);
    }
    fclose($f);
    return !$free;
}

// the status file of a job id (16 hex digits), [] while the job has not written it yet
function readJob(string $id): array
{
    return preg_match('/^[0-9a-f]{16}$/', $id) === 1 ? loadJson(JOBS_DIR . '/' . $id . '.json') : [];
}

// the most recently written job status, [] when there is none
function latestJob(): array
{
    $files = glob(JOBS_DIR . '/*.json') ?: [];
    usort($files, fn(string $a, string $b): int => filemtime($b) <=> filemtime($a));
    return $files === [] ? [] : loadJson($files[0]);
}

function validEditValue(string $key, string $value): bool
{
    $def = EDITABLE[$key] ?? null;
    if ($def === null || strlen($value) > 400 || preg_match('/[\r\n]/', $value)) {
        return false;
    }
    return match ($def['type']) {
        'num' => preg_match('/^\d*$/', $value) === 1,
        'decimal' => preg_match('/^(\d+(\.\d+)?)?$/', $value) === 1,
        'select' => in_array($value, $def['options'], true),
        default => true,
    };
}

// the editable values of a merged rung as strings ('' = key absent)
function editableValues(array $r): array
{
    $out = [];
    foreach (array_keys(EDITABLE) as $k) {
        $out[$k] = (string) ($r[$k] ?? '');
    }
    return $out;
}

// a merged rung with pending values applied ('' removes the key)
function applyEdits(array $r, array $values): array
{
    foreach ($values as $k => $v) {
        if ($v === '') {
            unset($r[$k]);
        } else {
            $r[$k] = (string) $v;
        }
    }
    return $r;
}

// save the pending values of a rung (only keys that differ from its current value; none = nothing pending)
function saveEdit(string $key, array $current, array $values): ?array
{
    $changed = array_filter($values, fn($v, $k): bool => ($current[$k] ?? '') !== $v, ARRAY_FILTER_USE_BOTH);
    $entry = $changed === [] ? null : ['values' => $changed, 'updated' => date(TIME_FORMAT)];
    return storeEntry(EDITS_FILE, EDITS_LOG, $key, $entry, ['values' => $changed]);
}

// 'rung:GROUP/name' -> the merged values of that rung, null when it is not in the presets
function findRung(string $key): ?array
{
    [$kind, $rest] = array_pad(explode(':', $key, 2), 2, '');
    [$group, $name] = array_pad(explode('/', $rest, 2), 2, '');
    foreach (presetTables()[$group] ?? [] as $rungs) {
        if ($kind === 'rung' && isset($rungs[$name])) {
            return $rungs[$name]['r'];
        }
    }
    return null;
}

// "rung:GROUP/rung name" or "file:GROUP/file.ini" of the current presets
function knownKey(string $key): bool
{
    [$kind, $rest] = array_pad(explode(':', $key, 2), 2, '');
    [$group, $name] = array_pad(explode('/', $rest, 2), 2, '');
    return $kind === 'file' ? isset((presetTables()[$group] ?? [])[$name]) : findRung($key) !== null;
}

// the editable display cells of a rung, in column order (strings); profiles.php shows them from the pending values
// and in bold where they differ from the current ones
function rowCells(array $r): array
{
    return [
        'quant' => quantCell($r['model'] ?? null),
        'kvq' => ($r['cache-type-k'] ?? 'f16') . '/' . ($r['cache-type-v'] ?? 'f16'),
        'mtp' => str_contains($r['spec-type'] ?? '', 'draft-mtp') ? 'yes' : 'no',
        'np' => $r['np'] ?? '',
        'unified' => isOn($r['kv-unified'] ?? null) ? 'yes' : 'no',
        'trained' => trainedCtx($r['model'] ?? null),
        'c' => $r['c'] ?? '',
        'total' => slotCtx($r, false),
        'vram' => slotCtx($r, true),
        'host' => hostKvCell($r),
        'b' => $r['b'] ?? '',
        'ub' => $r['ub'] ?? '',
        'temp' => $r['temp'] ?? '',
    ];
}

// does the rung load a vision projector? (an mmproj file and no "no-mmproj")
function hasVision(array $r): bool
{
    return ($r['mmproj'] ?? '') !== '' && !isOn($r['no-mmproj'] ?? null);
}

// where the MoE experts live, in a few words: tiered (hot set in VRAM + cache slots), some layers on the CPU, all on the
// CPU, hybrid; '' for a model whose experts all sit on the GPU
function expertsCell(array $r): string
{
    $ot = $r['ot'] ?? '';
    $out = [];
    if (str_contains($ot, '_TIERED')) {
        $out[] = 'tiered' . (($r['moe-cache-slots'] ?? '') !== '' ? ', ' . $r['moe-cache-slots'] . ' cache slots' : '');
        if (preg_match('/(\d+(?:\.\d+)?)g[-_.]/', basename($r['moe-hot-experts'] ?? ''), $m)) {
            $out[] = $m[1] . ' GB hot';
        }
    } elseif (preg_match('/ffn_[^=]*exps[^=]*=CPU/', $ot)) {
        $out[] = preg_match('/blk\\\\\.\(([0-9|]+)\)/', $ot, $m) ? count(explode('|', $m[1])) . ' layers on CPU' : 'all on CPU';
    }
    if ((int) ($r['n-cpu-moe'] ?? 0) > 0) {
        $out[] = $r['n-cpu-moe'] . ' layers on CPU (n-cpu-moe)';
    }
    if (isOn($r['cpu-moe'] ?? null)) {
        $out[] = 'all on CPU (cpu-moe)';
    }
    if (isOn($r['moe-hybrid'] ?? null)) {
        $out[] = 'hybrid';
    }
    return implode(', ', $out);
}

// the speculative decoding of a rung: its spec-type, commas as spaces so the cell wraps (the draft head, "md", is the
// MTP / DFlash / EAGLE file the type names)
function specCell(array $r): string
{
    return trim(str_replace(',', ' ', $r['spec-type'] ?? ''));
}

// the cells profiling.php shows besides rowCells: spec decoding, its draft length, vision, split mode, experts
function perfCells(array $r): array
{
    return [
        'spec' => specCell($r),
        'draft' => $r['spec-draft-n-max'] ?? '',
        'vision' => hasVision($r) ? 'yes' : 'no',
        'split' => $r['split-mode'] ?? '',
        'experts' => expertsCell($r),
    ];
}

// one <td> of rowCells: the pending value in bold (title = the current one) when it differs
function diffCell(array $cur, array $new, string $k, string $class = '', string $title = ''): string
{
    $txt = h((string) $new[$k]);
    $inner = $cur[$k] !== $new[$k] ? '<b title="now: ' . h((string) $cur[$k]) . '">' . $txt . '</b>' : $txt;
    return '<td' . ($class !== '' ? ' class="' . $class . '"' : '') . ($title !== '' ? ' title="' . h($title) . '"' : '') . '>' . $inner . '</td>';
}

function isOn(?string $v): bool
{
    return $v !== null && in_array(strtolower($v), ['on', 'true', '1', 'yes'], true);
}

// cells of KV per slot (c / np), all of it or only the part kept in VRAM
function slotCtx(array $r, bool $vramOnly): string
{
    if (!isset($r['c'])) {
        return '';
    }
    $np = max(1, (int) ($r['np'] ?? 1));
    $host = $vramOnly ? (int) ($r['n-cpu-kv-cells'] ?? 0) : 0;
    return number_format(max(0, intdiv((int) $r['c'], $np) - $host));
}

// "<n-cpu-kv-cells> (<spec-draft-cpu-kv-cells yes/no>)": KV cells kept in host RAM, and whether the draft's KV is
// too; '' when the rung keeps no KV in host RAM
function hostKvCell(array $r): string
{
    $cells = $r['n-cpu-kv-cells'] ?? '';
    $draft = isOn($r['spec-draft-cpu-kv-cells'] ?? null);
    if ($cells === '' && !$draft) {
        return '';
    }
    return trim($cells . ' (' . ($draft ? 'yes' : 'no') . ')');
}

// a "; @vram <date> [<HH:MM>] <build> load=a[/b] peak=a[/b] free=a[/b] [mem k=v ...] [FAILED what]" header, split into its
// fields; 'mem' = [part => MiB] (the memory map)
function vramInfo(?string $s): array
{
    $info = ['when' => '', 'build' => '', 'via' => '', 'load' => '', 'peak' => '', 'free' => '', 'failed' => '', 'mem' => []];
    if ($s === null) {
        return $info;
    }
    [$main, $failed] = array_pad(explode(' FAILED ', $s, 2), 2, '');
    [$main, $mem] = array_pad(explode(' mem ', $main, 2), 2, '');
    $words = explode(' ', $main);
    // "<date> [<HH:MM>] <build>": the time is there from the 2026-10-14 runs on
    $n = preg_match('/^\d{2}:\d{2}$/', $words[1] ?? '') === 1 ? 3 : 2;
    $info['when'] = implode(' ', array_slice($words, 0, $n - 1));
    $info['build'] = $words[$n - 1] ?? '';
    foreach (array_slice($words, $n) as $w) {
        [$k, $v] = array_pad(explode('=', $w, 2), 2, '');
        $info[$k] = $v;
    }
    foreach (array_filter(explode(' ', $mem)) as $w) {
        [$k, $v] = array_pad(explode('=', $w, 2), 2, '');
        $info['mem'][$k] = $v;
    }
    $info['failed'] = $failed;
    return $info;
}

// a "; @bench <date> <HH:MM> <build> pct=25 par=4 img=1 ptok=16384 gen=256 pp=1834 tg=45.6 tgsum=170.2 [FAILED what]" header
// (bench_run.py) split into its fields: pct, par, img, ptok, gen, pp, tg, tgsum ('' when absent), when, build, failed
function benchInfo(?string $s): array
{
    $info = ['when' => '', 'build' => '', 'pct' => '', 'par' => '', 'img' => '', 'ptok' => '', 'gen' => '', 'pp' => '',
             'tg' => '', 'tgsum' => '', 'failed' => ''];
    if ($s === null) {
        return $info;
    }
    [$main, $failed] = array_pad(explode(' FAILED ', $s, 2), 2, '');
    $words = explode(' ', $main);
    $info['when'] = implode(' ', array_slice($words, 0, 2));
    $info['build'] = $words[2] ?? '';
    foreach (array_slice($words, 3) as $w) {
        [$k, $v] = array_pad(explode('=', $w, 2), 2, '');
        if (array_key_exists($k, $info)) {
            $info[$k] = $v;
        }
    }
    $info['failed'] = $failed;
    return $info;
}

// what a benchmark did, in a few words: "25% of the slot, 16,384 tok, 4 at once, + image"
function benchTest(array $b): string
{
    if ($b['when'] === '') {
        return '';
    }
    return $b['pct'] . '% of the slot' . ($b['ptok'] !== '' ? ', ' . number_format((int) $b['ptok']) . ' tok' : '')
        . (ctype_digit($b['par']) && $b['par'] !== '1' ? ', ' . $b['par'] . ' at once' : '')
        . ($b['img'] === '1' ? ', + image' : '')
        . ($b['gen'] !== '' ? ', ' . $b['gen'] . ' generated' : '');
}

// the global bench settings (the sticky header of every page): the prompt is pct % of the context per slot, with an
// image (vision rungs only), every slot filled at the same time; kept in the store beside the comments, written by
// profiles_settings.php and read again by apply_pending.py (as root) when a bench job starts
const SETTINGS_FILE = COMMENTS_DIR . '/settings.json';
const SETTINGS_DEFAULT = ['pct' => 25, 'image' => true, 'parallel' => true, 'slots' => 0, 'gen' => 256];
const GEN_LENGTHS = [256, 512, 1024, 2048, 4096, 8192, 16384];

// a settings array from untrusted input -> the checked settings, null when it is not valid; slots = the most requests
// sent at once when parallel (0 = every slot of the rung), absent = 0; gen = the most tokens each request may
// generate (one of GEN_LENGTHS), absent = 256
function checkedSettings($in): ?array
{
    $slots = is_array($in) ? ($in['slots'] ?? 0) : 0;
    $gen = is_array($in) ? ($in['gen'] ?? 256) : 256;
    if (!is_array($in) || !is_int($in['pct'] ?? null) || $in['pct'] < 1 || $in['pct'] > 90
        || !is_bool($in['image'] ?? null) || !is_bool($in['parallel'] ?? null) || !is_int($slots) || $slots < 0 || $slots > 64 || !in_array($gen, GEN_LENGTHS, true)) {
        return null;
    }
    return ['pct' => $in['pct'], 'image' => $in['image'], 'parallel' => $in['parallel'], 'slots' => $slots, 'gen' => $gen];
}

function loadSettings(): array
{
    return checkedSettings(loadJson(SETTINGS_FILE)) ?? SETTINGS_DEFAULT;
}

function saveSettings(array $settings): void
{
    if (file_put_contents(SETTINGS_FILE, json_encode($settings, JSON_PRETTY_PRINT) . "\n", LOCK_EX) === false) {
        throw new CommentStoreException('cannot write ' . SETTINGS_FILE);
    }
}

// the tooltip of a measured-time cell: the build, and that the benchmark (not the lighter probe) measured it
function vramTitle(array $v): string
{
    return $v['build'] === '' ? '' : $v['build'] . ($v['via'] === 'bench' ? ' - measured during the speed benchmark' : '');
}

// red below 750 MiB free on any card, orange below 1 GiB (the rung-sizing margins)
function freeClass(string $free): string
{
    if ($free === '') {
        return '';
    }
    $min = min(array_map('intval', explode('/', $free)));
    if ($min < 750) {
        return 'bad';
    }
    return $min < 1024 ? 'warn' : '';
}

// sort key of a rung name "family:TAG:TAG...", tags in any order: group (:SHQ, :SHQ:VISION, plain, :VISION, :HQ,
// :HQ:VISION), then other tags (e.g. CODE), family, then size from XL down to XS (no size first)
function rungSortKey(string $name): array
{
    $parts = explode(':', $name);
    $family = array_shift($parts);
    $tags = array_map('strtoupper', $parts);
    $sizes = ['XL' => 0, 'L' => 1, 'M' => 2, 'S' => 3, 'XS' => 4];
    $size = -1;
    $quality = 1;   // plain
    $vision = 0;
    $other = [];
    foreach ($tags as $t) {
        if (isset($sizes[$t])) {
            $size = $sizes[$t];
        } elseif ($t === 'SHQ' || $t === 'HQ') {
            $quality = $t === 'SHQ' ? 0 : 2;
        } elseif ($t === 'VISION') {
            $vision = 1;
        } else {
            $other[] = $t;
        }
    }
    sort($other);
    return [$quality * 2 + $vision, implode(':', $other), $family, $size, $name];
}

// GGUF metadata reader, just enough for "<arch>.context_length" (the trained context); stops at that key, so the
// big tokenizer arrays further on are never read. Value sizes by GGUF type id; 8 = string, 9 = array.
const GGUF_SIZES = [0 => 1, 1 => 1, 2 => 2, 3 => 2, 4 => 4, 5 => 4, 6 => 4, 7 => 1, 10 => 8, 11 => 8, 12 => 8];

function ggufU64($f): int
{
    return unpack('P', fread($f, 8))[1];
}

function ggufStr($f): string
{
    $n = ggufU64($f);
    return $n > 0 ? fread($f, $n) : '';
}

function ggufSkip($f, int $type): void
{
    if ($type === 8) {
        fseek($f, ggufU64($f), SEEK_CUR);
    } elseif ($type === 9) {
        $sub = unpack('V', fread($f, 4))[1];
        $n = ggufU64($f);
        if ($sub === 8) {
            for ($i = 0; $i < $n; $i++) {
                fseek($f, ggufU64($f), SEEK_CUR);
            }
        } else {
            fseek($f, $n * (GGUF_SIZES[$sub] ?? 0), SEEK_CUR);
        }
    } else {
        fseek($f, GGUF_SIZES[$type] ?? 0, SEEK_CUR);
    }
}

function ggufInt($f, int $type): ?int
{
    $formats = [4 => ['V', 4], 5 => ['l', 4], 10 => ['P', 8], 11 => ['q', 8]];
    if (!isset($formats[$type])) {
        ggufSkip($f, $type);
        return null;
    }
    [$fmt, $size] = $formats[$type];
    return unpack($fmt, fread($f, $size))[1];
}

// "<arch>.context_length" of an open GGUF file positioned after its magic, '' when absent
function ggufContextLength($f): string
{
    fread($f, 4);           // version
    ggufU64($f);            // tensor count
    $nKv = ggufU64($f);
    $arch = null;
    for ($i = 0; $i < $nKv && !feof($f); $i++) {
        $key = ggufStr($f);
        $type = unpack('V', fread($f, 4))[1];
        if ($key === 'general.architecture' && $type === 8) {
            $arch = ggufStr($f);
        } elseif ($arch !== null && $key === "$arch.context_length") {
            return (string) (ggufInt($f, $type) ?? '');
        } else {
            ggufSkip($f, $type);
        }
    }
    return '';
}

// trained context of a model file, '' when unreadable or absent; cached per path for this page render only
function trainedCtx(?string $path): string
{
    static $cache = [];
    if ($path !== null && $path !== '' && !array_key_exists($path, $cache)) {
        $cache[$path] = '';
        $f = @fopen($path, 'rb');
        if ($f !== false) {
            if (fread($f, 4) === 'GGUF') {
                $cache[$path] = ggufContextLength($f);
            }
            fclose($f);
        }
    }
    return $cache[$path ?? ''] ?? '';
}

// quant of a model file from its name (no GGUF in use carries it as a string; general.file_type is a number and
// unsloth's UD-Q8_K_XL says 7 = Q8_0): what follows the last '-', after ".gguf" and a "-00001-of-00003" split suffix
function quantOf(?string $path): string
{
    if ($path === null || $path === '') {
        return '';
    }
    $base = preg_replace('/(-\d{5}-of-\d{5})?\.gguf$/i', '', basename($path));
    $dash = strrpos($base, '-');
    return $dash === false ? $base : substr($base, $dash + 1);
}

// size of a model in GB (10^9 bytes, as model pages give it), all shards of a split model summed, '' when missing;
// cached per full path for this page render only
function modelGb(?string $path): string
{
    static $cache = [];
    if ($path === null || $path === '') {
        return '';
    }
    if (!array_key_exists($path, $cache)) {
        $files = [$path];
        if (preg_match('/^(.*)-\d{5}-of-(\d{5})\.gguf$/i', $path, $m)) {
            $files = glob($m[1] . '-*-of-' . $m[2] . '.gguf') ?: [$path];
        }
        $bytes = array_sum(array_map(fn(string $f): int => (int) @filesize($f), $files));
        $cache[$path] = $bytes > 0 ? number_format($bytes / 1e9, 1) : '';
    }
    return $cache[$path];
}

// "<quant> (<size> GB)" of a model file
function quantCell(?string $path): string
{
    $gb = modelGb($path);
    return quantOf($path) . ($gb !== '' ? " ($gb GB)" : '');
}

function h(string $s): string
{
    return htmlspecialchars($s, ENT_QUOTES);
}

const PAGE_CSS = <<<'CSS'
:root {
  --bg: #f3f5f8; --card: #fff; --ink: #1d2430; --muted: #6b7585; --line: #e3e7ee; --line-strong: #c9d0db;
  --head: #f6f8fb; --zebra: #fafbfd; --hover: #eaf1ff; --accent: #2f6fed; --accent-ink: #fff; --ok: #0a7a3d;
  --bad: #fbdada; --bad-ink: #8a1c1c; --warn: #fdebc8; --warn-ink: #7a4b00; --pending: #b35a00;
  --shadow: 0 1px 2px rgba(20, 30, 50, .06), 0 4px 14px rgba(20, 30, 50, .05);
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #12161c; --card: #1a2029; --ink: #e4e9f0; --muted: #8b96a5; --line: #2a3340; --line-strong: #3b4656;
    --head: #202833; --zebra: #1d242e; --hover: #243247; --accent: #5b8def; --accent-ink: #0b1220; --ok: #4cc27f;
    --bad: #5a2626; --bad-ink: #ffb4b4; --warn: #5a4620; --warn-ink: #ffd88a; --pending: #ffb35c;
    --shadow: 0 1px 2px rgba(0, 0, 0, .4);
  }
}
* { box-sizing: border-box; }
body { margin: 0; font: 12px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--ink); background: var(--bg); }
main { padding: 16px 20px 48px; }
h2 { margin: 28px 0 12px; font-size: 12px; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); }
h2::after { content: ""; display: block; height: 1px; margin-top: 6px; background: var(--line-strong); }
.note { margin: 0 0 8px; color: var(--muted); }

/* sticky top bar: page links, the controls of the current page, the job banner */
#top { position: sticky; top: 0; z-index: 10; padding: 0 20px; background: var(--card); border-bottom: 1px solid var(--line); box-shadow: var(--shadow); }
#top .row { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 24px; min-height: 48px; }
#top nav { display: flex; gap: 4px; }
#top nav a, #top nav span { padding: 6px 12px; border-radius: 6px; font-weight: 600; text-decoration: none; color: var(--muted); }
#top nav a:hover { background: var(--hover); color: var(--ink); }
#top nav span.cur { background: var(--accent); color: var(--accent-ink); }
#top .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 16px; margin-left: auto; color: var(--muted); }
#top .controls label { display: inline-flex; align-items: center; gap: 4px; }
#top .controls input[type=number] { width: 4.5em; }
#cfg-state { min-width: 5em; color: var(--ok); font-size: 12px; }
#job-banner { display: none; margin: 0 -20px; padding: 8px 20px; background: var(--warn); color: var(--warn-ink); border-top: 1px solid var(--line); white-space: pre-wrap; }
#job-banner.failed { background: var(--bad); color: var(--bad-ink); }
#job-banner.done { background: #d8f0d0; color: #1c5a1c; }
#job-banner.stopped { background: var(--hover); color: var(--ink); }
#job-banner .job-act { float: right; margin: 0 0 4px 8px; }

/* one card per preset file */
.card { margin: 0 0 20px; overflow: hidden; background: var(--card); border: 1px solid var(--line); border-radius: 10px; box-shadow: var(--shadow); }
.card h3 { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 10px; margin: 0; padding: 10px 14px; font-size: 14px; border-bottom: 1px solid var(--line); }
.card h3 .actions { display: flex; gap: 6px; margin-left: auto; }
.card .cmt-file { padding: 8px 14px; border-bottom: 1px solid var(--line); }
.scroll { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; }
th, td { padding: 4px 5px; border-bottom: 1px solid var(--line); text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
th { background: var(--head); color: var(--muted); font-size: 10px; font-weight: 600; letter-spacing: .02em; line-height: 1.25; text-transform: uppercase; vertical-align: bottom; }
th.wrap { min-width: 3.6em; white-space: normal; }
td:first-child, th:first-child, td.txt, th.txt, td.cmt-cell { text-align: left; }
td.txt, td.name { white-space: normal; }
td.spec { white-space: nowrap; }
tr:last-child > td { border-bottom: 0; }
tr:nth-child(even) > td { background: var(--zebra); }
tr:hover > td:not(.bad):not(.warn) { background: var(--hover); }
tr > td.bad { background: var(--bad); color: var(--bad-ink); }
tr > td.warn { background: var(--warn); color: var(--warn-ink); }
td.failed { color: var(--bad-ink); text-align: left; white-space: normal; max-width: 22em; }
td.yes { color: var(--ok); font-weight: 600; }
td.no { color: var(--muted); }
td b { color: var(--pending); }
td.when { color: var(--muted); }
@keyframes fresh { from { box-shadow: inset 0 0 0 999px rgba(47, 111, 237, .38); } to { box-shadow: inset 0 0 0 999px rgba(47, 111, 237, 0); } }
tr.fresh > td { animation: fresh 3s ease-out; }

/* a rung's name: family, then its tags as chips; its buttons on the right */
.rcell { display: flex; align-items: center; justify-content: space-between; gap: 6px; min-width: 19em; }
.rcell > span:first-child { white-space: nowrap; }
.rbtns { display: flex; flex-shrink: 0; gap: 4px; }
.fam { font-weight: 600; }
.tag { display: inline-block; margin-left: 3px; padding: 0 6px; border-radius: 999px; background: var(--line); color: var(--ink); font-size: 10px; font-weight: 600; line-height: 16px; }
.tag.shq { background: #ead9ff; color: #5b2a9e; }
.tag.hq { background: #d6e4ff; color: #1f4fb0; }
.tag.vision { background: #d3f1e0; color: #116b3a; }
.chip { display: inline-block; margin: 1px 3px 1px 0; padding: 0 5px; border-radius: 4px; background: var(--line); font: 10px/16px ui-monospace, Consolas, monospace; }
.chip.mtp { background: #d3f1e0; color: #116b3a; }

button { padding: 3px 9px; border: 1px solid var(--line-strong); border-radius: 6px; background: var(--card); color: var(--ink); font: inherit; font-size: 11px; cursor: pointer; }
button:hover:not(:disabled) { border-color: var(--accent); background: var(--hover); }
button:disabled { opacity: .4; cursor: default; }
td button { padding: 0 6px; font-size: 10px; line-height: 16px; }
button.apply-btn, button.bench-btn { border-color: var(--accent); background: var(--accent); color: var(--accent-ink); }
button.apply-btn:hover:not(:disabled), button.bench-btn:hover:not(:disabled) { background: var(--accent); filter: brightness(1.1); }
dialog { width: 42em; max-width: 92vw; padding: 16px; border: 1px solid var(--line-strong); border-radius: 12px; background: var(--card); color: var(--ink); box-shadow: 0 12px 40px rgba(0, 0, 0, .3); }
dialog::backdrop { background: rgba(10, 15, 25, .45); }
dialog textarea { width: 100%; height: 14em; font: 13px ui-monospace, Consolas, monospace; background: var(--card); color: var(--ink); border: 1px solid var(--line-strong); border-radius: 6px; }
dialog .buttons { margin-top: 10px; text-align: right; }
input, select { padding: 3px 6px; border: 1px solid var(--line-strong); border-radius: 6px; background: var(--card); color: var(--ink); font: inherit; }
CSS;

// a rung name "family:TAG:TAG" as the family in bold and one chip per tag (the quality and vision tags coloured)
function rungName(string $name): string
{
    $parts = explode(':', $name);
    $out = '<span class="fam">' . h(array_shift($parts)) . '</span>';
    foreach ($parts as $tag) {
        $class = in_array(strtoupper($tag), ['SHQ', 'HQ', 'VISION'], true) ? ' ' . strtolower($tag) : '';
        $out .= '<span class="tag' . $class . '">' . h($tag) . '</span>';
    }
    return $out;
}

// the spec-type of a rung as one chip per speculative method (MTP in green)
function specChips(string $specType): string
{
    $out = '';
    foreach (array_filter(array_map('trim', explode(',', $specType))) as $method) {
        $out .= '<span class="chip' . (str_contains($method, 'mtp') ? ' mtp' : '') . '">' . h($method) . '</span>';
    }
    return $out;
}

// the CSS class of a yes / no cell value (coloured by the page's stylesheet)
function ynClass(string $v): string
{
    return $v === 'yes' ? 'yes' : ($v === 'no' ? 'no' : '');
}

// the sticky top bar of every page: the links between the pages ($active = the current page's file name), then the
// controls of THAT page ($controls, ready HTML: each page puts there what only it uses), then the banner of the running
// job (behaviour in profiles_common.js, include it at the end of the page)
function pageHeader(string $active, string $controls = ''): string
{
    $pages = ['profiles.php' => 'rungs', 'profiling.php' => 'profiling', 'profiles_ext.php' => 'memory map'];
    $nav = '';
    foreach ($pages as $file => $title) {
        $nav .= $file === $active ? '<span class="cur">' . h($title) . '</span>' : '<a href="' . h($file) . '">' . h($title) . '</a>';
    }
    return '<div id="top"><div class="row"><nav>' . $nav . '</nav>'
        . ($controls !== '' ? '<div class="controls">' . $controls . '</div>' : '')
        . '</div><div id="job-banner"></div></div>';
}

// the <option>s of the generation length (256, 512, 1k ... 16k), the saved one selected
function benchGenOptions(int $selected): string
{
    $out = '';
    foreach (GEN_LENGTHS as $n) {
        $label = $n >= 1024 ? ($n / 1024) . 'k' : (string) $n;
        $out .= '<option value="' . $n . '"' . ($n === $selected ? ' selected' : '') . '>' . $label . '</option>';
    }
    return $out;
}

// the global bench settings, as controls of the profiling page's top bar: the prompt is pct % of the rung's context per
// slot; the image goes to vision rungs only; parallel fills every slot at the same time (one request when off)
function benchControls(): string
{
    $s = loadSettings();
    return '<span title="Used by every BENCH button: the prompt is this % of the rung\'s context per slot; the image is sent to vision rungs only; parallel fills every slot at the same time (one request when off).">bench prompt</span>'
        . '<input type="number" id="cfg-pct" min="1" max="90" value="' . $s['pct'] . '">% of the context per slot'
        . '<label><input type="checkbox" id="cfg-image"' . ($s['image'] ? ' checked' : '') . '> image</label>'
        . '<label><input type="checkbox" id="cfg-parallel"' . ($s['parallel'] ? ' checked' : '') . '> parallel</label>'
        . '<label title="The most slots filled at once (a rung with fewer slots uses its own); empty = every slot.">max slots <input type="number" id="cfg-slots" min="1" max="64" placeholder="all" value="' . ($s['slots'] > 0 ? $s['slots'] : '') . '"></label>'
        . '<label title="The most tokens each request may generate; the result shows how many were really generated (a model may stop earlier).">generate <select id="cfg-gen">' . benchGenOptions((int) $s['gen']) . '</select> tokens</label>'
        . '<span id="cfg-state"></span>';
}

// the script tag of profiles_common.js (with its modification time, so a changed script is never served from the cache)
function commonScript(): string
{
    return '<script src="profiles_common.js?v=' . (int) @filemtime(__DIR__ . '/profiles_common.js') . '"></script>';
}

// "key: current -> new" lines of a rung's pending edits (what the APPLY confirmation shows), '' when nothing is pending
function pendingSummary(array $r, array $pending): string
{
    $lines = [];
    foreach ($pending as $k => $v) {
        $lines[] = $k . ': ' . (($r[$k] ?? '') === '' ? '(unset)' : $r[$k]) . ' -> ' . ($v === '' ? '(unset)' : $v);
    }
    return implode("\n", $lines);
}

// does the rung key "rung:GROUP/name" belong to the file key "file:GROUP/file.ini"?
function rungInFile(string $rungKey, string $fileKey): bool
{
    static $tables = null;
    $tables ??= presetTables();
    [$group, $name] = array_pad(explode('/', substr($rungKey, 5), 2), 2, '');
    [$fgroup, $file] = array_pad(explode('/', substr($fileKey, 5), 2), 2, '');
    return $group === $fgroup && isset(($tables[$group][$file] ?? [])[$name]);
}

// the pending edits inside a scope: 'all', 'file:GROUP/file.ini' or 'rung:GROUP/name' -> [rung key => entry]
function pendingInScope(string $scope): array
{
    $out = [];
    foreach (loadEdits() as $key => $entry) {
        $in = $scope === 'all' || $scope === $key || (str_starts_with($scope, 'file:') && rungInFile($key, $scope));
        if ($in && !empty($entry['values'])) {
            $out[$key] = $entry;
        }
    }
    return $out;
}

// a scope the APPLY / UPDATE buttons may use: 'all', a rung or a file of the presets
function scopeKnown(string $scope): bool
{
    return $scope === 'all' || knownKey($scope);
}
