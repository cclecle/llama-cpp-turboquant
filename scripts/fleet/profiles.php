<?php
// profiles.php - one table per preset file of /opt/llamacpp-config (SINGLEGPU, DUALGPU): every rung with its
// quant (from the model file name) and size, KV quant (cache-type-k/v), MTP (draft-mtp in spec-type), np, kv-unified, then the context columns
// together (trained ctx = the model file's <arch>.context_length, raw c, total ctx / slot, VRAM ctx / slot), host KV
// (n-cpu-kv-cells with spec-draft-cpu-kv-cells in brackets), ub and temp, the VRAM measured by
// scripts/fleet/vram_measure.py (its "; @vram" header above each rung) and the user's comment.
// Two kinds of notes are kept in /var/lib/llamacpp-profiles, to be reviewed and applied by hand later:
//  - COMMENT (per rung and per file): a dialog with a text, saved by profiles_comment.php (comments.json);
//  - EDIT (per rung): a dialog with the rung's current values, any of which can be changed, saved by profiles_edit.php
//    (edits.json); a pending value is shown in bold in its cell (the cell shows the pending config, the tooltip the
//    current value; the derived columns follow). The measured columns are those of the current config.
//  - APPLY (per rung, enabled when it has pending edits): profiles_apply.php applies them to the .ini and measures the rung.
// The speed benchmark (pp / tg) is on profiling.php; the memory map of each rung is on profiles_ext.php. Deployed to /var/www/html with profiles_lib.php.
declare(strict_types=1);
require_once __DIR__ . '/profiles_lib.php';
?>
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Preset rungs</title>
<style><?= PAGE_CSS ?>
.cmt { max-width: 40em; text-align: left; white-space: pre-wrap; }
.cmt-file:empty { display: none; }
#values-table td, #values-table th { text-align: left; white-space: normal; }
#values-table input, #values-table select { width: 100%; }
#values-table td.cur { color: var(--muted); word-break: break-all; }
#values-table input.changed, #values-table select.changed { background: var(--warn); font-weight: 600; }
</style>
</head>
<body>
<?php
$comments = loadComments();
$edits = loadEdits();
$tables = presetTables();
// what the bulk buttons act on: the pending edits and the rungs of each file, and of everything
$bulk = ['all' => ['n' => 0, 'rungs' => 0, 'lines' => []]];
foreach ($tables as $g => $fs) {
    foreach ($fs as $f => $rs) {
        $bulk["$g/$f"] = ['n' => 0, 'rungs' => count($rs), 'lines' => []];
        $bulk['all']['rungs'] += count($rs);
        foreach ($rs as $n => $x) {
            $p = $edits["rung:$g/$n"]['values'] ?? [];
            if ($p !== []) {
                $line = $n . ' -> ' . str_replace("\n", '; ', pendingSummary($x['r'], $p));
                foreach (["$g/$f", 'all'] as $k) {
                    $bulk[$k]['n']++;
                    $bulk[$k]['lines'][] = $line;
                }
            }
        }
    }
}
// the controls of this page's top bar: APPLY ALL / UPDATE ALL over every file
$controls = '<span>all files</span>'
    . '<button class="apply-btn" data-key="all" data-summary="' . h(implode("\n", $bulk['all']['lines'])) . '"'
    . ($bulk['all']['n'] === 0 ? ' disabled' : '') . '>APPLY ALL (' . $bulk['all']['n'] . ')</button>'
    . '<button class="apply-btn" data-key="update:all" data-summary="' . $bulk['all']['rungs'] . ' rung(s) of all files">UPDATE ALL ('
    . $bulk['all']['rungs'] . ' rungs)</button>';
?>
<?= pageHeader('profiles.php', $controls) ?>
<main>
<?php foreach ($tables as $group => $files) : ?>
<h2><?= h($group) ?></h2>
    <?php foreach ($files as $file => $rungs) :
        $fileKey = "file:$group/$file";
        ?>
<section class="card">
<h3><?= h($file) ?> <span class="actions"><button class="cmt-btn" data-key="<?= h($fileKey) ?>">COMMENT</button>
<button class="apply-btn" data-key="file:<?= h("$group/$file") ?>" data-summary="<?= h(implode("\n", $bulk["$group/$file"]['lines'])) ?>"<?= $bulk["$group/$file"]['n'] === 0 ? ' disabled' : '' ?>>APPLY ALL (<?= $bulk["$group/$file"]['n'] ?>)</button>
<button class="apply-btn" data-key="update:file:<?= h("$group/$file") ?>" data-summary="<?= $bulk["$group/$file"]['rungs'] ?> rung(s) of <?= h($file) ?>">UPDATE ALL (<?= $bulk["$group/$file"]['rungs'] ?>)</button></span></h3>
<div class="cmt cmt-file" id="<?= h($fileKey) ?>"><?= h($comments[$fileKey]['text'] ?? '') ?></div>
<div class="scroll"><table>
<tr><th>name</th><th>quant (size)</th><th class="wrap">KV quant (K/V)</th><th>MTP</th><th>np</th><th class="wrap">kv unified</th><th class="wrap">trained ctx</th><th>c</th><th class="wrap">total ctx / slot</th><th class="wrap">VRAM ctx / slot</th><th class="wrap">host KV (draft)</th><th class="wrap">b (batch)</th><th>ub</th><th>temp</th><th>VRAM MiB</th><th>free MiB</th><th>measured (UTC)</th><th class="txt">comment</th></tr>
        <?php foreach ($rungs as $name => ['r' => $r, 'own' => $own]) :
            $rungKey = "rung:$group/$name";
            $pending = $edits[$rungKey]['values'] ?? [];
            $cur = rowCells($r);
            $new = $pending === [] ? $cur : rowCells(applyEdits($r, $pending));
            $v = vramInfo($own['@vram'] ?? null);
            $newR = applyEdits($r, $pending);
            $perSlot = isset($newR['c']) ? intdiv((int) $newR['c'], max(1, (int) ($newR['np'] ?? 1))) : 0;
            $ubClamped = $new['ub'] !== '' && $new['b'] !== '' && (int) $new['ub'] > (int) $new['b'];
            $overTrained = $new['trained'] !== '' && $perSlot > (int) $new['trained'];
            ?>
<tr>
<td class="name"><div class="rcell"><span><?= rungName($name) ?></span><span class="rbtns"><button class="vals-btn" data-key="<?= h($rungKey) ?>" data-current="<?= h(json_encode(editableValues($r))) ?>" data-pending="<?= h(json_encode((object) $pending)) ?>">EDIT</button>
<button class="apply-btn" data-key="<?= h($rungKey) ?>" data-summary="<?= h(pendingSummary($r, $pending)) ?>"<?= $pending === [] ? ' disabled' : '' ?>>APPLY</button></span></div></td>
<?= diffCell($cur, $new, 'quant') ?>
<?= diffCell($cur, $new, 'kvq') ?>
<?= diffCell($cur, $new, 'mtp', ynClass($new['mtp'])) ?>
<?= diffCell($cur, $new, 'np') ?>
<?= diffCell($cur, $new, 'unified', ynClass($new['unified'])) ?>
<?= diffCell($cur, $new, 'trained') ?>
<?= diffCell($cur, $new, 'c') ?>
<?= diffCell($cur, $new, 'total', $overTrained ? 'bad' : '') ?>
<?= diffCell($cur, $new, 'vram') ?>
<?= diffCell($cur, $new, 'host') ?>
<?= diffCell($cur, $new, 'b') ?>
<?= diffCell($cur, $new, 'ub', $ubClamped ? 'warn' : '', $ubClamped ? 'ub is above b: the instance runs ub = ' . $new['b'] : '') ?>
<?= diffCell($cur, $new, 'temp') ?>
<td><?= h($v['peak']) ?></td>
<td class="<?= freeClass($v['free']) ?>"><?= h($v['free']) ?></td>
<td class="<?= $v['failed'] !== '' ? 'failed' : 'when' ?>"<?= $v['build'] !== '' ? ' title="' . h(vramTitle($v)) . '"' : '' ?>><?= h(trim($v['when'] . ($v['failed'] !== '' ? ' FAILED ' . $v['failed'] : ''))) ?></td>
<td class="cmt-cell"><button class="cmt-btn" data-key="<?= h($rungKey) ?>">COMMENT</button> <span class="cmt" id="<?= h($rungKey) ?>"><?= h($comments[$rungKey]['text'] ?? '') ?></span></td>
</tr>
        <?php endforeach; ?>
</table></div>
</section>
    <?php endforeach; ?>
<?php endforeach; ?>
</main>
<dialog id="editor">
<label id="editor-title" for="editor-text">comment</label>
<textarea id="editor-text"></textarea>
<div class="buttons"><button id="editor-cancel">Cancel</button> <button id="editor-ok">OK</button></div>
</dialog>
<dialog id="values-editor">
<div id="values-title"></div>
<table id="values-table"><thead><tr><th>value</th><th>current</th><th>new</th></tr></thead><tbody id="values-body"></tbody></table>
<div class="buttons"><button id="values-cancel">Cancel</button> <button id="values-reset">Reset</button> <button id="values-ok">OK</button></div>
</dialog>
<script>
const FIELDS = <?= json_encode(EDITABLE, JSON_UNESCAPED_SLASHES) ?>;

// COMMENT opens the dialog on the comment of its rung or file; OK saves it through profiles_comment.php (an empty text
// removes it) and updates the page; Cancel / Esc closes without saving
const editor = document.getElementById('editor');
const editorText = document.getElementById('editor-text');
let editing = null;
document.addEventListener('click', (e) => {
    const b = e.target.closest('button.cmt-btn');
    if (!b) {
        return;
    }
    editing = b.dataset.key;
    document.getElementById('editor-title').textContent = editing.replace(/^(rung|file):/, '');
    editorText.value = document.getElementById(editing).textContent;
    editor.showModal();
    editorText.focus();
});
document.getElementById('editor-cancel').addEventListener('click', () => editor.close());
document.getElementById('editor-ok').addEventListener('click', async () => {
    try {
        const out = await post('profiles_comment.php', {key: editing, text: editorText.value});
        document.getElementById(editing).textContent = out.entry ? out.entry.text : '';
        editor.close();
    } catch (err) {
        alert('Not saved: ' + err.message);
    }
});

// EDIT opens a table of the rung's current values with an input per value (prefilled with the pending value, if any);
// OK records the values that differ from the current ones as pending edits (profiles_edit.php) and reloads the page,
// where they show in bold; Reset clears the rung's pending edits; Cancel / Esc closes without saving
const valuesEditor = document.getElementById('values-editor');
const valuesBody = document.getElementById('values-body');
let valuesKey = null;
let valuesCurrent = {};
document.addEventListener('click', (e) => {
    const b = e.target.closest('button.vals-btn');
    if (!b) {
        return;
    }
    valuesKey = b.dataset.key;
    valuesCurrent = JSON.parse(b.dataset.current);
    const pending = JSON.parse(b.dataset.pending);
    document.getElementById('values-title').textContent = valuesKey.replace(/^rung:/, '');
    valuesBody.replaceChildren();
    for (const [k, def] of Object.entries(FIELDS)) {
        const row = valuesBody.insertRow();
        row.insertCell().textContent = def.label + ' (' + k + ')';
        const cur = row.insertCell();
        cur.className = 'cur';
        cur.textContent = valuesCurrent[k] === '' ? '(unset)' : valuesCurrent[k];
        const input = def.type === 'select' ? document.createElement('select') : document.createElement('input');
        input.dataset.key = k;
        if (def.type === 'select') {
            for (const o of def.options) {
                input.add(new Option(o === '' ? '(unset)' : o, o));
            }
        }
        input.value = k in pending ? pending[k] : valuesCurrent[k];
        const mark = () => input.classList.toggle('changed', input.value !== valuesCurrent[k]);
        input.addEventListener('input', mark);
        mark();
        row.insertCell().appendChild(input);
    }
    valuesEditor.showModal();
});
document.getElementById('values-cancel').addEventListener('click', () => valuesEditor.close());
async function saveValues(values) {
    try {
        await post('profiles_edit.php', {key: valuesKey, values});
        location.reload();
    } catch (err) {
        alert('Not saved: ' + err.message);
    }
}
document.getElementById('values-reset').addEventListener('click', () => saveValues({}));
document.getElementById('values-ok').addEventListener('click', () => {
    const values = {};
    for (const input of valuesBody.querySelectorAll('[data-key]')) {
        if (input.value !== valuesCurrent[input.dataset.key]) {
            values[input.dataset.key] = input.value;
        }
    }
    saveValues(values);
});

// APPLY: after a confirmation that lists what changes, profiles_apply.php starts the job (the rung's pending edits go
// into its .ini, then the rung is measured, as root); the banner follows the job and the page reloads when it ends.
// While any job runs (also one started elsewhere) every APPLY button is disabled.
document.addEventListener('click', async (e) => {
    const b = e.target.closest('button.apply-btn');
    if (!b || b.disabled) {
        return;
    }
    const key = b.dataset.key;
    const lines = b.dataset.summary.split('\n');
    let text;
    if (key.startsWith('rung:')) {
        text = 'Apply to the .ini of ' + key.replace(/^rung:/, '') + ' and measure it?\n\n' + b.dataset.summary +
            '\n\n(only these values change; the rung is then measured, which stops and starts the GPU services)';
    } else if (key.startsWith('update:')) {
        text = 'Measure again ' + b.dataset.summary + '?\n\n(no edit is applied and pending edits stay pending; the GPU ' +
            'services are stopped and started, SINGLEGPU rungs two at a time, one per card; this can take a long time)';
    } else {
        text = 'Apply the pending edits of ' + (key === 'all' ? 'ALL files' : key.replace(/^file:/, '')) + ' (' + lines.length +
            ' rung(s)) and measure the changed rungs?\n\n' + lines.slice(0, 30).join('\n') +
            (lines.length > 30 ? '\n... and ' + (lines.length - 30) + ' more' : '') +
            '\n\n(only the edited values change, each rung is checked on its own; a rung that cannot be applied is skipped ' +
            'and stays pending)';
    }
    if (!confirm(text)) {
        return;
    }
    try {
        const out = await post('profiles_apply.php', {key: b.dataset.key});
        followJob(out.id);
    } catch (err) {
        alert('Not started: ' + err.message);
    }
});
</script>
<?= commonScript() ?>
</body>
</html>
