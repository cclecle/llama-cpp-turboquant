<?php
// profiling.php - the speed of every rung. One table per preset file (a model family), like profiles.php, with the
// configuration that decides performance (quant, KV quant, speculative decoding and its draft length, slots, kv unified,
// vision, context per slot, b / ub, split mode, where the experts live) next to the last speed benchmark of the rung:
// pp (prompt tokens / s, all requests together), tg (generated tokens / s per request), tg of all slots together, what
// the test was (prompt as a % of the slot, tokens, requests at once, image) and when.
// BENCH buttons (per rung, per file = family, and global) start a job (profiles_apply.php -> apply_pending.py ->
// bench_run.py, as root) that loads each rung alone and writes the result as a "; @bench" header above the rung in its
// .ini; the test is set by the bench settings in this page's top bar (prompt % of the context per slot, image, parallel).
// Deployed to /var/www/html with profiles_lib.php, profiles_common.js and profiles_apply.php.
declare(strict_types=1);
require_once __DIR__ . '/profiles_lib.php';

$tables = presetTables();
$total = 0;
foreach ($tables as $files) {
    foreach ($files as $rungs) {
        $total += count($rungs);
    }
}
// the controls of this page's top bar: the bench settings and BENCH ALL over every file
$controls = benchControls()
    . '<button class="bench-btn" data-key="bench:all" data-summary="all ' . $total . ' rungs">BENCH ALL (' . $total . ' rungs)</button>';
?>
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rung profiling</title>
<style><?= PAGE_CSS ?>
th.res, td.res { border-left: 1px solid var(--line-strong); }
td.pp, td.tg { font-weight: 600; }
</style>
</head>
<body>
<?= pageHeader('profiling.php', $controls) ?>
<main>
<?php foreach ($tables as $group => $files) : ?>
<h2><?= h($group) ?></h2>
    <?php foreach ($files as $file => $rungs) : ?>
<section class="card">
<h3><?= h($file) ?> <span class="actions"><button class="bench-btn" data-key="bench:file:<?= h("$group/$file") ?>" data-summary="the <?= count($rungs) ?> rung(s) of <?= h($file) ?>">BENCH ALL (<?= count($rungs) ?>)</button></span></h3>
<div class="scroll"><table>
<tr><th>name</th><th>quant (size)</th><th class="wrap">KV quant (K/V)</th><th class="wrap txt">speculative decoding</th><th class="wrap">draft n-max</th><th>np</th><th class="wrap">kv unified</th><th>vision</th><th class="wrap">total ctx / slot</th><th class="wrap">b (batch)</th><th>ub</th><th class="wrap">split mode</th><th class="txt">experts</th><th class="wrap res">pp t/s</th><th class="wrap">tg t/s</th><th class="wrap">tg t/s all slots</th><th class="txt">test</th><th>benched (UTC)</th></tr>
        <?php foreach ($rungs as $name => ['r' => $r, 'own' => $own]) :
            $c = rowCells($r);
            $p = perfCells($r);
            $b = benchInfo($own['@bench'] ?? null);
            $ubClamped = $c['ub'] !== '' && $c['b'] !== '' && (int) $c['ub'] > (int) $c['b'];
            $tgAll = (int) $b['par'] > 1 ? $b['tgsum'] : '';
            ?>
<tr>
<td class="name"><div class="rcell"><span><?= rungName($name) ?></span><span class="rbtns"><button class="bench-btn" data-key="bench:rung:<?= h("$group/$name") ?>" data-summary="<?= h("$name ($group)") ?>">BENCH</button></span></div></td>
<td><?= h($c['quant']) ?></td>
<td><?= h($c['kvq']) ?></td>
<td class="txt spec"><?= specChips($r['spec-type'] ?? '') ?></td>
<td><?= h($p['draft']) ?></td>
<td><?= h($c['np']) ?></td>
<td class="<?= ynClass($c['unified']) ?>"><?= h($c['unified']) ?></td>
<td class="<?= ynClass($p['vision']) ?>"><?= h($p['vision']) ?></td>
<td><?= h($c['total']) ?></td>
<td><?= h($c['b']) ?></td>
<td class="<?= $ubClamped ? 'warn' : '' ?>"<?= $ubClamped ? ' title="ub is above b: the instance runs ub = ' . h($c['b']) . '"' : '' ?>><?= h($c['ub']) ?></td>
<td><?= h($p['split']) ?></td>
<td class="txt"><?= h($p['experts']) ?></td>
<td class="pp res"><?= h($b['pp']) ?></td>
<td class="tg"><?= h($b['tg']) ?></td>
<td><?= h($tgAll) ?></td>
<td class="txt"><?= h(benchTest($b)) ?></td>
<td class="<?= $b['failed'] !== '' ? 'failed' : 'when' ?>"<?= $b['build'] !== '' ? ' title="' . h($b['build']) . '"' : '' ?>><?= h(trim($b['when'] . ($b['failed'] !== '' ? ' FAILED ' . $b['failed'] : ''))) ?></td>
</tr>
        <?php endforeach; ?>
</table></div>
</section>
    <?php endforeach; ?>
<?php endforeach; ?>
</main>
<?= commonScript() ?>
</body>
</html>
