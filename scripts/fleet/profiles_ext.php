<?php
// profiles_ext.php - the memory map of every rung, one table per preset file (same order as profiles.php): the VRAM
// measured at load and at peak, and the parts read from the instance's own load lines by
// scripts/fleet/vram_measure.py ("mem k=v ..." in the "; @vram" header; MiB, summed over the cards for DUALGPU).
// A part that is zero for every rung of a file has no column. Deployed to /var/www/html with profiles_lib.php.
declare(strict_types=1);
require_once __DIR__ . '/profiles_lib.php';

// the memory-map parts in display order, with their column titles
const MEM_COLUMNS = [
    'gpu_w' => 'weights VRAM', 'cpu_w' => 'weights host', 'exp_gpu' => 'experts VRAM', 'exp_host' => 'experts host',
    'kv' => 'KV VRAM', 'kv_host' => 'KV host', 'rs' => 'recurrent state', 'draft' => 'draft KV + RS',
    'compute' => 'compute VRAM', 'compute_host' => 'compute host', 'staging' => 'expert staging',
    'mmproj' => 'mmproj', 'other' => 'other VRAM',
];
?>
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rung memory map</title>
<style><?= PAGE_CSS ?></style>
</head>
<body>
<?= pageHeader('profiles_ext.php', '<span>sizes in MiB</span>') ?>
<main>
<p class="note">"other VRAM" = the measured load VRAM minus the VRAM parts: driver, pools, expert cache.</p>
<?php foreach (presetTables() as $group => $files) : ?>
<h2><?= h($group) ?></h2>
    <?php foreach ($files as $file => $rungs) :
        $infos = array_map(fn(array $x): array => vramInfo($x['own']['@vram'] ?? null), $rungs);
        $cols = array_filter(MEM_COLUMNS, fn(string $k): bool =>
            (bool) array_filter($infos, fn(array $v): bool => ($v['mem'][$k] ?? '') !== ''), ARRAY_FILTER_USE_KEY);
        ?>
<section class="card">
<h3><?= h($file) ?></h3>
<div class="scroll"><table>
<tr><th>name</th><th>quant (size)</th><th class="wrap">VRAM load</th><th class="wrap">VRAM peak</th><th>free</th>
        <?php foreach ($cols as $title) : ?><th class="wrap"><?= h($title) ?></th><?php endforeach; ?>
<th>measured (UTC)</th></tr>
        <?php foreach ($rungs as $name => ['r' => $r]) :
            $v = $infos[$name];
            ?>
<tr>
<td class="name"><?= rungName($name) ?></td>
<td><?= h(quantCell($r['model'] ?? null)) ?></td>
<td><?= h($v['load']) ?></td>
<td><?= h($v['peak']) ?></td>
<td class="<?= freeClass($v['free']) ?>"><?= h($v['free']) ?></td>
            <?php foreach (array_keys($cols) as $k) : ?><td><?= h($v['mem'][$k] ?? '') ?></td><?php endforeach; ?>
<td class="<?= $v['failed'] !== '' ? 'failed' : 'when' ?>"<?= $v['build'] !== '' ? ' title="' . h(vramTitle($v)) . '"' : '' ?>><?= h(trim($v['when'] . ($v['failed'] !== '' ? ' FAILED ' . $v['failed'] : ''))) ?></td>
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
