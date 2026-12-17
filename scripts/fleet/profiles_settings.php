<?php
// profiles_settings.php - the global bench settings shown in the sticky header of every page.
//   GET                                   -> {"ok": true, "settings": {"pct": 25, "image": true, "parallel": true}}
//   POST {"pct": 1..90, "image": bool, "parallel": bool, "slots": 0..64 (0 = all, optional), "gen": 256..16384 (optional)}  saves them (settings.json in the store) -> same reply
// pct = the benchmark prompt is that % of the rung's context per slot; image = an image goes with it (vision rungs only);
// parallel = the slots are filled at the same time (at most `slots` of them), gen = the most tokens each request generates. apply_pending.py reads the file when a bench job starts.
// Deployed to /var/www/html with profiles_lib.php.
declare(strict_types=1);
require_once __DIR__ . '/profiles_lib.php';

function reply(int $code, array $body): void
{
    http_response_code($code);
    header('Content-Type: application/json');
    echo json_encode($body, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE);
}

if ($_SERVER['REQUEST_METHOD'] === 'POST') {
    $settings = checkedSettings(json_decode(file_get_contents('php://input') ?: '', true));
    if ($settings === null) {
        reply(400, ['ok' => false, 'error' => 'pct must be a whole number 1..90, image and parallel true or false, slots 0..64 (0 = all), gen 256, 512, 1024, 2048, 4096, 8192 or 16384']);
        return;
    }
    try {
        saveSettings($settings);
    } catch (CommentStoreException $e) {
        reply(500, ['ok' => false, 'error' => $e->getMessage()]);
        return;
    }
}
reply(200, ['ok' => true, 'settings' => loadSettings()]);
