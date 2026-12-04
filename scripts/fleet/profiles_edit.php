<?php
// profiles_edit.php - records the PENDING values the user typed for one rung on profiles.php: POST
// {"key": "rung:GROUP/name", "values": {"np": "2", "kv-unified": "1", ...}} as JSON; only keys of EDITABLE are accepted
// ("" = remove the key from the rung) and a value equal to the rung's current one is dropped; no changed value at all
// clears the rung's pending edits. They are saved in /var/lib/llamacpp-profiles/edits.json (+ edits.log) to be reviewed
// and applied to the presets by hand, never automatically. Answers {"ok": true, "entry": {...} | null} or
// {"ok": false, "error": "..."}. Deployed to /var/www/html with profiles_lib.php.
declare(strict_types=1);
require_once __DIR__ . '/profiles_lib.php';

function reply(int $code, array $body): void
{
    http_response_code($code);
    header('Content-Type: application/json');
    echo json_encode($body, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE);
}

// the first problem with the posted values, '' when they are all acceptable
function problem(array $values): string
{
    foreach ($values as $k => $v) {
        if (!is_string($k) || !is_string($v) || !validEditValue($k, $v)) {
            return 'invalid value for ' . (is_string($k) ? $k : '?');
        }
    }
    return '';
}

$in = json_decode(file_get_contents('php://input') ?: '', true);
$key = is_array($in) ? (string) ($in['key'] ?? '') : '';
$values = is_array($in) && is_array($in['values'] ?? null) ? $in['values'] : [];
$rung = findRung($key);
if ($_SERVER['REQUEST_METHOD'] !== 'POST') {
    reply(405, ['ok' => false, 'error' => 'POST only']);
} elseif ($rung === null) {
    reply(400, ['ok' => false, 'error' => "unknown rung: $key"]);
} elseif (($bad = problem($values)) !== '') {
    reply(400, ['ok' => false, 'error' => $bad]);
} else {
    try {
        reply(200, ['ok' => true, 'entry' => saveEdit($key, editableValues($rung), $values)]);
    } catch (CommentStoreException $e) {
        reply(500, ['ok' => false, 'error' => $e->getMessage()]);
    }
}
