<?php
// profiles_comment.php - saves one comment from profiles.php: POST {"key": ..., "text": "..."} as JSON, the key being
// "rung:GROUP/rung name" or "file:GROUP/file.ini"; an empty text removes the comment. Answers
// {"ok": true, "entry": {...} | null} or {"ok": false, "error": "..."}. Only rungs and files of the current presets
// are accepted. Deployed to /var/www/html with profiles_lib.php.
declare(strict_types=1);
require_once __DIR__ . '/profiles_lib.php';

const MAX_COMMENT_BYTES = 60000;     // bytes: mbstring is not installed (and no dependency is wanted)

function reply(int $code, array $body): void
{
    http_response_code($code);
    header('Content-Type: application/json');
    echo json_encode($body, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE);
}

$in = json_decode(file_get_contents('php://input') ?: '', true);
$key = is_array($in) ? (string) ($in['key'] ?? '') : '';
$text = is_array($in) ? str_replace("\r\n", "\n", (string) ($in['text'] ?? '')) : '';
if ($_SERVER['REQUEST_METHOD'] !== 'POST') {
    reply(405, ['ok' => false, 'error' => 'POST only']);
} elseif (!knownKey($key)) {
    reply(400, ['ok' => false, 'error' => "unknown rung or file: $key"]);
} elseif (strlen($text) > MAX_COMMENT_BYTES) {
    reply(400, ['ok' => false, 'error' => 'comment longer than ' . MAX_COMMENT_BYTES . ' bytes']);
} else {
    try {
        reply(200, ['ok' => true, 'entry' => saveComment($key, $text)]);
    } catch (CommentStoreException $e) {
        reply(500, ['ok' => false, 'error' => $e->getMessage()]);
    }
}
