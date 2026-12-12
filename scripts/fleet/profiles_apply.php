<?php
// profiles_apply.php - the APPLY button of profiles.php.
//   POST {"key": scope}  starts the job (apply_pending.py, as root through sudo and /usr/local/sbin/profiles-apply,
//        detached) -> {"ok": true, "id": ...}. The scope: "rung:GROUP/name" | "file:GROUP/file.ini" | "all" applies the
//        pending edits of that rung / file / everything to the .ini files and measures the rungs it changed;
//        "update:file:GROUP/file.ini" | "update:all" measures every rung of the file / of all files again (no edit applied);
//        "bench:rung:GROUP/name" | "bench:file:GROUP/file.ini" | "bench:all" benchmarks the speed (pp / tg) of the rung /
//        the rungs of the file / all rungs (bench_run.py), with the bench settings sent along ({"key": ..., "settings":
//        {"pct": 25, "image": true, "parallel": true}}, saved first: the job reads them from settings.json)
//        "bench:job:<id>" | "update:job:<id>" RESUMES a stopped job: the rungs it left, with the settings it ran with
//   POST {"stop": <job id>}  the STOP button: asks the running job to stop (as root through profiles-apply stop <id>); the
//        tool abandons the rung(s) in progress, commits the finished ones, puts the GPU units back; the job then ends
//        "stopped" with "remaining" = the rungs not done
//   GET  ?id=<job id>                the job's status {state: running|done|failed|stopped, step, log, message, ...}
//        (state "pending" until the job has written its first status)
//   GET                               the latest job and whether one is running (the page polls this on load)
// The comment of a rung is never touched. Deployed to /var/www/html with profiles_lib.php.
declare(strict_types=1);
require_once __DIR__ . '/profiles_lib.php';

function reply(int $code, array $body): void
{
    http_response_code($code);
    header('Content-Type: application/json');
    echo json_encode($body, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE);
}

if ($_SERVER['REQUEST_METHOD'] === 'GET') {
    $id = (string) ($_GET['id'] ?? '');
    $job = $id === '' ? latestJob() : (readJob($id) ?: ['state' => 'pending', 'id' => $id]);
    reply(200, ['ok' => true, 'running' => jobRunning(), 'job' => $job]);
    return;
}

$in = json_decode(file_get_contents('php://input') ?: '', true);
if (is_array($in) && isset($in['stop'])) {          // STOP
    $id = (string) $in['stop'];
    $job = readJob($id);
    if (($job['state'] ?? '') !== 'running' || !jobRunning()) {
        reply(409, ['ok' => false, 'error' => 'this job is not running']);
        return;
    }
    exec('sudo -n /usr/local/sbin/profiles-apply stop ' . escapeshellarg($id) . ' 2>&1', $out, $rc);
    if ($rc !== 0) {
        reply(500, ['ok' => false, 'error' => 'could not stop the job: ' . implode(' ', $out)]);
    } else {
        reply(200, ['ok' => true, 'id' => $id]);
    }
    return;
}
$key = is_array($in) ? (string) ($in['key'] ?? '') : '';
$update = str_starts_with($key, 'update:');          // UPDATE ALL: measure again, no edit applied
$bench = str_starts_with($key, 'bench:');            // BENCH: pp / tg speed, no edit applied
$scope = $update ? substr($key, 7) : ($bench ? substr($key, 6) : $key);
// RESUME: "job:<id>" of a stopped job that has rungs left, in the job's own mode (its settings, not the page's)
$resume = ($update || $bench) && preg_match('/^job:([0-9a-f]{16})$/', $scope, $rm) === 1;
$old = $resume ? readJob($rm[1]) : [];
$settings = $bench && !$resume && isset($in['settings']) ? checkedSettings($in['settings']) : null;
if ($resume && (($old['state'] ?? '') !== 'stopped' || empty($old['remaining'])
        || ($old['resume_mode'] ?? '') !== ($bench ? 'bench' : 'update'))) {
    reply(400, ['ok' => false, 'error' => 'nothing to resume: that job was not stopped, or it has no rung left']);
} elseif (!$resume && (!scopeKnown($scope) || ($update && str_starts_with($scope, 'rung:')))) {
    reply(400, ['ok' => false, 'error' => "unknown scope: $key"]);
} elseif ($bench && !$resume && isset($in['settings']) && $settings === null) {
    reply(400, ['ok' => false, 'error' => 'bad bench settings']);
} elseif (!$resume && !$update && !$bench && pendingInScope($scope) === []) {
    reply(400, ['ok' => false, 'error' => 'no pending edit in this scope']);
} elseif (jobRunning()) {
    reply(409, ['ok' => false, 'error' => 'another job is running']);
} else {
    if ($settings !== null) {       // the job reads the settings from the store: the ones on the page when BENCH was clicked
        try {
            saveSettings($settings);
        } catch (CommentStoreException $e) {
            reply(500, ['ok' => false, 'error' => $e->getMessage()]);
            return;
        }
    }
    $id = bin2hex(random_bytes(8));
    exec('sudo -n /usr/local/sbin/profiles-apply ' . escapeshellarg($key) . ' ' . escapeshellarg($id) . ' 2>&1', $out, $rc);
    if ($rc !== 0) {
        reply(500, ['ok' => false, 'error' => 'could not start the job: ' . implode(' ', $out)]);
    } else {
        reply(200, ['ok' => true, 'id' => $id]);
    }
}
