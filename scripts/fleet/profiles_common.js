'use strict';
// profiles_common.js - what every page of the profile tools shares (included at the end of the page, after the sticky
// header of pageHeader() in profiles_lib.php):
//  - post(url, body): JSON POST, throws the server's error text;
//  - the bench settings of the profiling page's top bar (prompt %, image, parallel; absent on the other pages): saved on
//    the server at every change (profiles_settings.php), read back by the BENCH buttons and by the bench job itself;
//  - the job banner: followJob(id) polls profiles_apply.php and reloads the page when the job ends; a job already
//    running when a page loads (started elsewhere) is followed too; while any job runs every button.apply-btn and
//    button.bench-btn is disabled, and the tables refresh themselves (refreshTables) so each rung's result shows up
//    as soon as it is measured, not when the whole campaign is done;
//  - the BENCH buttons (button.bench-btn, data-key = "bench:rung:G/name" | "bench:file:G/file.ini" | "bench:all",
//    data-summary = what the confirmation says is benchmarked);
//  - STOP (in the banner while a job of the page runs): the rung(s) in progress are abandoned, the finished ones kept
//    and committed, the GPU services put back; the job ends "stopped" with the rungs it did not do, and the banner then
//    offers RESUME (those rungs again, with the settings of the stopped run) until another job runs.

async function post(url, body) {
    const res = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    const out = await res.json();
    if (!out.ok) {
        throw new Error(out.error);
    }
    return out;
}

// ---- global bench settings
const cfgPct = document.getElementById('cfg-pct');
const cfgImage = document.getElementById('cfg-image');
const cfgParallel = document.getElementById('cfg-parallel');
const cfgSlots = document.getElementById('cfg-slots');
const cfgGen = document.getElementById('cfg-gen');
const cfgState = document.getElementById('cfg-state');

function benchSettings() {
    let pct = parseInt(cfgPct.value, 10);
    if (!(pct >= 1)) {
        pct = 25;
    }
    pct = Math.min(pct, 90);
    let slots = parseInt(cfgSlots.value, 10);      // empty = every slot of the rung (0)
    slots = slots >= 1 ? Math.min(slots, 64) : 0;
    return {pct, image: cfgImage.checked, parallel: cfgParallel.checked, slots, gen: parseInt(cfgGen.value, 10)};
}

async function saveSettings() {
    const s = benchSettings();
    cfgPct.value = s.pct;
    cfgSlots.value = s.slots || '';
    cfgSlots.disabled = !s.parallel;
    try {
        await post('profiles_settings.php', s);
        cfgState.style.color = '';
        cfgState.textContent = 'saved';
        setTimeout(() => { cfgState.textContent = ''; }, 1500);
    } catch (err) {
        cfgState.style.color = '#b00';
        cfgState.textContent = 'not saved: ' + err.message;
    }
}
for (const el of [cfgPct, cfgImage, cfgParallel, cfgSlots, cfgGen]) {
    if (el) {
        el.addEventListener('change', saveSettings);
    }
}

// ---- the job banner and the live tables
const banner = document.getElementById('job-banner');
function setJobButtons(disabled) {
    for (const b of document.querySelectorAll('button.apply-btn, button.bench-btn')) {
        b.disabled = disabled || b.dataset.summary === '';
    }
}
function showJob(job, cls, actions) {
    banner.style.display = 'block';
    banner.className = cls || '';
    const text = document.createElement('span');
    text.textContent = (job.rung ? job.rung + ': ' : '') + (job.message || job.step || job.state || '') +
        (job.log && job.log.length ? '\n' + job.log.slice(-3).join('\n') : '');
    banner.replaceChildren(...(actions || []), text);
}

function actionButton(label, onClick, disabled) {
    const b = document.createElement('button');
    b.className = 'job-act';
    b.textContent = label;
    b.disabled = !!disabled;
    b.addEventListener('click', onClick);
    return b;
}

// STOP: the job winds down by itself (the tool abandons the rung(s) in progress); the banner keeps following it
let stopAsked = '';
function stopButton(job) {
    if (stopAsked === job.id || job.step === 'stopping') {
        return actionButton('STOPPING...', () => {}, true);
    }
    return actionButton('STOP', async () => {
        if (!confirm('Stop this job?\n\nThe rung(s) being measured now are abandoned (nothing is written for them); ' +
            'every rung already done is kept and committed; the GPU services are put back as they were before the job.' +
            '\n\nRESUME then runs the rungs left, with the same settings.')) {
            return;
        }
        try {
            await post('profiles_apply.php', {stop: job.id});
            stopAsked = job.id;
        } catch (err) {
            alert('Not stopped: ' + err.message);
        }
    });
}

// RESUME: the rungs a stopped job left, in its own mode and with its own settings
function resumeButton(job) {
    const n = job.remaining.length;
    return actionButton('RESUME (' + n + ' rung' + (n === 1 ? '' : 's') + ' left)', async () => {
        const st = job.settings ? '\n\nwith the settings of the stopped run: prompt ' + job.settings.pct +
            '% of the slot, up to ' + job.settings.gen + ' tokens, image ' + (job.settings.image ? 'yes' : 'no') +
            ', parallel ' + (job.settings.parallel ? 'yes' : 'no') : '';
        if (!confirm((job.resume_mode === 'bench' ? 'Benchmark' : 'Measure') + ' the ' + n + ' rung(s) the stopped job ' +
            'did not do?' + st + '\n\n' + job.remaining.slice(0, 12).join('\n') + (n > 12 ? '\n...' : ''))) {
            return;
        }
        try {
            const out = await post('profiles_apply.php', {key: job.resume_mode + ':job:' + job.id});
            followJob(out.id);
        } catch (err) {
            alert('Not started: ' + err.message);
        }
    });
}

// While a job runs the tables follow it. Every probe and benchmark writes a rung's result into its .ini as soon as that
// rung is done, so the page reads itself again and swaps in only the rows that changed (they flash for a moment); a table
// whose shape changed (a memory-map column appeared) is swapped whole. Rows are compared by their cells, with the buttons
// in the state a running job puts them in (disabled).
async function refreshTables() {
    const res = await fetch(location.href, {cache: 'no-store'});
    const doc = new DOMParser().parseFromString(await res.text(), 'text/html');
    for (const b of doc.querySelectorAll('button.apply-btn, button.bench-btn')) {
        b.disabled = true;
    }
    const have = document.querySelectorAll('main section.card');
    const fresh = doc.querySelectorAll('main section.card');
    if (have.length !== fresh.length) {
        return;
    }
    have.forEach((card, i) => {
        const a = card.querySelector('table');
        const b = fresh[i].querySelector('table');
        if (!a || !b) {
            return;
        }
        if (a.rows.length !== b.rows.length || a.rows[0].innerHTML !== b.rows[0].innerHTML) {
            a.replaceWith(document.importNode(b, true));
            return;
        }
        for (let r = 1; r < a.rows.length; r++) {
            if (a.rows[r].innerHTML !== b.rows[r].innerHTML) {
                const row = document.importNode(b.rows[r], true);
                row.classList.add('fresh');
                a.rows[r].replaceWith(row);
            }
        }
    });
}

// Follows a job until it ends, then reloads the page (the counts in the header change). id = a job this page started;
// without one, whatever is running (found when the page loaded). A run started outside the page (from a shell: it holds
// the job lock but has no status of its own) is followed too, its tables refreshed every 10 s.
async function followJob(id) {
    setJobButtons(true);
    let seen = '';
    let lastRefresh = 0;
    let dead = 0;
    for (;;) {
        const res = await fetch('profiles_apply.php' + (id ? '?id=' + id : ''));
        const out = await res.json();
        const job = out.job || {};
        const finished = job.state === 'done' || job.state === 'failed' || job.state === 'stopped';
        // a status stuck on "running" while nobody holds the lock: the job died
        dead = id && !out.running && job.state === 'running' ? dead + 1 : 0;
        if (id ? finished || dead >= 4 : !out.running) {
            if (id) {
                showJob(dead >= 4 ? {message: 'the job stopped without finishing'} : job, dead >= 4 ? 'failed' : job.state);
                if (dead >= 4 || job.state === 'failed') {
                    alert('Not done: ' + (dead >= 4 ? 'the job stopped without finishing' : job.message));
                }
            }
            location.reload();
            return;
        }
        if (!id && finished) {
            showJob({step: 'a measurement run started outside this page is in progress'});
        } else {
            showJob(job.state === 'pending' ? {step: 'starting...'} : job, '',
                job.state === 'running' && job.id ? [stopButton(job)] : []);
        }
        const sig = JSON.stringify([job.step, job.log]);
        if (sig !== seen || Date.now() - lastRefresh > 10000) {
            seen = sig;
            lastRefresh = Date.now();
            try {
                await refreshTables();
            } catch (err) {
                showJob({step: 'could not refresh the tables: ' + err.message});
            }
        }
        await new Promise((r) => setTimeout(r, 2500));
    }
}
(async () => {   // a job already running (started before this page load, or from another tab or a shell): follow it
    try {
        const out = await (await fetch('profiles_apply.php')).json();
        if (out.running) {
            followJob(out.job && out.job.state === 'running' ? out.job.id : '');
        } else if (out.job && out.job.state === 'stopped' && Array.isArray(out.job.remaining) && out.job.remaining.length) {
            showJob(out.job, 'stopped', [resumeButton(out.job)]);
        }
    } catch (err) {
        showJob({step: 'could not read the job status: ' + err.message}, 'failed');
    }
})();

// ---- BENCH buttons
document.addEventListener('click', async (e) => {
    const b = e.target.closest('button.bench-btn');
    if (!b || b.disabled) {
        return;
    }
    const st = benchSettings();
    const text = 'Benchmark ' + b.dataset.summary + '?\n\nprompt: ' + st.pct + '% of the context per slot\nimage: ' +
        (st.image ? 'yes (vision rungs only)' : 'no') + '\ngeneration: up to ' + st.gen + ' tokens\nparallel: ' +
        (st.parallel ? 'yes (' + (st.slots ? 'at most ' + st.slots + ' slots' : 'every slot') + ' at once)' : 'no (one request)') +
        '\n\n(each rung is loaded alone on its card(s); the GPU services are stopped and started, SINGLEGPU rungs two at ' +
        'a time, one per card; the result is written above the rung in its .ini; this can take a long time)';
    if (!confirm(text)) {
        return;
    }
    try {
        const out = await post('profiles_apply.php', {key: b.dataset.key, settings: st});
        followJob(out.id);
    } catch (err) {
        alert('Not started: ' + err.message);
    }
});
