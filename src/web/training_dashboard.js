import { insertNav } from "./nav.js";
import { parseCount, parseRate } from "./training_fields.js";

const el = id => document.getElementById(id);
let state = "unknown";
let stopping = false;
let attached = false;
let timer;
let generation = 0;
let actionError = "";

function controls(next, message, error = "") {
    state = next;
    const ready = next === "idle" || next === "terminal";
    const active = next === "running" || next === "stopping";
    el("startBtn").disabled = el("tdConfirmBtn").disabled = !ready;
    el("startBtn").style.display = active ? "none" : "inline-block";
    el("stopBtn").disabled = next !== "running";
    el("stopBtn").style.display = active ? "inline-block" : "none";
    el("trainingStatusText").textContent = message;
    el("trainingIndicator").className = "training-indicator" + (error ? " error" : active ? " running" : "");
    el("trainingError").textContent = error;
    el("trainingError").style.display = error ? "block" : "none";
    if (!active) {
        el("trainingProgressWrap").style.display = "none";
        el("trainingProgress").value = 0;
        el("trainingProgressLabel").textContent = "";
    }
}

async function request(path, options) {
    const response = await fetch(`/api/training/${path}`, options);
    if (response.ok) return response.json();
    const { detail } = await response.json().catch(() => ({}));
    const reason = Array.isArray(detail)
        ? detail.map(item => `${item.loc?.join(".") ?? "Request"}: ${item.msg}`).join("; ")
        : detail;
    const error = new Error(reason || `HTTP ${response.status}`);
    error.status = response.status;
    throw error;
}

function beginRun() {
    attached = true;
    liveRows = [];
    showLive();
}

function applyStatus(status) {
    if (typeof status?.running !== "boolean" || (!status.running &&
        typeof status.completed !== "boolean" && typeof status.message !== "string")) {
        throw new Error("Invalid job status");
    }
    if (!status.running && status.completed === undefined) {
        attached = stopping = false;
        controls("idle", status.message, actionError);
        return;
    }
    if (!attached) beginRun();
    observe(status.latest_metrics);
    if (status.completed) {
        attached = stopping = false;
        const outcome = status.state === "cancelled" ? "Cancelled" : "Completed";
        controls("terminal", status.error ? "Stopped with error" : `${outcome} — ${status.dataset}`,
                 [...new Set([actionError, status.error].filter(Boolean))].join(" · "));
        loadTrainingLogs();
        return;
    }
    if (status.state === "stopping") stopping = true;
    if (!status.running && !stopping) {
        controls("queued", "Waiting for training to start…", actionError);
        return;
    }
    const step = liveRows.at(-1)?.step ?? 0;
    const target = status.max_steps ?? 0;
    controls(stopping ? "stopping" : "running", stopping ? "Stopping…" :
        `Training — ${status.dataset} — step ${step.toLocaleString()} / ${target.toLocaleString()}`, actionError);
    if (target > 0) {
        el("trainingProgressWrap").style.display = "block";
        el("trainingProgress").value = 100 * step / target;
        const eta = liveRows.at(-1)?.eta;
        el("trainingProgressLabel").textContent = eta == null ? "" : `ETA ${formatEta(eta)}`;
    }
}

// One poll at a time. A pending response from before a start/stop cannot
// overwrite that action or schedule another polling loop.
async function poll(epoch) {
    try {
        const status = await request("status");
        if (epoch !== generation) return;
        applyStatus(status);
    } catch (error) {
        if (epoch !== generation) return;
        controls("unknown", "Status unknown — retrying…", [actionError, error.message].filter(Boolean).join(" · "));
    }
    if (state !== "idle" && state !== "terminal") {
        timer = setTimeout(() => poll(epoch), 2000);
    }
}

function showTrainingDialog() {
    el("trainingDialog").style.display = "block";
    el("startBtn").style.display = "none";
    el("fieldError").textContent = "";
}

function hideTrainingDialog() {
    el("trainingDialog").style.display = "none";
    el("startBtn").style.display = "inline-block";
}

function trainingOptions() {
    return {
        dataset_name: el("tdDataset").value.trim() || "scout_dialogue",
        max_steps: parseCount(el("tdSteps").value, "Stop step"),
        lr: parseRate(el("tdLr").value, Number(el("tdLr").dataset.minLr)),
        warmup_steps: parseCount(el("tdWarmup").value, "Warmup steps"),
        batch_size: parseCount(el("tdBatch").value, "Batch size"),
        module_config: el("tdModuleConfig").value,
        reset_optimizer: el("tdResetOptimizer").checked,
        freeze_modules: el("tdFreezeModule0").checked ? [0] : [],
        freeze_language_core: el("tdFreezeLC").checked,
    };
}

async function startTraining() {
    if (state !== "idle" && state !== "terminal") return;
    let body;
    try {
        body = JSON.stringify(trainingOptions());
    } catch (error) {
        el("fieldError").textContent = error.message;
        return;
    }
    hideTrainingDialog();
    clearTimeout(timer);
    const epoch = ++generation;
    actionError = "";
    controls("submitting", "Submitting…");
    try {
        await request("start", {method: "POST", headers: {"Content-Type": "application/json"}, body});
        beginRun();
        controls("queued", "Waiting for training to start…");
    } catch (error) {
        actionError = `Start failed: ${error.message}`;
        if (error.status >= 400 && error.status < 500 && ![408, 409].includes(error.status)) {
            controls("idle", "Start refused", actionError);
            return;
        }
        controls("unknown", "Checking job status…", actionError);
    }
    poll(epoch);
}

async function stopTraining() {
    if (state !== "running") return;
    clearTimeout(timer);
    const epoch = ++generation;
    actionError = "";
    controls("stopping", "Stopping…");
    try {
        await request("stop", {method: "POST"});
        stopping = true;
    } catch (error) {
        actionError = `Stop failed: ${error.message}`;
        controls("unknown", "Checking job status…", actionError);
    }
    poll(epoch);
}

let liveRows = [];
let liveMode = true;
let viewRevision = 0;
let logsRevision = 0;
let chartInstance = null;

function displayRows(rows) {
    const last = rows.at(-1);
    if (last) updateMetricsFromObject(last);
    else {
        for (const id of ["m-step", "m-loss", "m-val", "m-tps"]) el(id).textContent = "—";
        el("m-eta").textContent = "";
    }
    try {
        renderChart(rows);
        el("chartError").textContent = "";
    } catch {
        chartInstance = null;
        el("chartError").textContent = "Chart unavailable. Metrics and controls remain active.";
    }
}

function showLive() {
    viewRevision++;
    liveMode = true;
    el("returnLive").hidden = true;
    el("viewLabel").textContent = "Live metrics";
    el("historyError").textContent = "";
    renderLogTable([]);
    displayRows(liveRows);
}

function observe(sample) {
    if (!Number.isFinite(sample?.step) || sample.step <= (liveRows.at(-1)?.step ?? -1)) return;
    liveRows.push(sample);
    if (!liveMode) return;
    updateMetricsFromObject(sample);
    try {
        appendLivePoint(sample);
    } catch {
        displayRows(liveRows);
    }
}

function formatEta(seconds) {
    if (seconds < 60) return `${Math.round(seconds)}s`;
    if (seconds < 3600) return `${Math.floor(seconds / 60)}m ${Math.round(seconds % 60)}s`;
    return `${Math.floor(seconds / 3600)}h ${Math.floor((seconds % 3600) / 60)}m`;
}

function updateMetricsFromObject(m) {
    document.getElementById("m-step").textContent = m.step?.toLocaleString() ?? "—";
    document.getElementById("m-loss").textContent = m.loss?.toFixed(3) ?? "—";
    document.getElementById("m-val").textContent  = m.val_loss?.toFixed(3) ?? "—";
    document.getElementById("m-tps").textContent  = Math.round(m.tokens_per_sec ?? 0);
    document.getElementById("m-eta").textContent  = m.eta != null ? formatEta(m.eta) : "";
}

// ── Chart ─────────────────────────────────────────────────────────────────────

function resetChart() {
    if (chartInstance) { chartInstance.destroy(); chartInstance = null; }
}

function renderChart(rows) {
    resetChart();
    const ctx = document.getElementById("lossChart");
    chartInstance = new Chart(ctx, {
        type: "line",
        data: {
            labels: rows.map(r => r.step),
            datasets: [
                { label: "train", data: rows.map(r => r.loss),     borderColor: "#378ADD", tension: 0.3, pointRadius: 2 },
                { label: "val",   data: rows.map(r => r.val_loss), borderColor: "#1D9E75", borderDash: [5,3], tension: 0.3, pointRadius: 2 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { ticks: { color: "#9aa3ad", maxTicksLimit: 10 }, grid: { color: "#2a2f3a" } },
                y: { ticks: { color: "#9aa3ad" }, grid: { color: "#2a2f3a" } },
            },
        },
    });
}

function appendLivePoint(m) {
    if (!m || !chartInstance) return;
    chartInstance.data.labels.push(m.step);
    chartInstance.data.datasets[0].data.push(m.loss);
    chartInstance.data.datasets[1].data.push(m.val_loss ?? null);
    chartInstance.update("none");
}

// ── Log table ─────────────────────────────────────────────────────────────────

let _allLogs = [];
let _logSort = { col: "date", dir: "desc" };

function _sortLogs(logs) {
    const { col, dir } = _logSort;
    return [...logs].sort((a, b) => {
        const av = col === "index" ? a.index : a.date;
        const bv = col === "index" ? b.index : b.date;
        const cmp = String(av).localeCompare(String(bv), undefined, { numeric: true });
        return dir === "asc" ? cmp : -cmp;
    });
}

function _renderLogs() {
    const body = document.getElementById("trainingLogsBody");
    body.innerHTML = "";

    if (!_allLogs.length) {
        body.innerHTML = `<tr><td colspan="6" class="empty-state">No training logs yet.</td></tr>`;
        return;
    }

    _sortLogs(_allLogs).forEach(log => {
        const tr = document.createElement("tr");
        const btn = document.createElement("button");
        btn.className = "secondary";
        btn.textContent = "Load";
        btn.addEventListener("click", () => loadTrainingLog(log.filename));

        const stepStart = log.step_start ?? "—";
        const stepEnd   = log.step_end   ?? "—";
        tr.innerHTML = `<td>${log.filename}</td><td>${log.date}</td><td>${log.index}</td><td>${stepStart}</td><td>${stepEnd}</td>`;
        const td = document.createElement("td");
        td.appendChild(btn);
        tr.appendChild(td);
        body.appendChild(tr);
    });

    // Update sort icons
    document.querySelectorAll("th.sortable").forEach(th => {
        const active = th.dataset.col === _logSort.col;
        th.querySelector(".sort-icon").textContent = active
            ? (_logSort.dir === "asc" ? "↑" : "↓")
            : "↕";
        th.classList.toggle("sort-active", active);
    });
}

async function loadTrainingLogs() {
    const revision = ++logsRevision;
    try {
        const logs = await request("logs");
        if (revision !== logsRevision) return;
        _allLogs = logs;
        _renderLogs();
    } catch (error) {
        if (revision === logsRevision) el("trainingLogsBody").textContent = `Logs unavailable: ${error.message}`;
    }
}

async function loadTrainingLog(filename) {
    const revision = ++viewRevision;
    el("returnLive").hidden = false;
    el("historyError").textContent = "";
    try {
        const log = await request(`logs/${encodeURIComponent(filename)}`);
        if (revision !== viewRevision) return;
        liveMode = false;
        el("viewLabel").textContent = `History — ${filename}`;
        renderLogTable(log.entries);
        displayRows(log.entries);
    } catch (error) {
        if (revision === viewRevision) el("historyError").textContent = `Cannot load ${filename}: ${error.message}`;
    }
}

function renderLogTable(rows) {
    const body = document.getElementById("logDataBody");
    body.innerHTML = "";

    rows.forEach(r => {
        const tr = document.createElement("tr");
        tr.innerHTML = `
            <td>${r.step?.toLocaleString()}</td>
            <td>${r.loss?.toFixed(4) ?? "—"}</td>
            <td>${r.avg_loss?.toFixed(4) ?? "—"}</td>
            <td>${r.lr?.toExponential(2) ?? "—"}</td>
            <td>${r.val_loss != null ? r.val_loss.toFixed(4) : "—"}</td>
            <td>${Math.round(r.tokens_per_sec ?? 0)}</td>
        `;
        body.appendChild(tr);
    });
}

// ── Init ──────────────────────────────────────────────────────────────────────

document.addEventListener("DOMContentLoaded", async () => {
    insertNav();

    document.getElementById("startBtn").addEventListener("click", showTrainingDialog);
    document.getElementById("tdConfirmBtn").addEventListener("click", startTraining);
    document.getElementById("tdCancelBtn").addEventListener("click", hideTrainingDialog);
    document.getElementById("stopBtn").addEventListener("click", stopTraining);

    document.querySelectorAll("th.sortable").forEach(th => {
        th.addEventListener("click", () => {
            const col = th.dataset.col;
            if (_logSort.col === col) {
                _logSort.dir = _logSort.dir === "asc" ? "desc" : "asc";
            } else {
                _logSort = { col, dir: "desc" };
            }
            _renderLogs();
        });
    });

    el("returnLive").addEventListener("click", showLive);
    loadTrainingLogs();
    poll(generation);
});
