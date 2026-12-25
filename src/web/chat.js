import { insertNav } from "./nav.js";

insertNav();

let activeConversationId = null;
let activeConversationStatus = null;
// Dream polls can supersede one another without changing the chat selection.
let selectionGeneration = 0;
let sidebarSequence = 0;
let checkpointSequence = 0;
let countSequence = 0;
const pendingSends = new Map();
const chatNotice = document.getElementById("chatNotice");

function captureView() {
    const id = activeConversationId;
    const generation = selectionGeneration;
    return { id, generation, current: () => id === activeConversationId && generation === selectionGeneration };
}

const checkpointSelect = document.getElementById("checkpointSelect");
const dreamSource = document.getElementById("dreamSource");
const requestError = document.getElementById("requestError");
const dreamClose = document.getElementById("dreamClose");
let generationDefaults = null;
let generationParams = {};
let userName = "Trey";
let dreamPollTimer = null;
let dreamGeneration = 0;
const dreamBackdrop = document.getElementById("dreamModalBackdrop");
const dreamRefresh = document.getElementById("dreamRefresh");
const dreamRetry = document.getElementById("dreamRetry");
const dreamReconcile = document.getElementById("dreamReconcile");
const dreamPhase = document.getElementById("dreamModalPhase");

// ── API ──────────────────────────────────────────────────────────────────────

async function apiListConversations() {
    const res = await fetch("/api/chat/conversations");
    await checkResponse(res);
    return res.json();
}

async function apiNewConversation() {
    const res = await fetch("/api/chat/conversations", { method: "POST" });
    await checkResponse(res);
    return res.json();
}

async function apiGetConversation(id) {
    const res = await fetch(`/api/chat/conversations/${id}`);
    await checkResponse(res);
    return res.json();
}

async function apiDeleteConversation(id) {
    const res = await fetch(`/api/chat/conversations/${id}`, { method: "DELETE" });
    await checkResponse(res);
}

async function checkResponse(res) {
    if (res.ok) return;
    const data = await res.json().catch(() => null);
    throw new Error(`HTTP ${res.status}: ${data?.detail || res.statusText}`);
}

async function apiListCheckpoints() {
    const res = await fetch("/api/chat/checkpoints");
    await checkResponse(res);
    return res.json();
}

async function apiGenerationDefaults() {
    const res = await fetch("/api/chat/generation-defaults");
    return res.json();
}

async function apiRenameConversation(id, title) {
    const res = await fetch(`/api/chat/conversations/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title }),
    });
    await checkResponse(res);
}

async function apiEditMessage(conversationId, messageIndex, content) {
    const res = await fetch(`/api/chat/conversations/${conversationId}/messages/${messageIndex}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content }),
    });
    await checkResponse(res);
}

async function apiSetStatus(conversationId, status) {
    const res = await fetch(`/api/chat/conversations/${conversationId}/status`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status }),
    });
    await checkResponse(res);
}

async function apiDream(id, action, body, operationId) {
    const path = `/api/chat/conversations/${id}/dream`;
    const suffix = operationId ? `?operation_id=${encodeURIComponent(operationId)}` : action;
    const res = await fetch(path + suffix, body ? {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
    } : {});
    await checkResponse(res);
    return res.json();
}

async function apiCountTokens(text) {
    try {
        const res = await fetch("/api/tokenizer/tokenize", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text }),
        });
        if (!res.ok) return null;
        const data = await res.json();
        return data.token_count;
    } catch {
        return null;
    }
}

// ── Status helpers ────────────────────────────────────────────────────────────

function statusLabel(status) {
    return { active: "", full: "Full", training: "Reserved", locked: "🔒" }[status] || "";
}

function isEditable(status) {
    return status === "active" || status === "full";
}

function canSend(status) {
    return status === "active";
}

// ── Sidebar ──────────────────────────────────────────────────────────────────

async function refreshSidebar() {
    const view = captureView();
    const sequence = ++sidebarSequence;
    const current = () => view.current() && sequence === sidebarSequence;
    let convs;
    try {
        convs = await apiListConversations();
    } catch {
        if (current()) requestError.textContent = "Cannot list conversations. Reload to retry.";
        return;
    }
    if (!current()) return;
    const list = document.getElementById("convList");
    list.innerHTML = "";

    for (const conv of convs) {
        const status = conv.status || "active";
        const item = document.createElement("div");
        item.className = "conv-item" +
            (conv.id === activeConversationId ? " active" : "") +
            (status !== "active" ? ` conv-${status}` : "");
        item.dataset.id = conv.id;

        const title = document.createElement("span");
        title.className = "conv-title";
        title.textContent = conv.title;
        title.title = status === "locked" ? "Locked — permanent record" : "Double-click to rename";

        if (status !== "locked") {
            title.addEventListener("dblclick", (e) => {
                e.stopPropagation();
                const input = document.createElement("input");
                input.className = "conv-title-input";
                input.value = conv.title;
                title.replaceWith(input);
                input.focus();
                input.select();

                const commit = async () => {
                    const newTitle = input.value.trim() || conv.title;
                    const owner = captureView();
                    input.replaceWith(title);
                    if (newTitle === conv.title) return;
                    try {
                        await apiRenameConversation(conv.id, newTitle);
                    } catch {
                        if (owner.current()) requestError.textContent = "Rename failed. Reload to check the title.";
                        return;
                    }
                    if (!owner.current()) return;
                    if (conv.id === owner.id && dreamBackdrop.style.display === "none") {
                        requestDream(conv.id, { quiet: true });
                    }
                    refreshSidebar();
                };
                input.addEventListener("blur", commit);
                input.addEventListener("keydown", (e) => {
                    if (e.key === "Enter")  { input.blur(); }
                    if (e.key === "Escape") { input.value = conv.title; input.blur(); }
                });
            });
        }

        const meta = document.createElement("span");
        meta.className = "conv-meta";
        const badge = statusLabel(status);
        meta.textContent = badge || (conv.message_count > 0 ? `${conv.message_count}` : "");

        const del = document.createElement("button");
        del.className = "conv-delete";
        del.textContent = "×";
        del.title = status === "locked" ? "Locked — cannot delete" : "Delete conversation";
        del.disabled = status === "locked";
        del.addEventListener("click", async (e) => {
            e.stopPropagation();
            if (status === "locked") return;
            const owner = captureView();
            try {
                await apiDeleteConversation(conv.id);
            } catch {
                if (owner.current()) requestError.textContent = "Delete failed. Reload to check the conversation.";
                return;
            }
            if (!owner.current()) return;
            if (owner.id === conv.id) selectConversation(null);
            refreshSidebar();
        });

        item.appendChild(title);
        item.appendChild(meta);
        item.appendChild(del);

        item.addEventListener("click", () => loadConversation(conv.id));
        list.appendChild(item);
    }
}

// ── Chat panel ───────────────────────────────────────────────────────────────

function renderNoConversation() {
    const panel = document.getElementById("chatPanel");
    panel.innerHTML = `
        <div class="token-bar" id="tokenBar" style="display:none"></div>
        <div class="no-conversation" id="noConversation">Select or start a conversation.</div>
    `;
}

function renderChatPanel(status = "active") {
    const view = captureView();
    const panel = document.getElementById("chatPanel");
    const locked = status === "locked";
    const training = status === "training";
    const full = status === "full";
    const sendDisabled = !canSend(status);

    panel.innerHTML = `
        <div class="chat-header" id="chatHeader">
            <div class="chat-header-user">
                <span class="chat-header-label">You are</span>
                <span class="chat-header-username" id="userNameDisplay" title="Click to change">${escapeHtml(userName)}</span>
            </div>
            <div class="token-bar" id="tokenBar" style="display:none">
                <span class="token-bar-label">Context</span>
                <div class="token-bar-track"><div class="token-bar-fill" id="tokenBarFill"></div></div>
                <span class="token-bar-count" id="tokenBarCount"></span>
            </div>
            <div class="conv-status-controls" id="convStatusControls">
                ${locked ? `<span class="conv-status-badge locked">🔒 Locked</span>` : ""}
                ${training ? `<span class="conv-status-badge training">Reserved</span>` : ""}
                ${full && !training ? `<span class="conv-status-badge full">Full</span>` : ""}
                ${full && !training && !locked ? `<button class="conv-action-btn dream-btn" hidden disabled id="dreamBtn">Commit to memory</button>` : ""}
                <button hidden class="conv-action-btn" id="dreamStatus">Dream status</button>
                ${(full || status === "active") && !training && !locked ? `<button class="conv-action-btn mark-full-btn" id="markFullBtn">${full ? "Reopen" : "Mark full"}</button>` : ""}
            </div>
        </div>
        <div class="messages" id="messages"></div>
        ${!locked && !training ? `
        <div class="input-area">
            <textarea id="msgInput" placeholder="${sendDisabled ? "Context full — edit messages or commit to memory." : "Say something to Scout…"}" rows="1" ${sendDisabled ? "disabled" : ""}></textarea>
            <button id="sendBtn" ${sendDisabled ? "disabled" : ""}>Send</button>
        </div>` : `
        <div class="input-area input-area-disabled">
            <span class="input-area-msg">${locked ? "This conversation is locked. It is part of Scout's permanent record." : "Dream reserved — check dream status."}</span>
        </div>`}
    `;

    if (!locked) {
        document.getElementById("userNameDisplay").addEventListener("click", openUsernameEditor);
    }

    const markFullBtn = document.getElementById("markFullBtn");
    if (markFullBtn) {
        markFullBtn.addEventListener("click", () => {
            changeStatus(view, status === "full" ? "active" : "full");
        });
    }

    document.getElementById("dreamStatus").onclick = () => view.current() && requestDream(view.id);
    const dreamBtn = document.getElementById("dreamBtn");
    if (dreamBtn) {
        dreamBtn.addEventListener("click", () => {
            if (!view.current()) return;
            const source = dreamSource.value;
            const id = view.id;
            if (!source) {
                requestError.textContent = "Select a dream source first.";
                return;
            }
            if (!confirm(`Dream from ${source}?\n\nSuccess permanently locks this conversation. Chat will not switch models.`)) return;
            requestError.textContent = "";
            requestDream(id, { body: { source } });
        });
    }

    if (!canSend(status)) return;

    const input = document.getElementById("msgInput");
    const sendBtn = document.getElementById("sendBtn");

    input.addEventListener("input", () => {
        input.style.height = "auto";
        input.style.height = Math.min(input.scrollHeight, 160) + "px";
    });

    input.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            sendMessage(view);
        }
    });

    sendBtn.addEventListener("click", () => sendMessage(view));
}

// A navigation, dismissal or newer request (even for the same operation)
// invalidates all older callbacks, including a poll already in flight.
function nextDreamGeneration() {
    clearTimeout(dreamPollTimer);
    dreamPollTimer = null;
    return ++dreamGeneration;
}

function selectConversation(id) {
    selectionGeneration++;
    document.getElementById("refreshCheckpoints").disabled = false;
    activeConversationId = id;
    activeConversationStatus = null;
    findClose();
    renderNoConversation();
    requestError.textContent = "";
    chatNotice.textContent = pendingSends.has(id) ? "Reply pending…" : "";
    // Keep the existing deep link usable for recovery after a reload.
    const url = new URL(location.href);
    if (id) url.searchParams.set("conversation", id);
    else url.searchParams.delete("conversation");
    history.replaceState(history.state, "", url);
    nextDreamGeneration();
    dreamBackdrop.style.display = "none";
}

function setDreamControls(canStart) {
    const start = document.getElementById("dreamBtn");
    if (start) {
        start.hidden = !canStart;
        start.disabled = !canStart;
    }
    const status = document.getElementById("dreamStatus");
    if (status) status.hidden = canStart;
}

function clearDreamModal() {
    dreamPhase.classList.remove("done");
    dreamPhase.textContent = "Checking…";
    for (const id of ["dreamIdentity", "dreamSourceInfo", "dreamOutcome", "dreamModalLog", "dreamModalElapsed"]) {
        document.getElementById(id).textContent = "";
    }
    document.getElementById("dreamModalProgressFill").style.width = "0%";
}

dreamRefresh.onclick = () => requestDream(activeConversationId);
dreamClose.onclick = () => {
    // Re-read the conversation without reopening the result just dismissed.
    loadConversation(activeConversationId, false);
    refreshCheckpoints();
};

function dreamLog(text) {
    const log = document.getElementById("dreamModalLog");
    const line = document.createElement("div");
    line.className = "dream-log-line";
    line.textContent = text;
    log.appendChild(line);
    log.scrollTop = log.scrollHeight;
}

const dreamDiagnostics = {
    busy: "Busy. Refresh to check again.",
    needs_reconciliation: "Interrupted. Reconcile to verify the result without learning again.",
    retryable: "No effect committed. Retry requires the original source and settings.",
    blocked: "Blocked. Inspect the conversation and retained evidence manually. Do not restart learning.",
    idle: "No dream operation found.",
};

function displayDream(s) {
    document.getElementById("dreamIdentity").textContent = [
        s.operation_id && `Operation: ${s.operation_id}`,
        s.previous_operation_id && `Previous operation: ${s.previous_operation_id}`,
        s.revision != null && `Revision: ${s.revision}`,
    ].filter(Boolean).join("\n");
    document.getElementById("dreamSourceInfo").textContent = s.source ? `Source: ${s.source}` : "";
    const result = [];
    const verified = s.commit_status === "verified";
    if (verified) {
        if (s.outcome === "pending") result.push("Pending — no new model.");
        if (s.outcome === "published") result.push("Published — select explicitly to use.");
        if (s.generation) result.push(`Generation: ${s.generation}`);
        if (s.contribution_id) result.push(`Contribution: ${s.contribution_id}`);
    }
    if (s.candidate_generation) result.push(`Candidate generation (unverified): ${s.candidate_generation}`);
    if (s.candidate_contribution_id) result.push(`Candidate contribution (unverified): ${s.candidate_contribution_id}`);
    document.getElementById("dreamOutcome").textContent = result.join("\n");
    document.getElementById("dreamModalProgressFill").style.width = `${s.progress ?? 0}%`;
    if (s.elapsed != null) {
        const secs = Math.round(s.elapsed);
        document.getElementById("dreamModalElapsed").textContent = secs < 60 ? `${secs}s` : `${Math.floor(secs / 60)}m ${secs % 60}s`;
    }
    if (s.state === "running" && s.running === true && s.completed === false && s.operation_id && !s.error) {
        const phase = s.phase || "running";
        if (dreamPhase.textContent !== phase) {
            if (phase === "sft") dreamLog(`SFT pass — ${s.sft_steps} steps [${s.use_lora ? "LoRA adapter" : "direct weights"}]`);
            if (phase === "dpo") dreamLog(`DPO pass — ${s.dpo_steps} steps`);
            if (phase === "locking") dreamLog("Saving…");
        }
        dreamPhase.textContent = phase;
        return true;
    }
    const hasResult = (s.outcome === "published" && s.generation) || (s.outcome === "pending" && s.contribution_id);
    if (s.state === "completed" && verified && hasResult && s.operation_id &&
        s.completed === true && s.running === false && !s.error) {
        dreamPhase.textContent = "Completed";
        dreamPhase.classList.add("done");
        dreamLog("Complete. Conversation locked.");
    } else {
        dreamPhase.textContent = dreamDiagnostics[s.state] ? s.state.replaceAll("_", " ") : "Status unknown";
        dreamLog(dreamDiagnostics[s.state] || "Completion not verified. Refresh to check again.");
        if (s.error) dreamLog(`Error: ${s.error}`);
    }
    return false;
}

async function requestDream(id, { action = "", body, operationId, quiet = false, discover = false, diagnostic } = {}) {
    const generation = nextDreamGeneration();
    const current = () => id === activeConversationId && generation === dreamGeneration;
    dreamRetry.hidden = dreamReconcile.hidden = true;
    dreamRetry.onclick = dreamReconcile.onclick = null;
    dreamRefresh.disabled = !!body;
    setDreamControls(false);
    if (!operationId) clearDreamModal();
    if (!quiet && !discover) dreamBackdrop.style.display = "flex";
    if (diagnostic) dreamLog(diagnostic);
    let s;
    try {
        s = await apiDream(id, action, body, operationId);
        if (!current()) return;
        if (!s?.state || (operationId && operationId !== s.operation_id) ||
            (action === "/reconcile" && s.operation_id !== body.operation_id) ||
            (action === "/retry" && (s.previous_operation_id !== body.operation_id || s.operation_id === body.operation_id)) ||
            (body && action !== "/reconcile" && (s.status !== "started" || !s.operation_id))) {
            throw new Error("Unexpected dream operation response");
        }
    } catch (err) {
        if (!current()) return;
        if (body) {
            // A missing response is not a failed admission. Discover once; never replay a POST.
            refreshCheckpoints();
            return requestDream(id, { diagnostic: `Dream request failed: ${err.message}` });
        }
        dreamPhase.textContent = "Status unknown";
        dreamLog(`Error: ${err.message}. Refresh to check again.`);
        if (!quiet) dreamBackdrop.style.display = "flex";
        return;
    }
    dreamRefresh.disabled = false;
    setDreamControls(s.state === "idle" && !s.error);
    if (quiet || (discover && s.state === "idle" && !s.error)) return;
    dreamBackdrop.style.display = "flex";
    if (displayDream(s)) {
        dreamPollTimer = setTimeout(() => {
            if (current()) requestDream(id, { operationId: s.operation_id });
        }, 2000);
        return;
    }
    if (s.completed !== true || s.running !== false || !/^[0-9a-f]{32}$/.test(s.operation_id) ||
        !Number.isSafeInteger(s.revision) || s.revision < 0) return;
    const retry = s.state === "retryable" && s.allowed_action === "retry";
    const reconcile = s.state === "needs_reconciliation" && s.allowed_action === "reconcile";
    if (!retry && !reconcile) return;
    const button = retry ? dreamRetry : dreamReconcile;
    button.hidden = false;
    button.onclick = () => {
        if (!current()) return;
        if (retry && !confirm(`Retry learning from ${s.source}? Success permanently locks this conversation.`)) return;
        requestDream(id, { action: `/${s.allowed_action}`, body: { operation_id: s.operation_id, revision: s.revision } });
    };
}

function openUsernameEditor() {
    const display = document.getElementById("userNameDisplay");
    if (!display) return;
    const input = document.createElement("input");
    input.className = "chat-header-username-input";
    input.value = userName;
    display.replaceWith(input);
    input.focus();
    input.select();

    const commit = () => {
        const newName = input.value.trim() || userName;
        userName = newName;
        const span = document.createElement("span");
        span.className = "chat-header-username";
        span.id = "userNameDisplay";
        span.title = "Click to change";
        span.textContent = newName;
        span.addEventListener("click", openUsernameEditor);
        input.replaceWith(span);
    };
    input.addEventListener("blur", commit);
    input.addEventListener("keydown", (e) => {
        if (e.key === "Enter")  { input.blur(); }
        if (e.key === "Escape") { input.value = userName; input.blur(); }
    });
}

function escapeHtml(str) {
    return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function formatTimestamp(isoString) {
    if (!isoString) return "";
    try {
        const d = new Date(isoString);
        return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    } catch {
        return "";
    }
}

function appendRecollection(memory, beforeEl = null) {
    const messages = document.getElementById("messages");

    const empty = messages.querySelector(".empty-state");
    if (empty) empty.remove();

    const block = document.createElement("div");
    block.className = "message recollection";

    const label = document.createElement("div");
    label.className = "recollection-label";
    const sourceLink = document.createElement("a");
    sourceLink.className = "recollection-source";
    sourceLink.href = `/chat/?conversation=${encodeURIComponent(memory.conv_id)}`;
    sourceLink.textContent = memory.conv_title;
    sourceLink.title = "Open source conversation";
    label.innerHTML = `<span>Recollection</span>`;
    label.appendChild(sourceLink);

    const pair = document.createElement("div");
    pair.className = "recollection-pair";

    const userTurn = document.createElement("div");
    userTurn.className = "recollection-turn";
    userTurn.innerHTML = `
        <div class="recollection-turn-label">${escapeHtml(memory.anchor_user_name)}</div>
        <div class="recollection-turn-user">${escapeHtml(memory.anchor_user_turn)}</div>
    `;

    const asstTurn = document.createElement("div");
    asstTurn.className = "recollection-turn";
    asstTurn.innerHTML = `
        <div class="recollection-turn-label">Scout</div>
        <div class="recollection-turn-assistant">${escapeHtml(memory.anchor_assistant_turn)}</div>
    `;

    pair.appendChild(userTurn);
    pair.appendChild(asstTurn);
    block.appendChild(label);
    block.appendChild(pair);

    if (beforeEl && beforeEl.parentNode === messages) {
        messages.insertBefore(block, beforeEl);
    } else {
        messages.appendChild(block);
    }
    messages.scrollTop = messages.scrollHeight;

    return block;
}

function appendMessage(role, content, streaming = false, timestamp = null, messageIndex = null, msgUserName = null) {
    const messages = document.getElementById("messages");

    const empty = messages.querySelector(".empty-state");
    if (empty) empty.remove();

    const msg = document.createElement("div");
    msg.className = `message ${role}`;
    if (messageIndex !== null) msg.dataset.index = messageIndex;

    const meta = document.createElement("div");
    meta.className = "message-meta";

    const speaker = document.createElement("span");
    speaker.className = "message-speaker";
    if (role === "user") {
        speaker.textContent = msgUserName || userName;
    } else {
        speaker.textContent = "Scout";
    }

    const ts = document.createElement("span");
    ts.className = "message-timestamp";
    ts.textContent = timestamp ? formatTimestamp(timestamp) : formatTimestamp(new Date().toISOString());

    meta.appendChild(speaker);
    meta.appendChild(ts);

    if (messageIndex !== null && isEditable(activeConversationStatus)) {
        const editBtn = document.createElement("button");
        editBtn.className = "message-edit-btn";
        editBtn.textContent = "Edit";
        editBtn.addEventListener("click", () => startEditMessage(msg));
        meta.appendChild(editBtn);
    }

    const bubble = document.createElement("div");
    bubble.className = "message-bubble" + (streaming ? " streaming" : "");
    bubble.textContent = content;

    msg.appendChild(meta);
    msg.appendChild(bubble);
    messages.appendChild(msg);
    messages.scrollTop = messages.scrollHeight;

    return bubble;
}

function startEditMessage(msgEl) {
    const view = captureView();
    if (!msgEl.isConnected) return;
    const bubble = msgEl.querySelector(".message-bubble");
    if (!bubble || bubble.querySelector("textarea")) return;

    const originalText = bubble.textContent;
    const index = parseInt(msgEl.dataset.index, 10);

    msgEl.classList.add("editing");
    bubble.innerHTML = "";

    const textarea = document.createElement("textarea");
    textarea.className = "message-edit-textarea";
    textarea.value = originalText;
    textarea.rows = Math.max(4, originalText.split("\n").length + 1);

    const actions = document.createElement("div");
    actions.className = "message-edit-actions";

    const saveBtn = document.createElement("button");
    saveBtn.textContent = "Save";
    saveBtn.className = "message-edit-save";

    const cancelBtn = document.createElement("button");
    cancelBtn.textContent = "Cancel";
    cancelBtn.className = "message-edit-cancel";

    actions.appendChild(saveBtn);
    actions.appendChild(cancelBtn);
    bubble.appendChild(textarea);
    bubble.appendChild(actions);
    textarea.focus();
    textarea.setSelectionRange(textarea.value.length, textarea.value.length);

    const cancel = () => {
        msgEl.classList.remove("editing");
        bubble.textContent = originalText;
    };

    cancelBtn.addEventListener("click", cancel);

    saveBtn.addEventListener("click", () => {
        const newText = textarea.value.trim();
        if (!newText || !view.current() || !msgEl.isConnected) return;
        mutateTranscript(view, () => apiEditMessage(view.id, index, newText), "Edit");
    });

    textarea.addEventListener("keydown", (e) => {
        if (e.key === "Escape") { cancel(); }
    });
}

function setBusy(busy) {
    for (const control of document.querySelectorAll(
        "#msgInput, #sendBtn, #markFullBtn, .message-edit-btn, .message-edit-save, .message-edit-cancel"
    )) {
        const composer = control.id === "msgInput" || control.id === "sendBtn";
        control.disabled = busy || (composer && !canSend(activeConversationStatus));
    }
}

async function mutateTranscript(view, mutate, label) {
    if (!view.current() || !isEditable(activeConversationStatus) || pendingSends.has(view.id)) return;
    countSequence++;
    setBusy(true);
    requestError.textContent = "";
    try {
        await mutate();
    } catch {
        if (!view.current()) return;
        setBusy(false);
        requestError.textContent = `${label} failed. Reload to check the conversation or retry.`;
        return;
    }
    if (view.current()) loadConversation(view.id);
}

function changeStatus(view, status) {
    mutateTranscript(view, () => apiSetStatus(view.id, status), "Status update");
}

const BLOCK_SIZE = 1024;

async function updateTokenBar(messages) {
    const view = captureView();
    const sequence = ++countSequence;
    if (pendingSends.has(view.id)) return;
    const bar = document.getElementById("tokenBar");
    const fill = document.getElementById("tokenBarFill");
    const count = document.getElementById("tokenBarCount");

    if (!bar || !messages || messages.length === 0) {
        if (bar) bar.style.display = "none";
        return;
    }

    const promptParts = [];
    for (const msg of messages) {
        const speaker = msg.role === "user" ? (msg.user_name || "Trey") : "Scout";
        promptParts.push(`[${speaker}] ${msg.content}`);
    }
    promptParts.push("[Scout]");
    const promptText = promptParts.join("\n\n");

    const tokenCount = await apiCountTokens(promptText);
    if (!view.current() || sequence !== countSequence) return;
    if (tokenCount === null) {
        requestError.textContent ||= "Token count unavailable. Reload to retry.";
        if (bar) bar.style.display = "none";
        return;
    }

    const pct = Math.min(tokenCount / BLOCK_SIZE, 1.0);

    bar.style.display = "flex";
    fill.style.width = (pct * 100).toFixed(1) + "%";
    fill.className = "token-bar-fill" + (pct >= 1.0 ? " danger" : pct > 0.7 ? " warn" : "");
    count.textContent = `${tokenCount.toLocaleString()} / ${BLOCK_SIZE.toLocaleString()} tokens`;

    // Auto-mark full when context hits 100%
    if (pct >= 1.0 && canSend(activeConversationStatus)) {
        changeStatus(view, "full");
    }
}

function renderMessages(messages, status = "active") {
    const container = document.getElementById("messages");
    container.innerHTML = "";

    if (messages.length === 0) {
        container.innerHTML = `<div class="empty-state">Start the conversation.</div>`;
        updateTokenBar([]);
        return;
    }

    for (let i = 0; i < messages.length; i++) {
        const msg = messages[i];
        appendMessage(msg.role, msg.content, false, msg.timestamp, i, msg.user_name);
        // Render persisted recollection after the user message that triggered it
        if (msg.injected_memory) {
            appendRecollection(msg.injected_memory);
        }
    }
    updateTokenBar(messages);
}

// Every persisted render, including completion of a send, gets a fresh
// generation. No two outstanding reads can own the same message panel.
async function loadConversation(id, resumeDream = true, { warning = "", error = "" } = {}) {
    selectConversation(id);
    const view = captureView();
    if (warning) chatNotice.textContent = warning;
    requestError.textContent = error;
    let conv;
    try {
        conv = await apiGetConversation(id);
        if (conv.id !== id || !Array.isArray(conv.messages)) throw new Error("Invalid conversation");
    } catch {
        if (!view.current()) return;
        requestError.textContent = `${error} Cannot load conversation. Reload to check saved messages.`.trim();
        // A retained intent may still explain a missing conversation.
        if (resumeDream) requestDream(id, { discover: true });
        return;
    }
    if (!view.current()) return;
    activeConversationStatus = conv.status || "active";
    renderChatPanel(activeConversationStatus);
    renderMessages(conv.messages, activeConversationStatus);
    refreshSidebar();
    requestDream(id, { discover: true, quiet: !resumeDream });
    if (pendingSends.has(id)) setBusy(true);
    else if (canSend(activeConversationStatus)) document.getElementById("msgInput").focus();
}

async function sendMessage(view) {
    if (!view.current() || pendingSends.has(view.id) || !canSend(activeConversationStatus)) return;
    if (!checkpointSelect.value) {
        requestError.textContent = "Select a checkpoint first.";
        return;
    }
    requestError.textContent = "";
    const input = document.getElementById("msgInput");
    const text = input.value.trim();
    if (!text) return;

    input.value = "";
    input.style.height = "auto";
    chatNotice.textContent = "";
    pendingSends.set(view.id, view.generation);
    countSequence++;
    setBusy(true);

    const userTs = new Date().toISOString();
    appendMessage("user", text, false, userTs, null, userName);

    const bubble = appendMessage("assistant", "", true, new Date().toISOString(), null, null);

    let accumulated = "";
    let error = "";
    let warning = "";
    let completed = false;

    try {
        const res = await fetch(`/api/chat/conversations/${view.id}/message`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                conversation_id: view.id,
                message: text,
                checkpoint: checkpointSelect.value,
                active_modules: activeModules,
                generation: generationParams,
                user_name: userName,
            }),
        });

        if (!res.ok) {
            const reason = res.status === 422 ? "invalid checkpoint or request" : "check the conversation and checkpoint";
            error = `Chat request failed (HTTP ${res.status}): ${reason}.`;
            return;
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            if (!view.current()) continue; // Drain without touching a reselected view.

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split("\n");
            buffer = lines.pop();

            for (const line of lines) {
                if (!line.startsWith("data: ")) continue;
                const payload = JSON.parse(line.slice(6));

                if (payload.error) throw new Error(payload.error);
                if (payload.done) {
                    completed = true;
                    bubble.classList.remove("streaming");
                    break;
                }

                if (payload.retrieval_warning) {
                    warning = "Memory retrieval unavailable. Continuing without recalled context.";
                    chatNotice.textContent = warning;
                }

                if (payload.memory) {
                    // Insert recollection block before the streaming bubble
                    appendRecollection(payload.memory, bubble.closest(".message"));
                }

                if (payload.token) {
                    accumulated += payload.token;
                    bubble.textContent = accumulated;
                    document.getElementById("messages").scrollTop = document.getElementById("messages").scrollHeight;
                }
            }
        }

        if (view.current() && !completed) throw new Error("Stream ended early");
    } catch {
        error = "Chat request failed. Check saved messages before sending again.";
    } finally {
        if (pendingSends.get(view.id) === view.generation) {
            pendingSends.delete(view.id);
            // On return to A, only trigger a fresh read; never transfer old
            // tokens, diagnostics, or control state to that new selection.
            if (activeConversationId === view.id) {
                const notices = view.current() ? { warning, error } : {};
                loadConversation(view.id, true, notices);
                if (notices.error) refreshCheckpoints();
            }
        }
    }
}

// ── Generation settings ──────────────────────────────────────────────────────

function bindSlider(id, valId, decimals, onChange) {
    const slider = document.getElementById(id);
    const display = document.getElementById(valId);
    const update = () => {
        const v = parseFloat(slider.value);
        display.textContent = decimals > 0 ? v.toFixed(decimals) : String(Math.round(v));
        onChange(v);
    };
    slider.addEventListener("input", update);
    return (value) => {
        slider.value = value;
        update();
    };
}

async function initGenerationSettings() {
    generationDefaults = await apiGenerationDefaults();
    generationParams = { ...generationDefaults };

    const setTemperature = bindSlider("genTemperature", "genTemperatureVal", 2,
        v => { generationParams.temperature = v; });
    const setVocabulary = bindSlider("genVocabulary", "genVocabularyVal", 0,
        v => { generationParams.vocabulary = Math.round(v); });
    const setRepPenalty = bindSlider("genRepPenalty", "genRepPenaltyVal", 2,
        v => { generationParams.rep_penalty = v; });
    const setMaxTokens = bindSlider("genMaxTokens", "genMaxTokensVal", 0,
        v => { generationParams.max_new_tokens = Math.round(v); });

    setTemperature(generationDefaults.temperature);
    setVocabulary(generationDefaults.vocabulary);
    setRepPenalty(generationDefaults.rep_penalty);
    setMaxTokens(generationDefaults.max_new_tokens);

    document.getElementById("genResetBtn").addEventListener("click", () => {
        setTemperature(generationDefaults.temperature);
        setVocabulary(generationDefaults.vocabulary);
        setRepPenalty(generationDefaults.rep_penalty);
        setMaxTokens(generationDefaults.max_new_tokens);
    });
}

// ── Module toggles ──────────────────────────────────────────────────────────

let activeModules = null;

function updateModuleToggles(numModules) {
    const container = document.getElementById("moduleToggles");
    container.innerHTML = "";

    if (numModules <= 1) return syncActiveModules();

    const labelEl = document.createElement("span");
    labelEl.className = "module-toggles-label";
    labelEl.textContent = "Modules";
    container.appendChild(labelEl);

    const names = ["Linguistic foundation", "Conversational", "Reflective", "Inner voice"];

    for (let i = 0; i < numModules; i++) {
        const row = document.createElement("div");
        row.className = "module-toggle-row";

        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.id = `moduleCb${i}`;
        cb.checked = true;
        if (i === 0) cb.disabled = true;

        const lbl = document.createElement("label");
        lbl.htmlFor = `moduleCb${i}`;
        lbl.innerHTML = `Module ${i} <span class="module-tag">${names[i] || ""}</span>`;

        cb.addEventListener("change", syncActiveModules);
        row.appendChild(cb);
        row.appendChild(lbl);
        container.appendChild(row);
    }

    syncActiveModules();
}

function syncActiveModules() {
    const checkboxes = document.querySelectorAll(".module-toggle-row input[type=checkbox]");
    if (checkboxes.length === 0) {
        activeModules = null;
        return;
    }
    activeModules = [];
    checkboxes.forEach((cb, i) => { if (cb.checked) activeModules.push(i); });
}

// ── Checkpoint selector ──────────────────────────────────────────────────────

function selectedModuleCount() {
    return Number(checkpointSelect.selectedOptions[0]?.dataset.modules || 1);
}

function populateSelector(select, choices, previous, placeholder) {
    select.replaceChildren(new Option(placeholder, ""));
    for (const ckpt of choices) {
        const option = new Option(ckpt.label, ckpt.filename);
        option.dataset.modules = ckpt.num_modules || 1;
        select.add(option);
    }
    select.value = choices.some(c => c.filename === previous) ? previous : "";
}

async function refreshCheckpoints(initial = false) {
    const owner = captureView();
    const sequence = ++checkpointSequence;
    const current = () => sequence === checkpointSequence && owner.current();
    const refresh = document.getElementById("refreshCheckpoints");
    const notice = document.getElementById("checkpointNotice");
    refresh.disabled = true;
    try {
        const choices = await apiListCheckpoints();
        if (!current()) return;
        const sources = choices.filter(c => c.filename === "latest.pt" || /^export:[0-9a-f]{32}$/.test(c.filename));
        const chat = initial ? "latest.pt" : checkpointSelect.value;
        const source = initial ? "latest.pt" : dreamSource.value;
        const modules = selectedModuleCount();
        populateSelector(checkpointSelect, choices, chat, "Select a checkpoint…");
        populateSelector(dreamSource, sources, source, "Select a dream source…");
        if (initial || chat !== checkpointSelect.value || modules !== selectedModuleCount()) {
            updateModuleToggles(selectedModuleCount());
        }
        notice.textContent = chat !== checkpointSelect.value || source !== dreamSource.value
            ? "Checkpoint or dream source unavailable. Select a replacement explicitly." : "";
    } catch {
        if (current()) notice.textContent = "Cannot list checkpoints. Refresh to retry.";
    } finally {
        if (current()) refresh.disabled = false;
    }
}

checkpointSelect.addEventListener("change", () => updateModuleToggles(selectedModuleCount()));
document.getElementById("refreshCheckpoints").addEventListener("click", () => refreshCheckpoints());

// ── Find in conversation ──────────────────────────────────────────────────────

const _find = {
    matches: [],   // array of { node: Text, start: int, end: int, mark: Element }
    current: -1,
    query: "",
};

function findOpen() {
    const bar = document.getElementById("findBar");
    if (!bar) return;
    bar.classList.add("visible");
    const input = document.getElementById("findInput");
    input.focus();
    input.select();
}
window.findOpen = findOpen;

function findClose() {
    const bar = document.getElementById("findBar");
    if (bar) bar.classList.remove("visible");
    findClear();
    document.getElementById("findInput").value = "";
    document.getElementById("findCount").textContent = "";
}

function findClear() {
    for (const m of _find.matches) {
        const mark = m.mark;
        if (mark && mark.parentNode) {
            mark.parentNode.replaceChild(document.createTextNode(mark.textContent), mark);
        }
    }
    // Normalize text nodes in messages container
    const container = document.getElementById("messages");
    if (container) container.normalize();
    _find.matches = [];
    _find.current = -1;
    _find.query = "";
}

function findRun(query) {
    findClear();
    if (!query) {
        document.getElementById("findCount").textContent = "";
        document.getElementById("findInput").classList.remove("find-bar-no-match");
        return;
    }

    _find.query = query;
    const container = document.getElementById("messages");
    if (!container) return;

    const lower = query.toLowerCase();
    const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT, null);
    const ranges = [];

    let node;
    while ((node = walker.nextNode())) {
        const text = node.textContent;
        const textLower = text.toLowerCase();
        let pos = 0;
        while (true) {
            const idx = textLower.indexOf(lower, pos);
            if (idx === -1) break;
            ranges.push({ node, start: idx, end: idx + query.length });
            pos = idx + 1;
        }
    }

    // Wrap matches in <mark> elements — walk in reverse to preserve offsets
    // Group by node first so we can process each node's ranges together
    const byNode = new Map();
    for (const r of ranges) {
        if (!byNode.has(r.node)) byNode.set(r.node, []);
        byNode.get(r.node).push(r);
    }

    for (const [textNode, nodeRanges] of byNode) {
        // Sort descending by start so splitting doesn't shift offsets
        nodeRanges.sort((a, b) => b.start - a.start);
        let current = textNode;
        for (const r of nodeRanges) {
            const after = current.splitText(r.end);
            const matched = current.splitText(r.start);
            const mark = document.createElement("mark");
            mark.className = "find-highlight";
            matched.parentNode.replaceChild(mark, matched);
            mark.appendChild(matched);
            _find.matches.unshift({ node: matched, start: r.start, end: r.end, mark });
            current = after;
        }
    }

    const input = document.getElementById("findInput");
    if (_find.matches.length === 0) {
        input.classList.add("find-bar-no-match");
        document.getElementById("findCount").textContent = "No results";
        return;
    }

    input.classList.remove("find-bar-no-match");
    findGoTo(0);
}

function findGoTo(index) {
    if (_find.matches.length === 0) return;
    const clamped = ((index % _find.matches.length) + _find.matches.length) % _find.matches.length;

    if (_find.current >= 0 && _find.matches[_find.current]) {
        _find.matches[_find.current].mark.classList.remove("find-current");
    }

    _find.current = clamped;
    const m = _find.matches[clamped];
    m.mark.classList.add("find-current");
    m.mark.scrollIntoView({ block: "center", behavior: "smooth" });

    const total = _find.matches.length;
    document.getElementById("findCount").textContent = `${clamped + 1}/${total}`;
}

function initFindBar() {
    const input = document.getElementById("findInput");
    const prevBtn = document.getElementById("findPrev");
    const nextBtn = document.getElementById("findNext");
    const closeBtn = document.getElementById("findClose");

    let debounceTimer = null;
    input.addEventListener("input", () => {
        clearTimeout(debounceTimer);
        debounceTimer = setTimeout(() => findRun(input.value.trim()), 120);
    });

    input.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
            e.preventDefault();
            if (e.shiftKey) findGoTo(_find.current - 1);
            else findGoTo(_find.current + 1);
        } else if (e.key === "Escape") {
            findClose();
        }
    });

    prevBtn.addEventListener("click", () => findGoTo(_find.current - 1));
    nextBtn.addEventListener("click", () => findGoTo(_find.current + 1));
    closeBtn.addEventListener("click", findClose);

    document.addEventListener("keydown", (e) => {
        if ((e.ctrlKey || e.metaKey) && e.key === "f") {
            e.preventDefault();
            findOpen();
        }
    });
}

// ── LoRA memory meter ────────────────────────────────────────────────────────

async function initMemoryMeter() {
    let data;
    try {
        const res = await fetch("/api/chat/lora-memory");
        if (!res.ok) return;
        data = await res.json();
    } catch { return; }

    const meter = document.getElementById("memoryMeter");
    const count = document.getElementById("memoryMeterCount");

    if (!data) return;

    meter.style.display = "";
    const n = data.total_merged;
    count.textContent = n === 1 ? "1 conversation" : `${n} conversations`;
    count.title = n === 0
        ? "No conversations merged into memory yet"
        : `${n} dream cycle${n === 1 ? "" : "s"} folded into Scout's base memory`;
}

// ── Init ─────────────────────────────────────────────────────────────────────

document.getElementById("newConvBtn").addEventListener("click", async () => {
    selectConversation(null);
    const view = captureView();
    try {
        const conv = await apiNewConversation();
        if (view.current()) loadConversation(conv.id);
    } catch {
        if (view.current()) requestError.textContent = "Creation failed. Reload to check your conversations.";
    }
});

initFindBar();
await Promise.all([refreshCheckpoints(true), initGenerationSettings(), initMemoryMeter()]);

const params = new URLSearchParams(window.location.search);
const deepLinkId = params.get("conversation");
if (!selectionGeneration) {
    if (deepLinkId) loadConversation(deepLinkId);
    refreshSidebar();
}
