import { insertNav } from "./nav.js";

insertNav();

let activeConversationId = null;
let activeConversationStatus = "active";
let isStreaming = false;
const checkpointSelect = document.getElementById("checkpointSelect");
const dreamSource = document.getElementById("dreamSource");
const requestError = document.getElementById("requestError");
const dreamClose = document.getElementById("dreamClose");
let generationDefaults = null;
let generationParams = {};
let userName = "Trey";
let dreamPollTimer = null;

// ── API ──────────────────────────────────────────────────────────────────────

async function apiListConversations() {
    const res = await fetch("/api/chat/conversations");
    return res.json();
}

async function apiNewConversation() {
    const res = await fetch("/api/chat/conversations", { method: "POST" });
    return res.json();
}

async function apiGetConversation(id) {
    const res = await fetch(`/api/chat/conversations/${id}`);
    if (!res.ok) return null;
    return res.json();
}

async function apiDeleteConversation(id) {
    const res = await fetch(`/api/chat/conversations/${id}`, { method: "DELETE" });
    return res.ok;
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
    await fetch(`/api/chat/conversations/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title }),
    });
}

async function apiEditMessage(conversationId, messageIndex, content) {
    const res = await fetch(`/api/chat/conversations/${conversationId}/messages/${messageIndex}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content }),
    });
    return res.ok;
}

async function apiSetStatus(conversationId, status) {
    const res = await fetch(`/api/chat/conversations/${conversationId}/status`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status }),
    });
    return res.ok;
}

async function apiStartDream(conversationId, source) {
    const res = await fetch(`/api/chat/conversations/${conversationId}/dream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source }),
    });
    await checkResponse(res);
}

async function apiDreamStatus(conversationId) {
    const res = await fetch(`/api/chat/conversations/${conversationId}/dream`);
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
    return { active: "", full: "Full", training: "Training…", locked: "🔒" }[status] || "";
}

function isEditable(status) {
    return status === "active" || status === "full";
}

function canSend(status) {
    return status === "active";
}

// ── Sidebar ──────────────────────────────────────────────────────────────────

async function refreshSidebar() {
    const convs = await apiListConversations();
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
                    await apiRenameConversation(conv.id, newTitle);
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
            const ok = await apiDeleteConversation(conv.id);
            if (ok) {
                if (activeConversationId === conv.id) {
                    activeConversationId = null;
                    activeConversationStatus = "active";
                    renderNoConversation();
                }
                refreshSidebar();
            }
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
                ${training ? `<span class="conv-status-badge training">Training…</span>` : ""}
                ${full && !training ? `<span class="conv-status-badge full">Full</span>` : ""}
                ${full && !training && !locked ? `<button class="conv-action-btn dream-btn" id="dreamBtn">Commit to memory</button>` : ""}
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
            <span class="input-area-msg">${locked ? "This conversation is locked. It is part of Scout's permanent record." : "Training in progress…"}</span>
        </div>`}
    `;

    if (!locked) {
        document.getElementById("userNameDisplay").addEventListener("click", openUsernameEditor);
    }

    const markFullBtn = document.getElementById("markFullBtn");
    if (markFullBtn) {
        markFullBtn.addEventListener("click", async () => {
            const newStatus = status === "full" ? "active" : "full";
            const ok = await apiSetStatus(activeConversationId, newStatus);
            if (ok) {
                activeConversationStatus = newStatus;
                await loadConversation(activeConversationId);
            }
        });
    }

    const dreamBtn = document.getElementById("dreamBtn");
    if (dreamBtn) {
        dreamBtn.addEventListener("click", async () => {
            const source = dreamSource.value;
            const id = activeConversationId;
            if (!source) {
                requestError.textContent = "Select a dream source first.";
                return;
            }
            if (!confirm(`Dream from ${source}?\n\nSuccess permanently locks this conversation. Chat will not switch models.`)) return;
            requestError.textContent = "";
            dreamBtn.disabled = true;
            try {
                await apiStartDream(id, source);
                if (id !== activeConversationId) return;
                activeConversationStatus = "training";
                renderChatPanel("training");
                startDreamPoll(id, source);
            } catch (err) {
                requestError.textContent = `Dream request failed: ${err.message}`;
                dreamBtn.disabled = false;
                await refreshCheckpoints();
            }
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
            sendMessage();
        }
    });

    sendBtn.addEventListener("click", sendMessage);
}

function openDreamModal(source) {
    dreamClose.hidden = true;
    document.getElementById("dreamSourceInfo").textContent = `Source: ${source || "checking…"}`;
    document.getElementById("dreamOutcome").textContent = "";
    document.getElementById("dreamModalPhase").classList.remove("done");
    document.getElementById("dreamModalBackdrop").style.display = "flex";
    document.getElementById("dreamModalLog").innerHTML = "";
    document.getElementById("dreamModalProgressFill").style.width = "0%";
    document.getElementById("dreamModalPhase").textContent = "starting";
    document.getElementById("dreamModalElapsed").textContent = "";
}

dreamClose.addEventListener("click", async () => {
    document.getElementById("dreamModalBackdrop").style.display = "none";
    await refreshCheckpoints();
    // A failed finalization may leave status at training. Don't reopen the same result.
    await loadConversation(activeConversationId, false);
});

function dreamLog(text) {
    const log = document.getElementById("dreamModalLog");
    const line = document.createElement("div");
    line.className = "dream-log-line";
    line.textContent = text;
    log.appendChild(line);
    log.scrollTop = log.scrollHeight;
}

function startDreamPoll(conversationId, source) {
    stopDreamPoll();
    openDreamModal(source);
    let lastPhase = null;

    const poll = async () => {
        let s;
        try {
            s = await apiDreamStatus(conversationId);
            if (s.phase === "none" && !s.error && !s.outcome) throw new Error("No dream status available");
        } catch (err) {
            if (conversationId !== activeConversationId) return;
            document.getElementById("dreamModalPhase").textContent = "Status unknown";
            dreamLog(`Error: ${err.message}. Reopen the conversation to check again.`);
            dreamClose.hidden = false;
            return;
        }
        if (conversationId !== activeConversationId) return;
        document.getElementById("dreamSourceInfo").textContent = `Source: ${s.source || source}`;
        const result = [];
        if (s.outcome === "pending") result.push("Pending — no new model.");
        if (s.outcome === "published") result.push("Published — select explicitly to use.");
        if (s.generation) result.push(`Generation: ${s.generation}`);
        if (s.contribution_id) result.push(`Contribution: ${s.contribution_id}`);
        document.getElementById("dreamOutcome").textContent = result.join(" ");

        // Update progress bar
        const fill = document.getElementById("dreamModalProgressFill");
        if (fill) fill.style.width = `${s.progress}%`;

        // Update phase label
        const phaseEl = document.getElementById("dreamModalPhase");
        if (phaseEl) phaseEl.textContent = s.phase;

        // Log phase transitions
        if (s.phase !== lastPhase) {
            lastPhase = s.phase;
            if (s.phase === "sft") {
                const mode = s.use_lora ? "LoRA adapter" : "direct weights";
                dreamLog(`SFT pass — ${s.sft_steps} steps [${mode}]`);
            } else if (s.phase === "dpo") {
                dreamLog(`DPO pass — ${s.dpo_steps} steps`);
            } else if (s.phase === "locking") {
                dreamLog("Saving…");
            }
        }

        // Update elapsed
        const elapsedEl = document.getElementById("dreamModalElapsed");
        if (elapsedEl && s.elapsed != null) {
            const secs = Math.round(s.elapsed);
            elapsedEl.textContent = secs < 60 ? `${secs}s` : `${Math.floor(secs/60)}m ${secs%60}s`;
        }

        if (s.completed || s.error) {
            if (s.error) {
                phaseEl.textContent = "Error";
                dreamLog(`Error: ${s.error}`);
            } else {
                phaseEl.classList.add("done");
                dreamLog("Complete. Conversation locked.");
            }
            dreamClose.hidden = false;
            return;
        }
        dreamPollTimer = setTimeout(poll, 2000);
    };
    poll();
}

function stopDreamPoll() {
    if (dreamPollTimer) { clearTimeout(dreamPollTimer); dreamPollTimer = null; }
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

    if (isEditable(activeConversationStatus)) {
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

    saveBtn.addEventListener("click", async () => {
        const newText = textarea.value.trim();
        if (!newText) return;
        msgEl.classList.remove("editing");
        bubble.textContent = newText;
        if (!isNaN(index) && activeConversationId) {
            await apiEditMessage(activeConversationId, index, newText);
        }
    });

    textarea.addEventListener("keydown", (e) => {
        if (e.key === "Escape") { cancel(); }
    });
}

const BLOCK_SIZE = 1024;

async function updateTokenBar(messages) {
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
    if (tokenCount === null) {
        if (bar) bar.style.display = "none";
        return;
    }

    const pct = Math.min(tokenCount / BLOCK_SIZE, 1.0);

    bar.style.display = "flex";
    fill.style.width = (pct * 100).toFixed(1) + "%";
    fill.className = "token-bar-fill" + (pct >= 1.0 ? " danger" : pct > 0.7 ? " warn" : "");
    count.textContent = `${tokenCount.toLocaleString()} / ${BLOCK_SIZE.toLocaleString()} tokens`;

    // Auto-mark full when context hits 100%
    if (
        pct >= 1.0 &&
        activeConversationStatus === "active" &&
        activeConversationId
    ) {
        const ok = await apiSetStatus(activeConversationId, "full");
        if (ok) {
            activeConversationStatus = "full";
            await loadConversation(activeConversationId);
        }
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

async function loadConversation(id, resumeDream = true) {
    activeConversationId = id;
    stopDreamPoll();
    findClose();

    const conv = await apiGetConversation(id);
    if (!conv) return;

    activeConversationStatus = conv.status || "active";

    renderChatPanel(activeConversationStatus);
    renderMessages(conv.messages, activeConversationStatus);
    refreshSidebar();

    // Resume dream poll if training was in progress when we navigated away
    if (resumeDream && activeConversationStatus === "training") {
        startDreamPoll(id);
    }

    if (canSend(activeConversationStatus)) {
        document.getElementById("msgInput").focus();
    }
}

async function sendMessage() {
    if (isStreaming || !activeConversationId) return;
    if (!canSend(activeConversationStatus)) return;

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
    input.disabled = true;
    document.getElementById("sendBtn").disabled = true;
    isStreaming = true;

    const userTs = new Date().toISOString();
    appendMessage("user", text, false, userTs, null, userName);

    const bubble = appendMessage("assistant", "", true, new Date().toISOString(), null, null);

    let accumulated = "";

    try {
        const res = await fetch(`/api/chat/conversations/${activeConversationId}/message`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                conversation_id: activeConversationId,
                message: text,
                checkpoint: checkpointSelect.value,
                active_modules: activeModules,
                generation: generationParams,
                user_name: userName,
            }),
        });

        await checkResponse(res);

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split("\n");
            buffer = lines.pop();

            for (const line of lines) {
                if (!line.startsWith("data: ")) continue;
                const payload = JSON.parse(line.slice(6));

                if (payload.error) throw new Error(payload.error);
                if (payload.done) {
                    bubble.classList.remove("streaming");
                    break;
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

    } catch (err) {
        bubble.classList.remove("streaming");
        requestError.textContent = `Chat request failed: ${err.message}`;
        await refreshCheckpoints();
    } finally {
        isStreaming = false;
        input.disabled = false;
        document.getElementById("sendBtn").disabled = false;
        input.focus();
        refreshSidebar();
        const conv = await apiGetConversation(activeConversationId);
        if (conv) {
            activeConversationStatus = conv.status || "active";
            renderMessages(conv.messages, activeConversationStatus);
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
    const refresh = document.getElementById("refreshCheckpoints");
    const notice = document.getElementById("checkpointNotice");
    refresh.disabled = true;
    try {
        const choices = await apiListCheckpoints();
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
    } catch (err) {
        notice.textContent = `Cannot list checkpoints: ${err.message}`;
    } finally {
        refresh.disabled = false;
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
    const conv = await apiNewConversation();
    activeConversationId = conv.id;
    activeConversationStatus = "active";
    renderChatPanel("active");
    renderMessages([]);
    await refreshSidebar();
    document.getElementById("msgInput").focus();
});

initFindBar();
await Promise.all([refreshCheckpoints(true), initGenerationSettings(), initMemoryMeter()]);

const params = new URLSearchParams(window.location.search);
const deepLinkId = params.get("conversation");
if (deepLinkId) {
    await refreshSidebar();
    await loadConversation(deepLinkId);
} else {
    refreshSidebar();
}
