const statusOperations = ["download", "normalize", "tokenize", "append"];
const hasText = value => typeof value === "string" && value.trim().length > 0;
const active = state => state === "starting" || state === "running";

function validStatus(data, name) {
  if (data?.name !== name) return false;
  const { state, operation, job_id, downloaded, normalized, tokenized } = data;
  if (state === "idle") {
    if (operation !== null || job_id !== null) return false;
  } else {
    if (!statusOperations.includes(operation) || !hasText(job_id)) return false;
    if (!active(state) && state !== "complete" && state !== "failed") return false;
  }
  return [downloaded, normalized, tokenized].every(value => typeof value === "boolean")
    && (!normalized || downloaded) && (!tokenized || normalized)
    && [data.downloaded_bytes, data.total_bytes].every(n => Number.isSafeInteger(n) && n >= 0)
    && data.downloading === (active(state) && operation === "download")
    && data.complete === (state === "complete")
    && (state === "failed" ? hasText(data.error) : data.error === null);
}

class DatasetCard extends HTMLElement {
  connectedCallback() {
    this.datasetName = this.getAttribute("name");

    this.innerHTML = `
      <div class="dataset-card">
        <h3></h3>
        <div class="status">Checking...</div>
        <progress value="0" max="100" style="width:100%"></progress>
        <div class="pipeline-status" style="font-size:0.85em; color:#888; margin: 4px 0 8px;"></div>
        <div class="controls">
          <button class="refresh secondary" hidden>Refresh status</button>
          <button class="download">Download</button>
          <button class="normalize secondary" style="display:none">Normalize</button>
          <button class="renormalize secondary" style="display:none">Re-normalize</button>
          <button class="tokenize secondary" style="display:none">Tokenize</button>
          <button class="preview secondary">Preview</button>
          <button class="delete danger">Delete</button>
        </div>
      </div>
    `;

    this.querySelector("h3").textContent = this.datasetName;
    this.statusEl          = this.querySelector(".status");
    this.progressEl        = this.querySelector("progress");
    this.pipelineEl        = this.querySelector(".pipeline-status");
    this.downloadButton    = this.querySelector(".download");
    this.normalizeButton   = this.querySelector(".normalize");
    this.renormalizeButton = this.querySelector(".renormalize");
    this.tokenizeButton    = this.querySelector(".tokenize");
    this.previewButton     = this.querySelector(".preview");
    this.deleteButton      = this.querySelector(".delete");

    this.refreshButton = this.querySelector(".refresh");
    this.refreshButton.addEventListener("click", () => this.refreshStatus());
    this.downloadButton.addEventListener("click", () => this.start("download"));
    this.normalizeButton.addEventListener("click", () => this.start("normalize"));
    this.renormalizeButton.addEventListener("click", () => this.start("normalize"));
    this.tokenizeButton.addEventListener("click", () => this.start("tokenize"));
    this.previewButton.addEventListener("click", () => {
      window.location.href = `/datasets/preview?name=${encodeURIComponent(this.datasetName)}`;
    });
    this.deleteButton.addEventListener("click", () => {
      if (this.deleteButton.disabled) return;
      this.statusEl.textContent = "Deleting...";
      this.progressEl.value = 0;
      this.request("", "DELETE");
    });
    this.refreshStatus();
  }

  disconnectedCallback() {
    this.cancel();
  }

  cancel() {
    clearTimeout(this.pollTimer);
    clearTimeout(this.deadline);
    this.controller?.abort();
    this.controller = null;
  }

  lock() {
    this.downloadButton.disabled = this.normalizeButton.disabled = true;
    this.renormalizeButton.disabled = this.tokenizeButton.disabled = true;
    this.deleteButton.disabled = true;
    this.refreshButton.hidden = true;
  }

  uncertain(reason) {
    this.cancel();
    this.lock();
    this.progressEl.value = 0;
    this.statusEl.textContent = `${reason}. Refresh status to check before retrying.`;
    this.refreshButton.hidden = false;
  }

  refreshStatus() {
    this.statusEl.textContent = "Checking...";
    this.previewButton.disabled = true;
    return this.request("/status", "GET");
  }

  start(operation) {
    const button = operation === "normalize" ? this.normalizeButton : this[`${operation}Button`];
    if (button.disabled) return;
    this.statusEl.textContent = `Starting ${operation}...`;
    this.progressEl.value = 0;
    return this.request(`/${operation}`, "POST", { operation });
  }

  // Only the current request can change the card, even if fetch or JSON parsing
  // finishes after cancellation. Each poll gets a fresh deadline, not the job.
  async request(path, method, expected = null) {
    this.cancel();
    this.lock();
    const controller = new AbortController();
    this.controller = controller;
    this.deadline = setTimeout(() => this.uncertain("Request timed out"), 30000);
    try {
      const url = `/api/datasets/${encodeURIComponent(this.datasetName)}${path}`;
      const response = await fetch(url, { method, signal: controller.signal });
      if (controller.signal.aborted) return;
      if (!response.ok) {
        this.uncertain(`Request failed (HTTP ${response.status})`);
        return;
      }
      const data = await response.json();
      if (controller.signal.aborted) return;
      clearTimeout(this.deadline);
      this.controller = null;

      if (method === "POST") {
        if (data?.status !== "started" || !hasText(data.job_id) || data.operation !== expected.operation) {
          this.uncertain("Invalid job acknowledgment");
          return;
        }
        this.poll(data);
      } else if (method === "DELETE") {
        if (data?.status !== "ok") this.uncertain("Invalid deletion response");
        else this.refreshStatus();
      } else if (!validStatus(data, this.datasetName)) {
        this.uncertain("Invalid dataset status");
      } else if (expected && (data.job_id !== expected.job_id || data.operation !== expected.operation)) {
        this.uncertain("Job changed or no longer found");
      } else {
        this.renderStatus(data);
      }
    } catch {
      if (!controller.signal.aborted) this.uncertain("Request failed or returned invalid data");
    }
  }

  poll({ job_id, operation }) {
    this.pollTimer = setTimeout(() => this.request("/status", "GET", { job_id, operation }), 1500);
  }

  renderStatus(data) {
    const { downloaded, normalized, tokenized, operation, state } = data;
    this.pipelineEl.textContent = [
      downloaded ? "raw ✓" : "raw ✗",
      normalized ? "normalized ✓" : "normalized ✗",
      tokenized ? "tokenized ✓" : "tokenized ✗",
    ].join("  →  ");
    this.previewButton.disabled = !downloaded;
    this.normalizeButton.style.display = downloaded && !normalized ? "inline-block" : "none";
    this.renormalizeButton.style.display = normalized ? "inline-block" : "none";
    this.tokenizeButton.style.display = normalized && !tokenized ? "inline-block" : "none";

    if (active(state)) {
      this.statusEl.textContent = `${operation}: ${state}`;
      this.progressEl.value = 0;
      if (data.downloading) {
        const { downloaded_bytes, total_bytes } = data;
        if (total_bytes) this.progressEl.value = Math.min(99, 100 * downloaded_bytes / total_bytes);
        this.statusEl.textContent += ` — ${downloaded_bytes.toLocaleString()} bytes downloaded`;
      }
      this.poll(data);
      return;
    }

    this.downloadButton.disabled = downloaded;
    this.deleteButton.disabled = !downloaded;
    this.normalizeButton.disabled = this.renormalizeButton.disabled = !downloaded;
    this.tokenizeButton.disabled = !normalized || tokenized;
    this.progressEl.value = downloaded && state !== "failed" ? 100 : 0;
    if (state === "failed") {
      this.statusEl.textContent = `${operation} failed: ${data.error}`;
      return;
    }
    const availability = !downloaded ? "Not downloaded"
      : !normalized ? "Downloaded — needs normalization"
      : !tokenized ? "Normalized — needs tokenization" : "Ready";
    this.statusEl.textContent = state === "complete" ? `${operation} complete — ${availability}` : availability;
  }
}

customElements.define("dataset-card", DatasetCard);
