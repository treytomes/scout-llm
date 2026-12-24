import { insertNav } from "./nav.js";

const params = new URLSearchParams(window.location.search);
const datasetName = params.get("name");

let page = 0;
let limit = 20;
let totalRows = 0;
let displayedSplit = null;
let pageRequest = 0;

async function loadPage() {
  const request = ++pageRequest;
  displayedSplit = null;
  document.getElementById("planBtn").disabled = true;
  document.getElementById("metaSplit").textContent = "Split: unknown";
  document.getElementById("planTable").replaceChildren();
  const query = new URLSearchParams({ limit, page });
  if (params.has("split_name")) query.set("split_name", params.get("split_name"));
  let res, data;
  try {
    res = await fetch(
      `/api/datasets/${datasetName}/preview?${query}`
    );
    data = await res.json();
  } catch (err) {
    if (request !== pageRequest) return;
    document.getElementById("metaDataset").textContent = `Error loading page: ${err.message}`;
    return;
  }
  if (request !== pageRequest) return;
  if (!res.ok) {
    document.getElementById("metaDataset").textContent = `Error ${res.status}: ${data?.detail ?? res.statusText}`;
    return;
  }

  totalRows = data.total_rows;

  document.getElementById("title").textContent =
    `Dataset Preview: ${datasetName}`;

  document.getElementById("metaDataset").textContent =
    `Dataset: ${data.name}`;

  if (typeof data.split_name === "string" && data.split_name.trim()) {
    displayedSplit = data.split_name;
    document.getElementById("metaSplit").textContent = `Split: ${displayedSplit}`;
    document.getElementById("planBtn").disabled = false;
  }

  document.getElementById("metaRows").textContent =
    `Rows: ${data.total_rows}`;

  document.getElementById("metaPage").textContent =
    `Page: ${data.page}`;

  document.getElementById("metaPageCount").textContent =
    `# Pages: ${Math.ceil(totalRows / limit)}`;

  renderTable(data.rows);
}

function openRowModal(rowIndex, row) {
  const overlay = document.getElementById("rowModalOverlay");
  const title = document.getElementById("rowModalTitle");
  const body = document.getElementById("rowModalBody");

  title.textContent = `Row ${rowIndex}`;

  // Prefer the 'chunk' or 'text' column if present for clean rendering;
  // otherwise show all columns as labelled sections.
  const preferredKey = ["chunk", "text"].find(k => k in row);
  if (preferredKey) {
    body.textContent = row[preferredKey];
  } else {
    body.textContent = Object.entries(row)
      .map(([k, v]) => `── ${k} ──\n${typeof v === "string" ? v : JSON.stringify(v, null, 2)}`)
      .join("\n\n");
  }

  overlay.classList.add("open");
}

function closeRowModal() {
  document.getElementById("rowModalOverlay").classList.remove("open");
}

function renderTable(rows) {

  const table = document.getElementById("dataTable");
  table.innerHTML = "";

  if (!rows.length) return;

  const columns = Object.keys(rows[0]);

  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");

  const th = document.createElement("th");
  th.textContent = "#";
  headRow.appendChild(th);

  for (const c of columns) {
    const th = document.createElement("th");
    th.textContent = c;
    headRow.appendChild(th);
  }

  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");

  for (var rowIndex = 0; rowIndex < rows.length; rowIndex++) {
    const row = rows[rowIndex];
    const globalIndex = page * limit + rowIndex;
    const tr = document.createElement("tr");

    const td = document.createElement("td");
    td.textContent = globalIndex;
    tr.appendChild(td);

    for (const c of columns) {
      const td = document.createElement("td");
      const raw = typeof row[c] === "string" ? row[c] : JSON.stringify(row[c]);
      td.textContent = raw.length > 300 ? raw.slice(0, 300) + "…" : raw;
      td.title = raw.length > 300 ? raw : "";
      tr.appendChild(td);
    }

    tr.addEventListener("click", () => openRowModal(globalIndex, row));
    tbody.appendChild(tr);
  }

  table.appendChild(tbody);
}

function lastPage() {
  return Math.max(0, Math.ceil(totalRows / limit) - 1);
}

function formatNumber(n) {
  return Number(n).toLocaleString();
}

function renderPlanTable(data) {
  const table = document.getElementById("planTable");
  table.innerHTML = "";

  const rows = [
    ["Dataset", data.dataset],
    ["Split", data.split],
    ["Total Tokens", formatNumber(data.total_tokens)],
    ["Valid Targets", formatNumber(data.valid_targets)],
    ["Ignored Labels", formatNumber(data.ignored_labels)],
    ["Vocabulary Size", formatNumber(data.vocab_size)],
    ["Sequence Length", formatNumber(data.sequence_length)],
    ["Batch Size", formatNumber(data.batch_size)],
    ["Tokens / Step (nominal capacity)", formatNumber(data.tokens_per_step)],
    ["Training Samples", formatNumber(data.training_samples)],
    ["Steps / Epoch", formatNumber(data.steps_per_epoch)]
  ];

  const tbody = document.createElement("tbody");

  for (const [label, value] of rows) {
    const tr = document.createElement("tr");

    const tdLabel = document.createElement("td");
    tdLabel.textContent = label;

    const tdValue = document.createElement("td");
    tdValue.textContent = value;

    tr.appendChild(tdLabel);
    tr.appendChild(tdValue);
    tbody.appendChild(tr);
  }

  table.appendChild(tbody);
}

async function generatePlan() {
  if (!displayedSplit) return;
  const request = pageRequest;
  const blockSize = Number(document.getElementById("blockSizeInput").value);
  const batchSize = Number(document.getElementById("batchSizeInput").value);

  let res, data;
  try {
    res = await fetch(`/api/datasets/${datasetName}/training_plan`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ block_size: blockSize, batch_size: batchSize, split_name: displayedSplit })
    });
    data = await res.json();
  } catch (err) {
    if (request !== pageRequest) return;
    alert(`Training plan failed: ${err.message}`);
    return;
  }
  if (request !== pageRequest) return;
  if (!res.ok) {
    const detail = Array.isArray(data?.detail)
      ? data.detail.map(error => `${error.loc.at(-1)}: ${error.msg}`).join("; ")
      : data?.detail ?? res.statusText;
    alert(`Training plan error ${res.status}: ${detail}`);
    return;
  }
  renderPlanTable(data);
}

document.addEventListener("DOMContentLoaded", () => {
  insertNav();

  // Modal close: button, overlay click, Escape key
  document.getElementById("rowModalClose").onclick = closeRowModal;
  document.getElementById("rowModalOverlay").addEventListener("click", (e) => {
    if (e.target === e.currentTarget) closeRowModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeRowModal();
  });

  document.getElementById("firstBtn").onclick = () => {
    page = 0;
    loadPage();
  };

  document.getElementById("prevBtn").onclick = () => {
    if (page > 0) page--;
    loadPage();
  };

  document.getElementById("nextBtn").onclick = () => {
    if (page < lastPage()) page++;
    loadPage();
  };

  document.getElementById("lastBtn").onclick = () => {
    page = lastPage();
    loadPage();
  };

  document.getElementById("planBtn").onclick = generatePlan;
  
  loadPage();
});