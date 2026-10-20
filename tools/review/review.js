// D2 custom-set review tool. Static page: data comes from data/items.js (window.REVIEW_DATA),
// progress is kept in localStorage, the result is downloaded as verified.json.
"use strict";

const DATA = window.REVIEW_DATA;
const STORE_KEY = "d2-review-" + DATA.draft_version;
const FORMAT = "spatial_sam3 D2 verified v1";
const PALETTE = ["#e6194b", "#3cb44b", "#0082c8", "#f58231", "#911eb4", "#46f0f0", "#f032e6", "#d2f53c",
  "#008080", "#aa6e28", "#800000", "#000080"];
const SCALE = 2; // canvas pixels per thumbnail pixel

const images = new Map(DATA.images.map((im) => [im.image_id, im]));
const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- lexicon (mirror of spatial_sam3.lexicon)
function escapeRe(s) { return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }
function alternation(phrases) {
  const sorted = [...phrases].sort((a, b) => b.length - a.length);
  return new RegExp("\\b(?:" + sorted.map(escapeRe).join("|") + ")\\b", "g");
}
const LEX = {};
for (const rel of DATA.lexicon.order) LEX[rel] = alternation(DATA.lexicon[rel] || []);
const LEX_EXCLUDE = DATA.lexicon.exclude && DATA.lexicon.exclude.length ? alternation(DATA.lexicon.exclude) : null;
function classify(sentence) {
  let text = sentence.toLowerCase();
  if (LEX_EXCLUDE) text = text.replace(LEX_EXCLUDE, " ");
  for (const rel of DATA.lexicon.order) {
    LEX[rel].lastIndex = 0;
    if (LEX[rel].test(text)) return rel;
  }
  return null;
}

// ---------------------------------------------------------------- state
function freshState() {
  return {
    reviewer: "",
    items: DATA.items.map((it) => ({
      item_id: it.item_id, image_id: it.image_id, ann_id: it.ann_id, sentence: it.sentence,
      status: "pending", note: "", source: "draft",
    })),
  };
}
function loadState() {
  const raw = localStorage.getItem(STORE_KEY);
  if (!raw) return freshState();
  try {
    const s = JSON.parse(raw);
    const known = new Set(s.items.map((it) => it.item_id));
    for (const it of freshState().items) if (!known.has(it.item_id)) s.items.push(it); // draft grew
    return s;
  } catch (e) {
    console.error("bad saved state, starting fresh", e);
    return freshState();
  }
}
let state = loadState();
const draftById = new Map(DATA.items.map((it) => [it.item_id, it]));
let current = 0;
let picking = false;
let visible = []; // indices into state.items shown in the list

function save() { localStorage.setItem(STORE_KEY, JSON.stringify(state)); }
function item() { return state.items[current]; }
function isChanged(it) {
  const d = draftById.get(it.item_id);
  return !d || d.sentence !== it.sentence || d.ann_id !== it.ann_id;
}

// ---------------------------------------------------------------- drawing
const canvas = $("canvas");
const ctx = canvas.getContext("2d");
const imgCache = new Map();
let paths = []; // [{ann_id, path}] of clickable instances, in canvas coordinates

function loadImage(im) {
  if (!imgCache.has(im.image_id)) {
    const img = new Image();
    img.src = im.thumb;
    img.onload = () => { if (item().image_id === im.image_id) draw(); };
    img.onerror = () => { $("target-info").textContent = "missing thumbnail " + im.thumb; };
    imgCache.set(im.image_id, img);
  }
  return imgCache.get(im.image_id);
}

function instanceLabels(im) {
  // short ids: 1..n over the image's instances, left to right
  const order = [...im.instances].sort((a, b) => (a.bbox[0] + a.bbox[2] / 2) - (b.bbox[0] + b.bbox[2] / 2));
  const labels = new Map();
  order.forEach((inst, k) => labels.set(inst.ann_id, k + 1));
  return labels;
}

function instPath(inst, s) {
  const p = new Path2D();
  for (const poly of inst.polygons) {
    p.moveTo(poly[0] * s, poly[1] * s);
    for (let i = 2; i < poly.length; i += 2) p.lineTo(poly[i] * s, poly[i + 1] * s);
    p.closePath();
  }
  return p;
}

function draw() {
  const it = item();
  const im = images.get(it.image_id);
  const img = loadImage(im);
  if (!img.complete || !img.naturalWidth) return;
  canvas.width = img.naturalWidth * SCALE;
  canvas.height = img.naturalHeight * SCALE;
  canvas.classList.toggle("picking", picking);
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  const s = canvas.width / im.width;
  const target = im.instances.find((x) => x.ann_id === it.ann_id);
  const showAll = picking || $("show-all").checked;
  const labels = instanceLabels(im);
  const shown = im.instances.filter((x) => x.ann_id === it.ann_id || showAll || (target && x.category === target.category));
  paths = [];
  // dim everything except the target to make it pop
  if (target) {
    ctx.save();
    ctx.fillStyle = "rgba(0,0,0,0.35)";
    ctx.beginPath();
    ctx.rect(0, 0, canvas.width, canvas.height);
    const tp = instPath(target, s);
    const full = new Path2D();
    full.rect(0, 0, canvas.width, canvas.height);
    full.addPath(tp);
    ctx.fill(full, "evenodd");
    ctx.fillStyle = "rgba(255,230,0,0.30)";
    ctx.fill(tp);
    ctx.restore();
  }
  // smallest instances last so they stay clickable on top
  const byArea = [...shown].sort((a, b) => b.area - a.area);
  byArea.forEach((inst) => {
    const p = instPath(inst, s);
    const isTarget = inst.ann_id === it.ann_id;
    const color = isTarget ? "#ffe600" : PALETTE[(labels.get(inst.ann_id) - 1) % PALETTE.length];
    ctx.lineWidth = isTarget ? 5 : 2.5;
    ctx.strokeStyle = isTarget ? "#000" : color;
    if (isTarget) { ctx.stroke(p); ctx.lineWidth = 3; ctx.strokeStyle = color; }
    ctx.stroke(p);
    paths.push({ ann_id: inst.ann_id, path: p, area: inst.area });
  });
  byArea.forEach((inst) => {
    const isTarget = inst.ann_id === it.ann_id;
    const label = String(labels.get(inst.ann_id)) + (showAll && target && inst.category !== target.category ? " " + inst.category : "");
    const cx = (inst.bbox[0] + inst.bbox[2] / 2) * s;
    const cy = (inst.bbox[1] + inst.bbox[3] / 2) * s;
    ctx.font = "bold " + (isTarget ? 30 : 22) + "px sans-serif";
    const w = ctx.measureText(label).width + 10;
    const h = isTarget ? 36 : 28;
    ctx.fillStyle = isTarget ? "#ffe600" : PALETTE[(labels.get(inst.ann_id) - 1) % PALETTE.length];
    ctx.fillRect(cx - w / 2, cy - h / 2, w, h);
    ctx.fillStyle = isTarget ? "#000" : "#fff";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(label, cx, cy + 1);
  });
}

// ---------------------------------------------------------------- panel
function render() {
  const it = item();
  const im = images.get(it.image_id);
  const d = draftById.get(it.item_id);
  const labels = instanceLabels(im);
  const target = im.instances.find((x) => x.ann_id === it.ann_id);
  $("item-head").innerHTML =
    `item <b>${it.item_id}</b> · image ${im.image_id} (${im.file_name}) · ` +
    `<span class="status st-${it.status}">${it.status}</span>` +
    (d ? ` · drafted as <i>${d.style}</i>, confidence <i>${d.confidence}</i>` : " · added by reviewer") +
    (isChanged(it) ? " · <b>edited</b>" : "") +
    (d && d.note ? `<br>draft note: ${escapeHtml(d.note)}` : "");
  if (document.activeElement !== $("sentence")) $("sentence").value = it.sentence;
  if (document.activeElement !== $("note")) $("note").value = it.note || "";
  updateLexicon();
  $("target-info").innerHTML = target
    ? `target: <b>#${labels.get(target.ann_id)}</b> ${target.category} (COCO ann ${target.ann_id})` +
      (d && d.ann_id !== it.ann_id ? ` — drafted target was #${labels.get(d.ann_id)}` : "")
    : "<b>no target selected</b>";
  $("pick").classList.toggle("active", picking);
  const rows = [...im.instances]
    .sort((a, b) => labels.get(a.ann_id) - labels.get(b.ann_id))
    .map((x) => `<tr data-ann="${x.ann_id}" class="${x.ann_id === it.ann_id ? "target" : ""}">` +
      `<td><span class="sw" style="background:${PALETTE[(labels.get(x.ann_id) - 1) % PALETTE.length]}"></span> #${labels.get(x.ann_id)}</td>` +
      `<td>${x.category}</td><td>${(100 * x.area / (im.width * im.height)).toFixed(1)}%</td><td>ann ${x.ann_id}</td></tr>`)
    .join("");
  $("instances").innerHTML = `<label>Instances in this image (click a row to make it the target)</label>` +
    `<table><tr><th>id</th><th>category</th><th>area</th><th>COCO</th></tr>${rows}</table>`;
  for (const tr of $("instances").querySelectorAll("tr[data-ann]")) {
    tr.onclick = () => retarget(Number(tr.dataset.ann));
  }
  renderList();
  renderProgress();
  draw();
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

function updateLexicon() {
  const rel = classify($("sentence").value);
  const el = $("lexicon");
  el.textContent = rel ? `lexicon v1 relation: ${rel}` : "not spatial under lexicon v1 — an accepted item would be excluded";
  el.classList.toggle("bad", !rel);
}

function passesFilter(it) {
  const f = $("filter").value;
  if (f === "all") return true;
  if (f === "changed") return isChanged(it);
  return it.status === f;
}

function renderList() {
  visible = state.items.map((_, i) => i).filter((i) => passesFilter(state.items[i]) || i === current);
  const mark = { accepted: "✓", rejected: "✗", pending: "·" };
  $("list").innerHTML = visible.map((i) => {
    const it = state.items[i];
    return `<div data-i="${i}" class="${i === current ? "current" : ""}" title="${escapeHtml(it.sentence)}">` +
      `<span class="st st-${it.status}">${mark[it.status]}</span>${it.image_id} · ${escapeHtml(it.sentence)}</div>`;
  }).join("");
  for (const div of $("list").children) div.onclick = () => go(Number(div.dataset.i));
  const cur = $("list").querySelector(".current");
  if (cur) cur.scrollIntoView({ block: "nearest" });
}

function renderProgress() {
  const c = { accepted: 0, rejected: 0, pending: 0 };
  for (const it of state.items) c[it.status]++;
  $("progress").textContent = `${state.items.length} items · ✓ ${c.accepted} · ✗ ${c.rejected} · pending ${c.pending}`;
}

// ---------------------------------------------------------------- actions
function go(i) {
  current = Math.max(0, Math.min(state.items.length - 1, i));
  picking = false;
  $("sentence").blur();
  $("note").blur();
  render();
}
function step(delta) {
  const pos = visible.indexOf(current);
  if (pos === -1) return go(current + delta);
  const next = visible[pos + delta];
  if (next !== undefined) go(next);
}
function nextPending() {
  for (let k = 1; k <= state.items.length; k++) {
    const i = (current + k) % state.items.length;
    if (state.items[i].status === "pending") return go(i);
  }
}
function setStatus(status) {
  const it = item();
  it.sentence = $("sentence").value.trim();
  it.note = $("note").value.trim();
  if (status === "accepted" && !it.sentence) { alert("empty expression"); return; }
  it.status = status;
  save();
  nextPending();
  render();
}
function retarget(annId) {
  const it = item();
  it.ann_id = annId;
  if (it.status !== "pending") it.status = "pending"; // re-targeted items must be accepted again
  picking = false;
  save();
  render();
}
function resetItem() {
  const it = item();
  const d = draftById.get(it.item_id);
  if (!d) { // reviewer-added: remove
    if (!confirm("Delete this added expression?")) return;
    state.items.splice(current, 1);
    current = Math.min(current, state.items.length - 1);
  } else {
    Object.assign(it, { sentence: d.sentence, ann_id: d.ann_id, status: "pending", note: "" });
  }
  save();
  render();
}
function addItem() {
  const it = item();
  const used = new Set(state.items.filter((x) => x.image_id === it.image_id).map((x) => x.item_id % 100));
  let k = 50;
  while (used.has(k) && k < 99) k++;
  if (used.has(k)) { alert("no free item ids left on this image"); return; }
  const fresh = { item_id: it.image_id * 100 + k, image_id: it.image_id, ann_id: it.ann_id, sentence: "",
    status: "pending", note: "", source: "user" };
  state.items.splice(current + 1, 0, fresh);
  save();
  go(current + 1);
  $("sentence").focus();
}

function canvasPoint(e) {
  const r = canvas.getBoundingClientRect();
  return [(e.clientX - r.left) * canvas.width / r.width, (e.clientY - r.top) * canvas.height / r.height];
}
canvas.addEventListener("click", (e) => {
  if (!picking) return;
  const [x, y] = canvasPoint(e);
  const hits = paths.filter((p) => ctx.isPointInPath(p.path, x, y)).sort((a, b) => a.area - b.area);
  if (hits.length) retarget(hits[0].ann_id);
});
canvas.addEventListener("mousemove", (e) => {
  if (!picking) { canvas.title = ""; return; }
  const [x, y] = canvasPoint(e);
  const hit = paths.filter((p) => ctx.isPointInPath(p.path, x, y)).sort((a, b) => a.area - b.area)[0];
  canvas.title = hit ? "click: make ann " + hit.ann_id + " the target" : "";
});

$("accept").onclick = () => setStatus("accepted");
$("reject").onclick = () => setStatus("rejected");
$("pick").onclick = () => { picking = !picking; render(); };
$("reset").onclick = resetItem;
$("prev").onclick = () => step(-1);
$("next").onclick = () => step(1);
$("next-pending").onclick = nextPending;
$("add").onclick = addItem;
$("show-all").onchange = draw;
$("filter").onchange = () => renderList();
$("help-btn").onclick = () => $("help").showModal();
$("reviewer").value = state.reviewer || "";
$("reviewer").oninput = () => { state.reviewer = $("reviewer").value.trim(); save(); };
$("sentence").oninput = () => {
  item().sentence = $("sentence").value;
  save();
  updateLexicon();
};
$("note").oninput = () => { item().note = $("note").value; save(); };

document.addEventListener("keydown", (e) => {
  const typing = e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT";
  if (typing) {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && e.target.id === "sentence") { e.preventDefault(); setStatus("accepted"); }
    if (e.key === "Escape") e.target.blur();
    return;
  }
  const keys = {
    a: () => setStatus("accepted"), r: () => setStatus("rejected"), p: () => { picking = !picking; render(); },
    n: addItem, ArrowLeft: () => step(-1), k: () => step(-1), ArrowRight: () => step(1), j: () => step(1),
    " ": nextPending, Escape: () => { picking = false; render(); },
  };
  const f = keys[e.key];
  if (f) { e.preventDefault(); f(); }
});

// ---------------------------------------------------------------- export / import
function exportDoc() {
  const counts = { accepted: 0, rejected: 0, pending: 0 };
  for (const it of state.items) counts[it.status]++;
  return {
    format: FORMAT,
    draft_version: DATA.draft_version,
    exported_at: new Date().toISOString(),
    reviewer: state.reviewer || "",
    counts,
    items: state.items.map((it) => {
      const d = draftById.get(it.item_id);
      return {
        item_id: it.item_id, image_id: it.image_id, ann_id: it.ann_id, sentence: it.sentence.trim(),
        status: it.status, note: it.note || "", source: it.source,
        relation_lexicon: classify(it.sentence),
        style: d ? d.style : null, confidence: d ? d.confidence : null,
        draft: d ? { sentence: d.sentence, ann_id: d.ann_id } : null,
        edited: isChanged(it),
      };
    }),
  };
}
$("export").onclick = () => {
  const doc = exportDoc();
  if (doc.counts.pending && !confirm(`${doc.counts.pending} items are still pending; the benchmark refuses to run until none are. Export anyway (to resume later)?`)) return;
  const blob = new Blob([JSON.stringify(doc, null, 1) + "\n"], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "verified.json";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
$("import").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const doc = JSON.parse(await file.text());
    if (doc.format !== FORMAT) throw new Error("not a " + FORMAT + " file");
    if (doc.draft_version !== DATA.draft_version) {
      if (!confirm(`file is for draft version ${doc.draft_version}, page has ${DATA.draft_version}; import anyway?`)) return;
    }
    for (const it of doc.items) {
      if (!images.has(it.image_id)) throw new Error("unknown image " + it.image_id);
    }
    state = {
      reviewer: doc.reviewer || "",
      items: doc.items.map((it) => ({ item_id: it.item_id, image_id: it.image_id, ann_id: it.ann_id,
        sentence: it.sentence, status: it.status, note: it.note || "", source: it.source || "draft" })),
    };
    for (const it of freshState().items) if (!state.items.some((x) => x.item_id === it.item_id)) state.items.push(it);
    save();
    $("reviewer").value = state.reviewer;
    go(0);
  } catch (err) {
    alert("import failed: " + err.message);
  }
  e.target.value = "";
};

window.__review = { state: () => state, exportDoc, classify, go, setStatus, retarget }; // for headless tests
go(0);
