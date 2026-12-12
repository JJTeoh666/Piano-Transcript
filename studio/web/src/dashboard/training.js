// Training history and benchmarks (moved from piano_ml/web_static/training.js).
import { isNumber, curve, segments, bestPoint, versionCompare, thin, initializationLabel } from "./training_core.mjs";
import {modelColor as color} from "./chart_theme.mjs";
import {BenchmarkView} from "./benchmark.js";
import { dashFetch, ink } from "./api.js";
export function mount(options = {}) {
  const cleanups = [];
  let alive = true;
const $ = (id) => document.getElementById(id);
const benchmark = new BenchmarkView($("benchmarks"));
let modelData = { runs: [], benchmarks: [] }, allRuns = [], lines = [], etag = "", busy = false, sortKey = "name", sortAsc = true;
let state = { selection: {}, metric: "frame_bce", axis: "epoch", smooth: true, separate: true, from: 0, through: null };
try {
  state = { ...state, ...JSON.parse(localStorage.getItem("piano-training") || "{}") };
} catch {
}
for (const id of ["metric", "axis", "smooth", "separate", "from", "through"]) {
  const e = $(id);
  if (e.type === "checkbox") e.checked = state[id];
  else e.value = state[id] ?? "";
  e.oninput = () => {
    state[id] = e.type === "checkbox" ? e.checked : e.type === "number" ? +e.value || null : e.value;
    save();
    render();
  };
}
function save() {
  try {
    localStorage.setItem("piano-training", JSON.stringify(state));
  } catch {
  }
}
const fmt = (x, digits = 4) => isNumber(x) ? x.toFixed(digits) : "Not recorded";
const time = (x) => x ? new Intl.DateTimeFormat("en-MY", { timeZone: "Asia/Kuala_Lumpur", dateStyle: "short", timeStyle: "medium" }).format(new Date(x)) : "Not recorded";
function cell(tr, text) {
  const td = document.createElement("td");
  td.textContent = text;
  tr.append(td);
}
function selected() {
  return allRuns.filter((run) => state.selection[run.id] !== false);
}
function selectedLines() {
  return selected().map((run) => ({ ...run, points: curve(run.rows, state.metric, state.axis, state), color: color(run.version) }));
}
function renderModels() {
  const focused = document.activeElement?.dataset?.runid;
  const container = $("models");
  container.replaceChildren();
  for (const run of allRuns) {
    const last = run.rows.at(-1), label = document.createElement("label");
    label.className = "model";
    label.style.setProperty("--model-color", color(run.version));
    const input = document.createElement("input");
    input.type = "checkbox";
    input.dataset.runid = run.id;
    input.checked = state.selection[run.id] !== false;
    input.onchange = () => {
      state.selection[run.id] = input.checked;
      save();
      render();
    };
    const title = document.createElement("b");
    title.textContent = "V" + run.version;
    const detail = document.createElement("small");
    detail.textContent = run.name + " \xB7 epoch " + last.epoch + " \xB7 " + last.threshold_policy + " \xB7 " + last.target_mode + " · " + initializationLabel(last.initialization) + (last.training_profile && last.training_profile !== "legacy" ? " · " + last.training_profile : "");
    if (last.gain_stats) detail.title = "Input gain (dB): " + JSON.stringify(last.gain_stats);
    label.append(input, title, detail);
    container.append(label);
  }
  if (focused) container.querySelector(`[data-runid="${CSS.escape(focused)}"]`)?.focus({ preventScroll: true });
  $("missingHint").textContent = modelData.runs.some((r) => r.version === "12.8") ? "New versions appear automatically." : "V12.8 has no recorded history yet. New versions appear automatically.";
}
function render() {
  renderModels();
  lines = selectedLines();
  $("metricHelp").textContent = state.metric === "avgf_loss" ? "Lower is better. AvgF uses soft pitch scores; target policies are separated by default. Solid: learned/legacy thresholds; dashed: fixed thresholds." : state.metric.endsWith("f1") ? "Higher is better. Note F1 includes ending-time matching. Dots mark the best raw value." : state.metric.endsWith("bias_ms") ? "Duration bias: negative means too short; positive means too long. Zero is best." : "Lower is better. Faint lines are raw values; bold lines are the EMA trend. Dots mark raw minima. Missing values are not drawn.";
  const profiles = [...new Set(lines.flatMap((l) => l.points.map((p) => p.target_mode)))];
  const groups = state.metric === "avgf_loss" && state.separate ? profiles : ["All selected runs"];
  $("charts").replaceChildren();
  if (!lines.some((l) => l.points.length)) {
    $("charts").innerHTML = '<p class="empty">No recorded values for this selection. Choose another metric or wait for a completed epoch.</p>';
  }
  for (const group of groups) {
    const ls = lines.map((l) => ({ ...l, points: l.points.filter((p) => groups.length === 1 && group === "All selected runs" || p.target_mode === group) })).filter((l) => l.points.length);
    if (!ls.length) continue;
    const fig = document.createElement("figure"), caption = document.createElement("figcaption"), canvas = document.createElement("canvas");
    caption.textContent = group === "All selected runs" ? $("metric").selectedOptions[0].textContent : group.replaceAll("_", " ") + " targets";
    canvas.setAttribute("aria-label", caption.textContent + " comparison chart");
    canvas.setAttribute("role", "img");
    fig.append(caption, canvas);
    $("charts").append(fig);
    plot(canvas, ls, caption.textContent);
  }
  renderTable();
  renderBenchmarks();
}
function plot(canvas, ls, title) {
  const W = canvas.clientWidth || 800, H = 390, dpr = devicePixelRatio || 1;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  const c = canvas.getContext("2d");
  c.scale(dpr, dpr);
  c.fillStyle = ink("--surface", "#ffffff");
  c.fillRect(0, 0, W, H);
  const values = ls.flatMap((l) => l.points);
  const bounds = values.reduce((b, p) => [Math.min(b[0], p.x), Math.max(b[1], p.x), Math.min(b[2], p.y, p.raw), Math.max(b[3], p.y, p.raw)], [Infinity, -Infinity, Infinity, -Infinity]);
  let [xmin, xmax, ymin, ymax] = bounds;
  let pad = Math.max(2e-3, (ymax - ymin) * 0.07);
  ymin = state.metric.endsWith("bias_ms") ? Math.min(0, ymin - pad) : Math.max(0, ymin - pad);
  ymax += pad;
  if (xmax === xmin) xmax = xmin + 1;
  const L = 62, R = W - 16, T = 18, B = H - 72, X = (x) => L + (x - xmin) / (xmax - xmin) * (R - L), Y = (y) => B - (y - ymin) / (ymax - ymin) * (B - T);
  c.font = "11px Segoe UI";
  for (let i = 0; i <= 5; i++) {
    let y = T + (B - T) * i / 5;
    c.strokeStyle = ink("--line");
    c.beginPath();
    c.moveTo(L, y);
    c.lineTo(R, y);
    c.stroke();
    c.fillStyle = ink("--muted");
    c.fillText((ymax - (ymax - ymin) * i / 5).toFixed(3), 3, y + 4);
    c.fillText((xmin + (xmax - xmin) * i / 5).toFixed(state.axis === "hours" ? 1 : 0), L + (R - L) * i / 5 - 9, B + 22);
  }
  c.fillText($("axis").selectedOptions[0].textContent, W / 2 - 20, H - 8);
  const points = [];
  for (const l of ls) {
    for (const raw of [true, false]) {
      if (raw && !state.smooth) continue;
      c.strokeStyle = l.color;
      c.globalAlpha = raw ? 0.18 : 1;
      c.lineWidth = raw ? 0.8 : 1.8;
      c.setLineDash(l.points.at(-1).threshold_policy === "fixed" ? [6, 3] : []);
      c.beginPath();
      thin(l.points, Math.ceil(W)).forEach((p, i) => {
        const y = raw ? p.raw : p.y;
        if (i) c.lineTo(X(p.x), Y(y));
        else c.moveTo(X(p.x), Y(y));
      });
      c.stroke();
    }
    c.setLineDash([]);
    c.globalAlpha = 1;
    const best = bestPoint(l.points, state.metric);
    c.fillStyle = l.color;
    c.beginPath();
    c.arc(X(best.x), Y(best.raw), 3.5, 0, 7);
    c.fill();
    for (const p of l.points) points.push({ ...p, name: l.name, px: X(p.x), py: Y(p.y) });
  }
  const legend = ls.map((l) => "V" + l.version + (l.rows.at(-1)?.initialization?.mode === "v14_warm_start" ? " warm" : "") + (l.segment > 1 ? " #" + l.segment : ""));
  c.font = "10px Segoe UI";
  ls.forEach((l, i) => {
    const cols = Math.max(1, Math.floor((W - 70) / 95)), row = Math.floor(i / cols);
    if (row > 1) return;
    let x = L + i % cols * 95, y = B + 40 + row * 12;
    c.fillStyle = l.color;
    c.fillRect(x, y - 7, 10, 2);
    c.fillStyle = ink("--text-2");
    c.fillText(legend[i], x + 14, y - 3);
  });
  canvas.onmousemove = (e) => {
    const rect = canvas.getBoundingClientRect(), x = e.clientX - rect.left, y = e.clientY - rect.top;
    let p = points.reduce((a, p2) => !a || Math.hypot(p2.px - x, p2.py - y) < Math.hypot(a.px - x, a.py - y) ? p2 : a, null);
    $("hover").textContent = p ? `${p.name} · ${initializationLabel(p.initialization)} \xB7 epoch ${p.epoch} \xB7 raw ${fmt(p.raw, 6)} \xB7 plotted ${fmt(p.y, 6)} \xB7 LR ${p.lr ?? "Not recorded"}` : "";
  };
  canvas.dataset.title = title;
}
function renderTable() {
  const rows = lines.map((l) => {
    const latest = l.points.at(-1), best = bestPoint(l.points, state.metric), last = l.rows.at(-1);
    return { ...l, latest: latest?.raw, best: best?.raw, bestEpoch: best?.epoch, epoch: last.epoch, last };
  });
  rows.sort((a, b) => {
    const x = a[sortKey], y = b[sortKey];
    if (sortKey === "name") return (versionCompare(a.version, b.version) || a.name.localeCompare(b.name)) * (sortAsc ? 1 : -1);
    if (!isNumber(x) || !isNumber(y)) return isNumber(x) ? -1 : isNumber(y) ? 1 : 0;
    return (x - y) * (sortAsc ? 1 : -1);
  });
  $("summary").replaceChildren();
  for (const r of rows) {
    const tr = document.createElement("tr");
    [r.name + " · " + initializationLabel(r.last.initialization), r.epoch, fmt(r.latest), fmt(r.best), r.bestEpoch ?? "Not recorded", r.last.lr ?? "Not recorded", isNumber(r.last.hours) ? r.last.hours.toFixed(2) : "Not recorded", r.last.threshold_policy, time(r.updated_at)].forEach((x) => cell(tr, x));
    $("summary").append(tr);
  }
}
function renderBenchmarks() { benchmark.update(modelData.benchmarks); }
async function refresh() {
  if (!alive || busy || document.hidden) return;
  busy = true;
  try {
    const response = await dashFetch("training", { headers: etag ? { "If-None-Match": etag } : {} });
    if (!alive) return;
    if (response.status !== 304) {
      if (!response.ok) throw Error("Server returned " + response.status);
      modelData = await response.json();
      etag = response.headers.get("ETag") || "";
      allRuns = modelData.runs.flatMap(segments);
      render();
    }
    $("warnings").textContent = [...modelData.warnings || [], ...modelData.runs.filter((r) => r.errors).map((r) => `${r.name}: ${r.errors} malformed records skipped`)].join(" \xB7 ");
    $("connection").textContent = "Connected \xB7 checked " + time((/* @__PURE__ */ new Date()).toISOString());
  } catch (error) {
    $("connection").textContent = "Disconnected \u2014 retrying in five seconds";
    $("warnings").textContent = error.message + "; keep the local server running.";
  } finally {
    busy = false;
  }
}
function exportRows() {
  return lines.flatMap((l) => l.points.map((p) => ({ run: l.name, version: l.version, segment: l.segment, epoch: p.epoch, axis: state.axis, x: p.x, metric: state.metric, raw: p.raw, plotted: p.y, lr: p.lr, target_mode: p.target_mode, threshold_policy: p.threshold_policy, training_profile: p.training_profile, gain_stats: p.gain_stats, initialization: initializationLabel(p.initialization), initialization_details: p.initialization })));
}
function download(data, type, name) {
  const a = document.createElement("a"), url = URL.createObjectURL(new Blob([data], { type }));
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1e3);
}
$("json").onclick = () => download(JSON.stringify({ options: state, rows: exportRows() }, null, 2), "application/json", "training-comparison.json");
$("csv").onclick = () => {
  const rows = exportRows();
  if (!rows.length) return;
  const keys = Object.keys(rows[0]), escape = (x) => '"' + String(x ?? "").replaceAll('"', '""') + '"';
  download([keys, ...rows.map((r) => keys.map((k) => r[k]))].map((row) => row.map(escape).join(",")).join("\r\n"), "text/csv", "training-comparison.csv");
};
$("png").onclick = () => {
  const canvases = [...$("charts").querySelectorAll("canvas")];
  if (!canvases.length) return;
  const out = document.createElement("canvas");
  out.width = Math.max(...canvases.map((c2) => c2.width));
  out.height = canvases.reduce((n, c2) => n + c2.height + 40, 0);
  const c = out.getContext("2d");
  c.fillStyle = "white";
  c.fillRect(0, 0, out.width, out.height);
  let y = 0;
  for (const chart of canvases) {
    c.fillStyle = "#203348";
    c.font = "20px Segoe UI";
    c.fillText(chart.dataset.title, 20, y + 26);
    y += 40;
    c.drawImage(chart, 0, y);
    y += chart.height;
  }
  out.toBlob((blob) => download(blob, "image/png", "training-comparison.png"));
};
for (const [id, chosen] of [["selectAll", true], ["selectNone", false]]) $(id).onclick = () => {
  for (const r of allRuns) state.selection[r.id] = chosen;
  save();
  render();
};
for (const button of document.querySelectorAll("[data-sort]")) button.onclick = () => {
  if (sortKey === button.dataset.sort) sortAsc = !sortAsc;
  else {
    sortKey = button.dataset.sort;
    sortAsc = true;
  }
  renderTable();
};
function showView(view) {
  for (const name of ["history", "benchmark"]) {
    $(name + "View").hidden = name !== view;
    $(name + "Tab").setAttribute("aria-pressed", String(name === view));
  }
  document.querySelector(".heading h1").textContent = view === "history" ? "How the models learn" : "Full-recording benchmarks";
  document.querySelector(".heading p").textContent = view === "history" ? "Compare every recorded version from V12.2 onward. Completed epochs update automatically." : "Compare recognition, note endings, pedal behavior and inference time on the same recordings.";
  if (view === "history") render();
  else benchmark.render();
}
for (const view of ["history", "benchmark"]) $(view + "Tab").onclick = () => {
  options.onView?.(view);
  showView(view);
};
showView(options.view === "benchmark" ? "benchmark" : "history");
$("refresh").onclick = refresh;
const onVisible = () => {
  if (!document.hidden) refresh();
};
document.addEventListener("visibilitychange", onVisible);
cleanups.push(() => document.removeEventListener("visibilitychange", onVisible));
let resize;
const onResize = () => {
  clearTimeout(resize);
  resize = setTimeout(render, 120);
};
window.addEventListener("resize", onResize);
cleanups.push(() => {
  window.removeEventListener("resize", onResize);
  clearTimeout(resize);
});
const timer = setInterval(refresh, 5e3);
cleanups.push(() => clearInterval(timer));
refresh();
  return () => {
    alive = false;
    for (const cleanup of cleanups) cleanup();
  };
}
