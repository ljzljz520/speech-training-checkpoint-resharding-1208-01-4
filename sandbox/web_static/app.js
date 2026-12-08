/* Pronunciation sandbox frontend — vanilla JS, no external dependencies. */
"use strict";

const VOWELS = [
  { key: "a", cn: "啊" },
  { key: "o", cn: "喔" },
  { key: "e", cn: "鹅" },
  { key: "i", cn: "衣" },
  { key: "u", cn: "乌" },
];
const SPLIT_LABEL = {
  train_short: "短句进程语料",
  train_long: "长句进程语料",
  eval: "held-out 听辨集",
};

const $ = (id) => document.getElementById(id);
let state = null;
let selectedStep = null;
let currentSplit = "eval";
let currentRid = null;
let recMap = {};
let splitSizes = { train_short: 80, train_long: 80, eval: 20 };
let jobTimer = null;
let loggedPoints = 0;

async function api(path, body) {
  const opts = body === undefined
    ? { method: "GET" }
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const resp = await fetch(path, opts);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok || data.error) throw new Error(data.error || `HTTP ${resp.status}`);
  return data;
}

let toastTimer = null;
function toast(msg, ms = 2600) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), ms);
}

/* ------------------------------------------------------------- curve chart */
const canvas = $("curve");
const ctx = canvas.getContext("2d");
let geom = null;

function resizeCanvas() {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 800;
  const h = 340;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { w, h };
}

function lossY(v, maxRaw) {
  const m = Math.log1p(maxRaw);
  return Math.log1p(Math.max(0, v)) / (m || 1);
}

function drawCurve() {
  const { w, h } = resizeCanvas();
  const pad = { l: 52, r: 18, t: 18, b: 36 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  ctx.clearRect(0, 0, w, h);
  if (!state || !state.session.curve.length) {
    ctx.fillStyle = "#93a0bd";
    ctx.font = "13px sans-serif";
    ctx.fillText("暂无曲线数据", pad.l, h / 2);
    return;
  }
  const curve = state.session.curve;
  const steps = curve.map((p) => p.step);
  const maxStep = Math.max(...steps, 1);
  const maxRaw = Math.max(
    0.2,
    ...curve.map((p) => Math.max(p.global_loss, p.lane_loss.A, p.lane_loss.B))
  );
  const X = (s) => pad.l + ((s - 1) / Math.max(1, maxStep - 1)) * pw;
  const Y = (v) => pad.t + ph - lossY(v, maxRaw) * ph;
  geom = { pad, pw, ph, X, Y, maxStep, maxRaw };

  // grid + y ticks (log-ish scale, raw labels)
  ctx.strokeStyle = "#222c45";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#7e8bad";
  ctx.font = "11px ui-monospace, Menlo, monospace";
  const ticks = [0, 0.1, 0.25, 0.5, 1, 2, 5, 10].filter((t) => t <= maxRaw * 1.05);
  for (const t of ticks) {
    const y = Y(t);
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(pad.l + pw, y);
    ctx.stroke();
    ctx.fillText(t.toFixed(t < 1 ? 2 : 0), 8, y + 4);
  }
  // x ticks
  for (let s = 1; s <= maxStep; s++) {
    if (maxStep <= 12 || s % 2 === 0 || s === maxStep) {
      const x = X(s);
      ctx.strokeStyle = "#1c2540";
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, pad.t + ph);
      ctx.stroke();
      ctx.fillStyle = "#7e8bad";
      ctx.textAlign = "center";
      ctx.fillText(String(s), x, h - 12);
      ctx.textAlign = "left";
    }
  }
  ctx.fillStyle = "#93a0bd";
  ctx.fillText("全局更新 →", pad.l + pw - 70, h - 2);
  ctx.save();
  ctx.translate(14, pad.t + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("损失 (log 刻度)", 0, 0);
  ctx.restore();

  // swap markers
  for (const ev of state.session.swap_events || []) {
    if (ev.at_step >= 1) {
      const x = X(ev.at_step);
      ctx.strokeStyle = "rgba(255,176,32,.75)";
      ctx.setLineDash([5, 5]);
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, pad.t + ph);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#ffb020";
      ctx.font = "11px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("对调", x, pad.t + 10);
      ctx.textAlign = "left";
    }
  }

  function line(key, color, width, dash) {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash || []);
    ctx.beginPath();
    curve.forEach((p, i) => {
      const x = X(p.step);
      const y = Y(key === "global" ? p.global_loss : p.lane_loss[key]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.setLineDash([]);
    for (const p of curve) {
      const x = X(p.step);
      const y = Y(key === "global" ? p.global_loss : p.lane_loss[key]);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x, y, 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  line("global", "rgba(199,208,232,.85)", 1.6, [4, 4]);
  line("A", "#5b8cff", 2.4);
  line("B", "#ff9f43", 2.4);

  // selected marker
  if (selectedStep != null && selectedStep >= 1 && selectedStep <= maxStep) {
    const x = X(selectedStep);
    ctx.strokeStyle = "#37d0c4";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(x, pad.t);
    ctx.lineTo(x, pad.t + ph);
    ctx.stroke();
    const p = curve.find((q) => q.step === selectedStep);
    if (p) {
      for (const [key, color] of [["A", "#5b8cff"], ["B", "#ff9f43"]]) {
        const y = Y(p.lane_loss[key]);
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(x, y, 6, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
    }
  }
}

function stepFromEvent(evt) {
  if (!geom || !state) return null;
  const rect = canvas.getBoundingClientRect();
  const mx = evt.clientX - rect.left;
  const curve = state.session.curve;
  let best = curve[0].step;
  let bestD = Infinity;
  for (const p of curve) {
    const d = Math.abs(geom.X(p.step) - mx);
    if (d < bestD) { bestD = d; best = p.step; }
  }
  return best;
}

canvas.addEventListener("click", (evt) => {
  const s = stepFromEvent(evt);
  if (s != null) selectStep(s);
});
canvas.addEventListener("mousemove", (evt) => {
  const tip = $("curve-tip");
  const s = stepFromEvent(evt);
  if (s == null || !state) { tip.style.display = "none"; return; }
  const p = state.session.curve.find((q) => q.step === s);
  if (!p) return;
  const rect = canvas.getBoundingClientRect();
  tip.style.display = "block";
  tip.innerHTML =
    `<strong>全局更新 #${p.step}</strong><br>` +
    `全局损失 ${p.global_loss.toFixed(4)} · 准确率 ${(p.global_accuracy * 100).toFixed(0)}%<br>` +
    `A(${p.lane_split.A === "train_short" ? "短" : "长"}) 损失 ${p.lane_loss.A.toFixed(4)} · 准 ${(p.lane_accuracy.A * 100).toFixed(0)}%<br>` +
    `B(${p.lane_split.B === "train_short" ? "短" : "长"}) 损失 ${p.lane_loss.B.toFixed(4)} · 准 ${(p.lane_accuracy.B * 100).toFixed(0)}%<br>` +
    `累计录音 ${p.processed}`;
  let tx = evt.clientX - rect.left + 14;
  if (tx > rect.width - 230) tx -= 240;
  tip.style.left = `${tx}px`;
  tip.style.top = `${evt.clientY - rect.top - 60}px`;
});
canvas.addEventListener("mouseleave", () => { $("curve-tip").style.display = "none"; });

function selectStep(s) {
  selectedStep = s;
  const p = state.session.curve.find((q) => q.step === s);
  $("selected-step").textContent = `#${s}`;
  $("save-name").value = `curve_step_${s}`;
  if (p) {
    $("selected-meta").textContent =
      `全局损失 ${p.global_loss.toFixed(4)} · 累计录音 ${p.processed}`;
  }
  drawCurve();
}

/* ------------------------------------------------------------- rendering */
function renderState() {
  const sess = state.session;
  $("badge-step").textContent = `全局更新 ${sess.step} · 累计录音 ${sess.total_processed}`;
  if (selectedStep == null || selectedStep > sess.step) selectedStep = sess.step;
  selectStep(selectedStep);

  for (const lane of ["A", "B"]) {
    const split = sess.assignment[lane];
    const isShort = split === "train_short";
    $("corpus-" + lane).textContent = isShort ? "短句进程（short sentences）" : "长句进程（long sentences）";
    const cur = sess.cursors[lane];
    const total = splitSizes[split] || 80;
    $("bar-" + lane).style.width = `${Math.min(100, (cur / total) * 100)}%`;
    const last = sess.curve[sess.curve.length - 1];
    if (last) {
      $("stats-" + lane).textContent =
        `游标 ${cur}/${total} 条\n最新损失 ${last.lane_loss[lane].toFixed(4)} · 车道准确率 ${(last.lane_accuracy[lane] * 100).toFixed(0)}%`;
    } else {
      $("stats-" + lane).textContent = `游标 ${cur}/${total} 条`;
    }
  }

  const sel = $("ckpt-select");
  const current = sel.value;
  sel.innerHTML = state.checkpoints.map((c) =>
    `<option value="${c.name}">${c.name} · step ${c.step} · ${c.processed} 条</option>`).join("");
  if (state.checkpoints.some((c) => c.name === current)) sel.value = current;

  const job = state.job || {};
  if (job.running) {
    $("job-bar").style.width = `${job.total ? (job.done / job.total) * 100 : 0}%`;
    $("job-status").textContent = `训练中 ${job.done}/${job.total}`;
    if (job.points.length > loggedPoints) {
      const log = $("train-log");
      for (let i = loggedPoints; i < job.points.length; i++) {
        const p = job.points[i];
        log.textContent += `update ${String(p.step).padStart(2)}  g_loss=${p.global_loss.toFixed(4)} acc=${(p.global_accuracy * 100).toFixed(0)}%  A=${p.lane_loss.A.toFixed(3)} B=${p.lane_loss.B.toFixed(3)}\n`;
        log.scrollTop = log.scrollHeight;
      }
      loggedPoints = job.points.length;
    }
  } else {
    $("job-bar").style.width = job.error ? "100%" : "100%";
    if (job.error) {
      $("job-status").textContent = "出错：" + job.error;
      $("train-log").textContent += `\n[error] ${job.error}\n`;
    } else if (job.total) {
      $("job-status").textContent = `完成 ${job.done}/${job.total} 步`;
    } else {
      $("job-status").textContent = "空闲";
    }
  }
  $("predict-step").textContent = `当前模型：第 ${sess.step} 次更新 · ${sess.param_count.toLocaleString()} 参数`;
}

async function refreshState() {
  state = await api("/api/state");
  renderState();
}

/* ------------------------------------------------------------- job poll */
function startJobPolling() {
  clearInterval(jobTimer);
  jobTimer = setInterval(async () => {
    await refreshState().catch(() => {});
    if (state && state.job && !state.job.running) {
      clearInterval(jobTimer);
      if (state.job.error) toast("训练中断：" + state.job.error, 4200);
      else toast(`训练完成，当前第 ${state.session.step} 次全局更新`);
      await loadReport();
    }
  }, 600);
}

async function runTraining(steps, afterLoad) {
  $("train-log").textContent = "";
  loggedPoints = 0;
  try {
    if (afterLoad) await api("/api/load-checkpoint", { name: afterLoad });
    await refreshState();
    const r = await api("/api/train", { steps });
    if (r.started === false) { toast(r.error || "已有训练在运行"); return; }
    toast(`开始执行 ${steps} 次全局更新…`);
    startJobPolling();
  } catch (e) {
    toast("操作失败：" + e.message, 4200);
  }
}

/* ------------------------------------------------------------- recordings */
async function loadRecordings(split) {
  currentSplit = split;
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.split === split));
  const data = await api(`/api/recordings?split=${split}`);
  recMap = {};
  const list = $("rec-list");
  list.innerHTML = "";
  for (const r of data.recordings) {
    recMap[r.id] = r;
    const b = document.createElement("button");
    b.className = "rec-item";
    b.dataset.id = r.id;
    b.innerHTML = `${r.text}<span class="rid">${r.id} · ${r.duration}s</span>`;
    b.addEventListener("click", () => selectRecording(r.id));
    list.appendChild(b);
  }
  if (data.recordings.length) selectRecording(data.recordings[0].id);
}

function selectRecording(rid) {
  currentRid = rid;
  document.querySelectorAll(".rec-item").forEach((b) => b.classList.toggle("active", b.dataset.id === rid));
  const r = recMap[rid];
  $("rec-meta").textContent = `📼 ${r.text}（${SPLIT_LABEL[r.split] || r.split} · ${r.duration}s）`;
  const player = $("player");
  player.src = r.url;
  $("pred-result").innerHTML = "";
  $("quiz-feedback").textContent = "";
  window.__lastPredKey = null;
  document.querySelectorAll(".vowel-btn").forEach((b) => { b.classList.remove("correct", "wrong"); b.disabled = false; });
}

function renderPrediction(res) {
  window.__lastPredKey = res.predicted;
  const box = $("pred-result");
  const bars = res.probabilities.map((p) => `
    <div class="prob-row">
      <span>${p.cn} ${p.vowel}</span>
      <div class="prob-track"><div class="prob-fill" style="width:${(p.p * 100).toFixed(1)}%"></div></div>
      <span>${(p.p * 100).toFixed(1)}%</span>
    </div>`).join("");
  box.innerHTML = `
    <div class="pred-head">
      <span class="pred-vowel">${res.predicted_cn} · ${res.predicted}</span>
      <span class="pred-conf">置信度 ${(res.confidence * 100).toFixed(1)}% · 推理 ${res.latency_ms} ms · 模型第 ${res.model_step} 步</span>
    </div>
    <div class="prob-bars">${bars}</div>`;
}

/* ------------------------------------------------------------- report */
async function loadReport() {
  try {
    const rep = await api("/api/report");
    const body = $("report-body");
    const summary = `验收${rep.passed ? "全部通过" : "存在失败"} · 总耗时 ${rep.elapsed_s}s · 存点→首预测最大 ${rep.max_open_predict_s.toFixed(4)}s（限 2s） · 对调续训最大参数差 ${rep.swap_max_param_diff.toExponential(2)}（限 1e-4） · 普通续训差 ${rep.plain_max_param_diff.toExponential(2)} · 累计录音 ${rep.reference_processed}`;
    body.innerHTML = `<div class="report-summary"><strong>${rep.passed ? "✅" : "❌"}</strong> ${summary}</div>` +
      rep.checks.map((c) => `
        <div class="report-check ${c.ok ? "pass" : "fail"}">
          <span class="mark">${c.ok ? "PASS" : "FAIL"}</span>
          <div><div>${c.name}</div><div class="detail">${c.detail || ""}</div></div>
        </div>`).join("");
  } catch (e) {
    $("report-body").innerHTML = `<span class="muted">暂无验收报告，可在仓库根目录运行 <code>python3 verify.py --dual-core</code> 生成。</span>`;
  }
}

/* ------------------------------------------------------------- wiring */
$("btn-save-selected").addEventListener("click", async () => {
  if (selectedStep == null) return toast("请先在曲线上选择一个更新点");
  const name = ($("save-name").value || `curve_step_${selectedStep}`).replace(/[^A-Za-z0-9_\-]/g, "_");
  try {
    const r = await api("/api/save-at", { step: selectedStep, name });
    toast(`已保存第 ${selectedStep} 次更新状态 → checkpoints/${name}/`);
    await refreshState();
    $("ckpt-select").value = name;
  } catch (e) { toast("保存失败：" + e.message, 4200); }
});

$("btn-load-canonical").addEventListener("click", async () => {
  try {
    await api("/api/load-checkpoint", { name: "global_update_007" });
    $("train-log").textContent = "";
    loggedPoints = 0;
    await refreshState();
    toast("已打开第 7 次全局更新存点（未执行任何新步）");
  } catch (e) { toast("打开存点失败：" + e.message, 4200); }
});

$("btn-load-selected").addEventListener("click", async () => {
  const name = $("ckpt-select").value;
  try {
    await api("/api/load-checkpoint", { name });
    loggedPoints = 0;
    await refreshState();
    toast(`已打开存点 ${name}（第 ${state.session.step} 步，未额外走步）`);
  } catch (e) { toast("打开存点失败：" + e.message, 4200); }
});

$("btn-swap").addEventListener("click", async () => {
  try {
    await api("/api/swap", {});
    await refreshState();
    toast("已对调：进程 A ↔ 进程 B 的长短句分配；全局轨迹不变");
  } catch (e) { toast("对调失败：" + e.message, 4200); }
});

$("btn-fresh").addEventListener("click", async () => {
  try {
    await api("/api/reset-fresh", {});
    await refreshState();
    toast("已重置为从头训练（初始参数，第 0 步）");
    await runTraining(10);
  } catch (e) { toast(e.message, 4200); }
});

$("btn-resume3").addEventListener("click", () => runTraining(3, "global_update_007"));
$("btn-train-custom").addEventListener("click", () => {
  const n = Math.max(1, Math.min(10, parseInt($("train-steps").value || "3", 10)));
  runTraining(n);
});

document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => loadRecordings(t.dataset.split)));

$("btn-predict").addEventListener("click", async () => {
  if (!currentRid) return toast("请先选择一条录音");
  const btn = $("btn-predict");
  btn.disabled = true;
  btn.textContent = "预测中…";
  try {
    const res = await api("/api/predict", { rid: currentRid });
    renderPrediction(res);
    $("quiz-feedback").textContent = `模型判断：${res.predicted_cn}（${res.predicted}），真实目标元音待你听辨后揭晓。`;
  } catch (e) { toast("预测失败：" + e.message, 4200); }
  finally { btn.disabled = false; btn.textContent = "模型预测元音"; }
});

const vowelBox = $("vowel-btns");
VOWELS.forEach((v) => {
  const b = document.createElement("button");
  b.className = "vowel-btn";
  b.textContent = `${v.cn} ${v.key}`;
  b.dataset.key = v.key;
  b.addEventListener("click", () => {
    const rec = recMap[currentRid];
    if (!rec) return;
    const trueKey = rec.target;
    document.querySelectorAll(".vowel-btn").forEach((bb) => {
      bb.disabled = true;
      if (bb.dataset.key === trueKey) bb.classList.add("correct");
    });
    if (v.key === trueKey) b.classList.add("correct");
    else b.classList.add("wrong");
    const modelKey = window.__lastPredKey || null;
    const modelNote = modelKey
      ? ` · 模型预测 <strong style="color:${modelKey === trueKey ? "var(--ok)" : "var(--bad)"}">${VOWELS.find((x) => x.key === modelKey).cn} ${modelKey}</strong> ${modelKey === trueKey ? "正确" : "错误"}`
      : "";
    $("quiz-feedback").innerHTML =
      `你的听辨：<strong>${VOWELS.find((x) => x.key === v.key).cn}</strong> · ` +
      `真实元音：<strong style="color:var(--ok)">${VOWELS.find((x) => x.key === trueKey).cn} ${trueKey}</strong> ` +
      `${v.key === trueKey ? "✅ 听辨正确" : "❌ 再听听共振峰"}${modelNote}`;
  });
  vowelBox.appendChild(b);
});

$("btn-refresh-report").addEventListener("click", loadReport);
window.addEventListener("resize", drawCurve);

/* ----------------------------------------------------- cross-version sign-off */
const so = {
  overview: null,
  takes: [],
  selectedTake: null,
  selectedCue: null,
  lastSignoff: null,
};

async function soLoadOverview() {
  so.overview = await api("/api/signoff/overview");
  const sealed = so.overview.signoff_count;
  $("so-summary").textContent =
    `已签 ${sealed}/${so.overview.target} 份 · 待核 ${so.overview.pending.length} 条 · ` +
    `${so.overview.versions.length} 版本 / ${so.overview.speakers.length} 说话人`;

  const sheets = $("so-sheets");
  sheets.innerHTML = "";
  for (const s of so.overview.sheets) {
    const b = document.createElement("button");
    b.className = "so-item" + (s.pending ? " pending" : "");
    b.innerHTML = `${s.sheet_id}<span class="sub">带速 ${s.tape_speed ?? "缺失"} · 条目 ${s.cues}` +
      `</span><span class="so-tag ${s.pending ? "warn" : "ok"}">${s.status}</span>`;
    b.addEventListener("click", () => soLoadCues(s.sheet_id));
    sheets.appendChild(b);
  }

  const pending = $("so-pending");
  pending.innerHTML = so.overview.pending.length
    ? ""
    : `<span class="muted">无待核单据</span>`;
  for (const p of so.overview.pending) {
    const b = document.createElement("button");
    b.className = "so-item pending";
    b.innerHTML = `${p.cue_id}<span class="sub">${p.sheet_id} · ${p.title} · ${p.speaker}</span>` +
      `<span class="so-tag warn">${p.reason}</span>`;
    pending.appendChild(b);
  }

  const vs = $("so-version");
  vs.innerHTML = so.overview.versions.map((v) => `<option value="${v}">${v}</option>`).join("");

  const lanes = $("so-lanes");
  lanes.innerHTML = "";
  for (const [lane, ver] of Object.entries(so.overview.lanes)) {
    const d = document.createElement("div");
    d.className = "so-lane";
    d.innerHTML = `<div class="lane-name">${lane}</div><div class="lane-ver">${ver}</div>`;
    lanes.appendChild(d);
  }
  soLoadCues(null);
}

async function soLoadCues(sheetId) {
  const data = await api(`/api/signoff/cues${sheetId ? `?sheet=${sheetId}` : ""}`);
  const sel = $("so-cue");
  const convertible = data.cues.filter((c) => !c.pending);
  sel.innerHTML = convertible.map((c) =>
    `<option value="${c.sheet_id}|${c.cue_id}">${c.cue_id} · ${c.speaker} · ${c.title}` +
    ` [${c.in_sample}..${c.out_sample}]</option>`).join("");
  so.selectedCue = convertible.length ? convertible[0] : null;
}

async function soLoadTakes() {
  const version = $("so-version").value;
  const data = await api(`/api/signoff/takes?version=${encodeURIComponent(version)}`);
  so.takes = data.takes;
  const box = $("so-takes");
  box.innerHTML = "";
  for (const t of so.takes) {
    const b = document.createElement("button");
    b.className = "so-item";
    b.dataset.id = t.take_id;
    b.innerHTML = `${t.speaker} · ${t.version}<span class="sub">${t.take_id} · ${t.text} · ${t.duration.toFixed(2)}s</span>`;
    b.addEventListener("click", () => {
      so.selectedTake = t;
      box.querySelectorAll(".so-item").forEach((x) => x.classList.toggle("active", x === b));
    });
    box.appendChild(b);
  }
  so.selectedTake = so.takes[0] || null;
  box.querySelector(".so-item")?.classList.add("active");
}

$("so-version").addEventListener("change", soLoadTakes);
$("btn-so-refresh").addEventListener("click", () => soLoadOverview().then(soLoadTakes).catch((e) => toast(e.message)));

$("btn-so-marker").addEventListener("click", async () => {
  if (!so.selectedTake) return toast("请先选择一条配音");
  const start = parseInt($("so-start").value, 10);
  const end = parseInt($("so-end").value, 10);
  const markerId = `mk_ui_${Date.now()}`;
  try {
    await api("/api/signoff/marker", {
      marker_id: markerId, take_id: so.selectedTake.take_id,
      start_sample: start, end_sample: end,
    });
    so.selectedTake._marker = markerId;
    toast(`已加采样点标记 ${start}..${end}（${markerId}）`);
  } catch (e) { toast("标记失败：" + e.message, 4000); }
});

$("btn-so-sign").addEventListener("click", async () => {
  if (!so.selectedTake) return toast("请先选择一条配音");
  if (!so.selectedTake._marker) return toast("请先对配音加采样点标记");
  const raw = $("so-cue").value;
  if (!raw) return toast("没有可签的条目（待核单据不能签）");
  const [sheetId, cueId] = raw.split("|");
  const signoffId = `so_ui_${Date.now()}`;
  try {
    const r = await api("/api/signoff/sign", {
      signoff_id: signoffId, sheet_id: sheetId, cue_id: cueId,
      take_id: so.selectedTake.take_id, marker_id: so.selectedTake._marker,
    });
    so.lastSignoff = signoffId;
    const e = r.edge_check;
    $("so-result").innerHTML =
      `已签 <strong>${signoffId}</strong><br>` +
      `版本 ${r.signoff.version} · 说话人 ${r.signoff.speaker} · ` +
      `片段 [${r.signoff.start_sample}..${r.signoff.end_sample}]<br>` +
      `首尾位置差 ${e.head_position_diff}/${e.tail_position_diff}（限 1 采样点）· ` +
      `长度精确 ${e.length_exact}`;
    const player = $("so-player");
    player.src = `/api/signoff/clip/${signoffId}.wav`;
    player.play().catch(() => {});
    await soLoadOverview();
    toast("签样完成，片段可回听且已冻结");
  } catch (e) { toast("签发失败：" + e.message, 4200); }
});

$("btn-so-reopen").addEventListener("click", async () => {
  if (!so.lastSignoff) return toast("还没有已签发的片段");
  try {
    const r = await api("/api/signoff/reopen", { signoff_id: so.lastSignoff });
    const s = r.signoff;
    $("so-result").innerHTML =
      `复开 <strong>${so.lastSignoff}</strong>（密封，音频不可换）<br>` +
      `版本 ${s.version} · 说话人 ${s.speaker} · 标记 ${s.marker_id} · ` +
      `片段 [${s.start_sample}..${s.end_sample}]`;
    $("so-player").src = r.clip_url;
    $("so-player").play().catch(() => {});
    toast("复开仅回听原片段，版本/说话人/选段不变");
  } catch (e) { toast("复开失败：" + e.message, 4000); }
});

$("btn-so-switch-all").addEventListener("click", async () => {
  if (!so.overview) return;
  const versions = so.overview.versions;
  const t0 = performance.now();
  try {
    const results = await Promise.all(["L0", "L1", "L2", "L3"].map((lane) =>
      api("/api/signoff/switch-lane", {
        lane, version: versions[Math.floor(Math.random() * versions.length)],
      })));
    const elapsed = performance.now() - t0;
    $("so-switch-ms").textContent =
      `本次四路并发换版 ${elapsed.toFixed(2)}ms（P95 限 ${so.overview.switch_limit_ms}ms）`;
    await soLoadOverview();
    toast(`四路已同时换版：${results.map((r) => `${r.lane.lane}=${r.lane.version}`).join(" ")}`);
  } catch (e) { toast("换版失败：" + e.message, 4000); }
});

async function initSignoff() {
  await soLoadOverview();
  await soLoadTakes();
}

/* ------------------------------------------------------------- init */
(async function init() {
  try {
    const [s, rs, rl] = await Promise.all([
      api("/api/state"),
      api("/api/recordings?split=train_short"),
      api("/api/recordings?split=train_long"),
    ]);
    splitSizes.train_short = rs.recordings.length;
    splitSizes.train_long = rl.recordings.length;
    state = s;
    loggedPoints = (state.job && state.job.points ? state.job.points.length : 0);
    renderState();
    await loadRecordings("eval");
    await loadReport();
    await initSignoff();
  } catch (e) {
    $("badge-health").textContent = "服务异常";
    toast("初始化失败：" + e.message, 5000);
  }
})();
