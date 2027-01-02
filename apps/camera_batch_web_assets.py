from __future__ import annotations


INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light">
  <title>摄像头人数巡检</title>
  <link rel="stylesheet" href="/assets/app.css">
  <script src="/assets/app.js" defer></script>
</head>
<body>
  <main class="shell">
    <header class="hero">
      <div class="hero-copy">
        <p class="eyebrow">HIKVISION · CAMERA BATCH YOLO</p>
        <h1>摄像头人数巡检</h1>
        <p class="lede">每次点击都会重新抓取所有已启用摄像头的当前画面，使用 YOLO 重新识别，并在下方展示本次识别到人的标注图。</p>
      </div>
      <div class="hero-action">
        <button id="start-button" class="primary-button" type="button">
          <span class="button-mark" aria-hidden="true"></span>
          <span id="button-label">开始检测</span>
        </button>
        <p class="action-hint">同一时间只运行一个检测任务</p>
      </div>
    </header>

    <section class="status-panel" aria-live="polite">
      <div class="status-row">
        <div class="status-copy">
          <span id="status-dot" class="status-dot idle" aria-hidden="true"></span>
          <span id="status-text">准备就绪</span>
        </div>
        <span id="elapsed-text" class="elapsed-text"></span>
      </div>
      <div class="progress-track" role="progressbar" aria-label="检测进度" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0" id="progress-track">
        <div id="progress-bar" class="progress-bar"></div>
      </div>
      <p id="progress-detail" class="progress-detail">点击“开始检测”读取摄像头并运行识别。</p>
    </section>

    <section id="summary-section" class="summary-grid" hidden aria-label="检测汇总">
      <article class="metric">
        <span class="metric-label">已处理</span>
        <strong id="metric-processed">0</strong>
        <span id="metric-selected" class="metric-note"></span>
      </article>
      <article class="metric metric-accent">
        <span class="metric-label">识别到人的摄像头</span>
        <strong id="metric-cameras">0</strong>
        <span id="metric-people" class="metric-note">画面人体框合计 0</span>
      </article>
      <article class="metric">
        <span class="metric-label">抓图成功</span>
        <strong id="metric-captured">0</strong>
        <span id="metric-capture-failed" class="metric-note">失败 0</span>
      </article>
      <article class="metric">
        <span class="metric-label">本次耗时</span>
        <strong id="metric-duration">—</strong>
        <span class="metric-note">抓图与识别总计</span>
      </article>
    </section>

    <section class="gallery-section" aria-labelledby="gallery-title">
      <div class="section-heading">
        <div>
          <p class="eyebrow">PEOPLE DETECTED</p>
          <h2 id="gallery-title">识别到人的画面</h2>
        </div>
        <p id="result-meta" class="result-meta"></p>
      </div>
      <div id="page-message" class="page-message">
        正在读取最近一次检测结果…
      </div>
      <div id="gallery" class="gallery" aria-live="polite"></div>
    </section>
  </main>

  <dialog id="image-dialog" class="image-dialog">
    <div class="dialog-card">
      <div class="dialog-header">
        <div>
          <p class="eyebrow">ANNOTATED IMAGE</p>
          <h3 id="dialog-title"></h3>
        </div>
        <button id="dialog-close" class="icon-button" type="button" aria-label="关闭大图">关闭</button>
      </div>
      <div class="dialog-image-wrap">
        <img id="dialog-image" alt="">
      </div>
      <p id="dialog-meta" class="dialog-meta"></p>
    </div>
  </dialog>
</body>
</html>
"""


APP_CSS = """:root {
  --ink: #17211b;
  --muted: #637068;
  --line: #dce4dd;
  --surface: #ffffff;
  --canvas: #f3f6f2;
  --forest: #155b3d;
  --forest-dark: #0d412c;
  --mint: #dff2e7;
  --amber: #c56a11;
  --amber-soft: #fff1d9;
  --danger: #a83d34;
  --shadow: 0 18px 45px rgba(24, 47, 35, 0.09);
}

* { box-sizing: border-box; }

[hidden] { display: none !important; }

body {
  margin: 0;
  color: var(--ink);
  background:
    radial-gradient(circle at 12% 0%, rgba(189, 225, 203, 0.7), transparent 34rem),
    linear-gradient(180deg, #eef4ef 0, var(--canvas) 22rem);
  font-family: "Microsoft YaHei UI", "PingFang SC", "Segoe UI", sans-serif;
  min-height: 100vh;
}

button { font: inherit; }

.shell {
  width: min(1480px, calc(100% - 48px));
  margin: 0 auto;
  padding: 42px 0 72px;
}

.hero {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 32px;
  padding: 10px 4px 30px;
}

.hero-copy { max-width: 850px; }

.eyebrow {
  margin: 0 0 10px;
  color: var(--forest);
  font-size: 12px;
  font-weight: 800;
  letter-spacing: 0.15em;
}

h1, h2, h3, p { margin-top: 0; }

h1 {
  margin-bottom: 14px;
  font-size: clamp(34px, 4vw, 56px);
  line-height: 1.08;
  letter-spacing: -0.04em;
}

.lede {
  margin-bottom: 0;
  color: var(--muted);
  font-size: 16px;
  line-height: 1.8;
}

.hero-action {
  flex: 0 0 auto;
  text-align: right;
}

.primary-button {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 11px;
  min-width: 176px;
  min-height: 54px;
  padding: 0 24px;
  border: 0;
  border-radius: 14px;
  color: #fff;
  background: var(--forest);
  box-shadow: 0 12px 26px rgba(21, 91, 61, 0.24);
  font-size: 17px;
  font-weight: 800;
  cursor: pointer;
  transition: transform 160ms ease, background 160ms ease, box-shadow 160ms ease;
}

.primary-button:hover:not(:disabled) {
  background: var(--forest-dark);
  box-shadow: 0 14px 30px rgba(21, 91, 61, 0.32);
  transform: translateY(-1px);
}

.primary-button:disabled {
  cursor: wait;
  opacity: 0.65;
  box-shadow: none;
}

.button-mark {
  width: 10px;
  height: 10px;
  border: 2px solid currentColor;
  border-radius: 50%;
}

.primary-button:disabled .button-mark {
  border-right-color: transparent;
  animation: spin 900ms linear infinite;
}

.action-hint {
  margin: 9px 0 0;
  color: var(--muted);
  font-size: 12px;
}

.status-panel {
  padding: 22px 24px;
  border: 1px solid rgba(220, 228, 221, 0.9);
  border-radius: 18px;
  background: rgba(255, 255, 255, 0.86);
  box-shadow: var(--shadow);
  backdrop-filter: blur(12px);
}

.status-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 20px;
}

.status-copy {
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 16px;
  font-weight: 800;
}

.status-dot {
  width: 11px;
  height: 11px;
  border-radius: 50%;
  background: #8a978f;
}

.status-dot.running {
  background: #e09535;
  box-shadow: 0 0 0 6px rgba(224, 149, 53, 0.16);
}

.status-dot.done { background: #2d8b5d; }
.status-dot.error { background: var(--danger); }

.elapsed-text { color: var(--muted); font-variant-numeric: tabular-nums; }

.progress-track {
  height: 8px;
  margin-top: 18px;
  overflow: hidden;
  border-radius: 999px;
  background: #e6ebe7;
}

.progress-bar {
  width: 0;
  height: 100%;
  border-radius: inherit;
  background: linear-gradient(90deg, var(--forest), #45a375);
  transition: width 280ms ease;
}

.progress-detail {
  margin: 12px 0 0;
  color: var(--muted);
  font-size: 14px;
}

.summary-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 16px;
  margin-top: 20px;
}

.metric {
  display: flex;
  min-height: 142px;
  flex-direction: column;
  padding: 22px;
  border: 1px solid var(--line);
  border-radius: 18px;
  background: var(--surface);
}

.metric-accent {
  border-color: #b9dcc8;
  background: linear-gradient(150deg, #eff9f2, #fff);
}

.metric-label { color: var(--muted); font-size: 13px; }

.metric strong {
  margin-top: 8px;
  font-size: 38px;
  line-height: 1;
  font-variant-numeric: tabular-nums;
}

.metric-note { margin-top: auto; padding-top: 14px; color: var(--muted); font-size: 12px; }

.gallery-section { margin-top: 42px; }

.section-heading {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 20px;
  margin-bottom: 20px;
}

.section-heading h2 { margin-bottom: 0; font-size: 27px; letter-spacing: -0.025em; }
.result-meta { margin-bottom: 3px; color: var(--muted); font-size: 13px; text-align: right; }

.page-message {
  padding: 30px;
  border: 1px dashed #bcc9c0;
  border-radius: 18px;
  color: var(--muted);
  background: rgba(255, 255, 255, 0.54);
  text-align: center;
}

.page-message.error {
  border-color: #e0b4ae;
  color: var(--danger);
  background: #fff6f4;
}

.gallery {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(310px, 1fr));
  gap: 18px;
}

.camera-card {
  overflow: hidden;
  border: 1px solid var(--line);
  border-radius: 18px;
  background: var(--surface);
  box-shadow: 0 10px 28px rgba(24, 47, 35, 0.06);
  transition: transform 180ms ease, box-shadow 180ms ease;
}

.camera-card:hover {
  box-shadow: 0 16px 34px rgba(24, 47, 35, 0.12);
  transform: translateY(-2px);
}

.camera-image-button {
  display: block;
  width: 100%;
  padding: 0;
  border: 0;
  background: #152019;
  cursor: zoom-in;
}

.camera-image {
  display: block;
  width: 100%;
  aspect-ratio: 16 / 9;
  object-fit: contain;
  background: #152019;
}

.camera-body { padding: 17px 18px 18px; }

.camera-heading {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 14px;
}

.camera-name {
  margin: 0;
  overflow-wrap: anywhere;
  font-size: 17px;
  line-height: 1.45;
}

.people-badge {
  flex: 0 0 auto;
  padding: 5px 10px;
  border-radius: 999px;
  color: var(--forest-dark);
  background: var(--mint);
  font-size: 13px;
  font-weight: 800;
}

.camera-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 7px 12px;
  margin: 13px 0 0;
  color: var(--muted);
  font-size: 12px;
  line-height: 1.6;
}

.review-badge {
  display: inline-flex;
  align-items: center;
  padding: 2px 8px;
  border-radius: 999px;
  color: #8e4c08;
  background: var(--amber-soft);
  font-weight: 700;
}

.image-dialog {
  width: min(1440px, calc(100% - 36px));
  max-height: calc(100vh - 36px);
  padding: 0;
  border: 0;
  border-radius: 18px;
  background: transparent;
  color: var(--ink);
}

.image-dialog::backdrop { background: rgba(11, 22, 16, 0.82); backdrop-filter: blur(4px); }

.dialog-card {
  overflow: hidden;
  border-radius: 18px;
  background: var(--surface);
  box-shadow: 0 28px 80px rgba(0, 0, 0, 0.34);
}

.dialog-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 20px;
  padding: 17px 20px;
}

.dialog-header h3 { margin: 0; font-size: 20px; }
.dialog-header .eyebrow { margin-bottom: 3px; }

.icon-button {
  padding: 8px 14px;
  border: 1px solid var(--line);
  border-radius: 10px;
  color: var(--ink);
  background: #fff;
  cursor: pointer;
}

.dialog-image-wrap {
  display: grid;
  max-height: calc(100vh - 190px);
  place-items: center;
  overflow: auto;
  background: #101712;
}

.dialog-image-wrap img { display: block; max-width: 100%; max-height: calc(100vh - 190px); }
.dialog-meta { margin: 0; padding: 13px 20px 16px; color: var(--muted); font-size: 13px; }

@keyframes spin { to { transform: rotate(360deg); } }

@media (max-width: 900px) {
  .shell { width: min(100% - 28px, 1480px); padding-top: 28px; }
  .hero { align-items: flex-start; flex-direction: column; }
  .hero-action { text-align: left; }
  .summary-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

@media (max-width: 560px) {
  .summary-grid { grid-template-columns: 1fr; }
  .metric { min-height: 118px; }
  .section-heading { align-items: flex-start; flex-direction: column; }
  .result-meta { text-align: left; }
  .gallery { grid-template-columns: 1fr; }
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { scroll-behavior: auto !important; transition: none !important; animation-duration: 0.01ms !important; }
}
"""


APP_JS = """const elements = {
  button: document.getElementById("start-button"),
  buttonLabel: document.getElementById("button-label"),
  statusDot: document.getElementById("status-dot"),
  statusText: document.getElementById("status-text"),
  elapsed: document.getElementById("elapsed-text"),
  progressTrack: document.getElementById("progress-track"),
  progressBar: document.getElementById("progress-bar"),
  progressDetail: document.getElementById("progress-detail"),
  summary: document.getElementById("summary-section"),
  processed: document.getElementById("metric-processed"),
  selected: document.getElementById("metric-selected"),
  cameras: document.getElementById("metric-cameras"),
  people: document.getElementById("metric-people"),
  captured: document.getElementById("metric-captured"),
  captureFailed: document.getElementById("metric-capture-failed"),
  duration: document.getElementById("metric-duration"),
  resultMeta: document.getElementById("result-meta"),
  message: document.getElementById("page-message"),
  gallery: document.getElementById("gallery"),
  dialog: document.getElementById("image-dialog"),
  dialogTitle: document.getElementById("dialog-title"),
  dialogImage: document.getElementById("dialog-image"),
  dialogMeta: document.getElementById("dialog-meta"),
  dialogClose: document.getElementById("dialog-close"),
};

const state = {
  activeRunId: null,
  pollTimer: null,
  hasCompletedResult: false,
  selectedTotal: 0,
};

const phaseLabels = {
  preparing: "正在读取设置",
  capturing: "正在抓取摄像头图像",
  inferencing: "正在运行 YOLO 识别",
  reporting: "正在生成检测结果",
};

async function api(path, options = {}) {
  const response = await fetch(path, {
    cache: "no-store",
    credentials: "same-origin",
    ...options,
  });
  let payload = null;
  try {
    payload = await response.json();
  } catch (_error) {
    payload = null;
  }
  if (!response.ok) {
    const error = new Error(payload?.detail || `请求失败（HTTP ${response.status}）`);
    error.status = response.status;
    error.payload = payload;
    throw error;
  }
  return payload;
}

function setStatus(kind, label) {
  elements.statusDot.className = `status-dot ${kind}`;
  elements.statusText.textContent = label;
}

function setProgress(percent, detail) {
  const safePercent = Math.max(0, Math.min(100, Number(percent) || 0));
  elements.progressBar.style.width = `${safePercent}%`;
  elements.progressTrack.setAttribute("aria-valuenow", String(Math.round(safePercent)));
  if (detail) elements.progressDetail.textContent = detail;
}

function formatDuration(seconds) {
  if (seconds === null || seconds === undefined || Number.isNaN(Number(seconds))) return "—";
  const value = Math.max(0, Number(seconds));
  if (value < 60) return `${value.toFixed(value < 10 ? 1 : 0)} 秒`;
  const minutes = Math.floor(value / 60);
  const remaining = Math.round(value % 60);
  return `${minutes} 分 ${remaining} 秒`;
}

function formatTime(value) {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return new Intl.DateTimeFormat("zh-CN", {
    year: "numeric", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false,
  }).format(date);
}

function showMessage(text, isError = false) {
  elements.message.hidden = false;
  elements.message.className = isError ? "page-message error" : "page-message";
  elements.message.textContent = text;
}

function hideMessage() {
  elements.message.hidden = true;
}

function updateSummary(payload) {
  elements.summary.hidden = false;
  const summary = payload.summary || {};
  const progress = payload.progress || {};
  const isCompleted = payload.status === "completed";
  let processed = progress.completed ?? 0;
  if (isCompleted) {
    processed = summary.inference_success ?? 0;
  } else if (payload.phase === "inferencing" || payload.phase === "reporting") {
    processed = state.selectedTotal || progress.total || summary.inference_success || 0;
  }
  const selected = isCompleted ? summary.selected_cameras ?? state.selectedTotal : state.selectedTotal || progress.total || 0;
  const camerasWithPeople = isCompleted ? summary.cameras_with_people ?? 0 : progress.cameras_with_people ?? summary.cameras_with_people ?? 0;
  const visiblePeople = isCompleted ? summary.total_visible_people ?? 0 : progress.total_visible_people ?? summary.total_visible_people ?? 0;
  const captured = isCompleted ? summary.capture_success ?? 0 : progress.capture_success ?? summary.capture_success ?? 0;
  const failed = isCompleted ? summary.capture_failed ?? 0 : progress.capture_failed ?? summary.capture_failed ?? 0;
  elements.processed.textContent = String(processed);
  elements.selected.textContent = selected > 0 ? `本次选择 ${selected} 台` : "";
  elements.cameras.textContent = String(camerasWithPeople);
  elements.people.textContent = `画面人体框合计 ${visiblePeople}`;
  elements.captured.textContent = String(captured);
  elements.captureFailed.textContent = `失败 ${failed}`;
  elements.duration.textContent = formatDuration(payload.elapsed_s);
}

function updateRunning(payload) {
  const progress = payload.progress || {};
  const completed = Number(progress.completed) || 0;
  const total = Number(progress.total) || 0;
  if (payload.phase === "capturing" && total > 0) state.selectedTotal = total;
  let percent = total > 0 ? (completed / total) * 100 : 4;
  if (payload.phase === "inferencing") percent = Math.min(94, percent * 0.9 + 6);
  if (payload.phase === "reporting") percent = 96;
  setStatus("running", phaseLabels[payload.phase] || "正在检测");
  elements.elapsed.textContent = payload.elapsed_s !== undefined ? `已用 ${formatDuration(payload.elapsed_s)}` : "";
  let detail = phaseLabels[payload.phase] || "正在检测";
  if (payload.phase === "capturing" && total > 0) {
    detail = `已抓取 ${completed}/${total} 台摄像头`;
  } else if (payload.phase === "inferencing" && total > 0) {
    detail = `已识别 ${completed}/${total} 张画面`;
  }
  setProgress(percent, detail);
  updateSummary(payload);
}

function createMetaItem(label, value) {
  const item = document.createElement("span");
  item.textContent = value ? `${label} ${value}` : label;
  return item;
}

function openImage(item) {
  elements.dialogTitle.textContent = item.name;
  elements.dialogImage.src = item.image_url;
  elements.dialogImage.alt = `${item.name}的 YOLO 人体标注图`;
  const captured = formatTime(item.captured_at);
  elements.dialogMeta.textContent = `${item.people_count} 人${captured ? ` · ${captured}` : ""}${item.low_confidence ? " · 存在低置信度检测，建议复核" : ""}`;
  if (typeof elements.dialog.showModal === "function") {
    elements.dialog.showModal();
  } else {
    elements.dialog.setAttribute("open", "");
  }
}

function renderGallery(people) {
  elements.gallery.replaceChildren();
  if (!people.length) {
    showMessage("本次检测未发现识别到人的画面。");
    return;
  }
  hideMessage();
  people.forEach((item) => {
    const card = document.createElement("article");
    card.className = "camera-card";

    const imageButton = document.createElement("button");
    imageButton.type = "button";
    imageButton.className = "camera-image-button";
    imageButton.setAttribute("aria-label", `查看${item.name}的标注大图`);
    imageButton.addEventListener("click", () => openImage(item));

    const image = document.createElement("img");
    image.className = "camera-image";
    image.src = item.image_url;
    image.alt = `${item.name}的 YOLO 人体标注图`;
    image.loading = "lazy";
    image.addEventListener("error", () => {
      image.alt = "标注图加载失败";
    });
    imageButton.append(image);

    const body = document.createElement("div");
    body.className = "camera-body";
    const heading = document.createElement("div");
    heading.className = "camera-heading";
    const name = document.createElement("h3");
    name.className = "camera-name";
    name.textContent = item.name;
    const badge = document.createElement("span");
    badge.className = "people-badge";
    badge.textContent = `${item.people_count} 人`;
    heading.append(name, badge);

    const meta = document.createElement("div");
    meta.className = "camera-meta";
    const captured = formatTime(item.captured_at);
    if (captured) meta.append(createMetaItem("抓图", captured));
    if (item.image_width && item.image_height) {
      meta.append(createMetaItem("分辨率", `${item.image_width}×${item.image_height}`));
    }
    if (item.confidence_min !== null && item.confidence_min !== undefined) {
      const confidence = item.confidence_min === item.confidence_max
        ? Number(item.confidence_min).toFixed(2)
        : `${Number(item.confidence_min).toFixed(2)}–${Number(item.confidence_max).toFixed(2)}`;
      meta.append(createMetaItem("置信度", confidence));
    }
    if (item.low_confidence) {
      const review = document.createElement("span");
      review.className = "review-badge";
      review.textContent = "建议复核";
      meta.append(review);
    }
    body.append(heading, meta);
    card.append(imageButton, body);
    elements.gallery.append(card);
  });
}

function renderCompleted(payload) {
  state.activeRunId = null;
  state.hasCompletedResult = true;
  elements.button.disabled = false;
  elements.buttonLabel.textContent = "再次检测";
  setStatus("done", "本次检测完成");
  const finished = formatTime(payload.finished_at);
  elements.elapsed.textContent = formatDuration(payload.elapsed_s);
  setProgress(100, `本次检测已完成${finished ? ` · ${finished}` : ""}`);
  const summary = payload.summary || {};
  state.selectedTotal = summary.selected_cameras ?? state.selectedTotal;
  updateSummary(payload);
  elements.resultMeta.textContent = `本次识别到 ${payload.people.length} 台有人摄像头`;
  renderGallery(payload.people);
}

function renderFailed(payload) {
  state.activeRunId = null;
  elements.button.disabled = false;
  elements.buttonLabel.textContent = state.hasCompletedResult ? "再次检测" : "开始检测";
  setStatus("error", "本次检测失败");
  elements.elapsed.textContent = formatDuration(payload.elapsed_s);
  setProgress(100, "任务未完成，上一次结果仍然保留。");
  showMessage(payload.error || "检测任务失败，请查看服务端输出。", true);
}

async function pollRun(runId) {
  try {
    const payload = await api(`/api/runs/${encodeURIComponent(runId)}`);
    if (payload.status === "completed") {
      renderCompleted(payload);
      return;
    }
    if (payload.status === "failed") {
      renderFailed(payload);
      return;
    }
    updateRunning(payload);
    state.pollTimer = window.setTimeout(() => pollRun(runId), 1000);
  } catch (error) {
    if (error.status === 404) {
      state.activeRunId = null;
      elements.button.disabled = false;
      elements.buttonLabel.textContent = state.hasCompletedResult ? "再次检测" : "开始检测";
      setStatus("error", "无法获取任务状态");
      setProgress(0, "任务状态已丢失，可能服务已经重启。");
      return;
    }
    setStatus("running", "正在重新连接服务");
    elements.progressDetail.textContent = "暂时无法读取进度，稍后自动重试。";
    state.pollTimer = window.setTimeout(() => pollRun(runId), 2000);
  }
}

function followRun(runId) {
  state.activeRunId = runId;
  elements.button.disabled = true;
  elements.buttonLabel.textContent = "检测进行中";
  setStatus("running", "正在启动检测");
  elements.elapsed.textContent = "";
  setProgress(2, "正在读取摄像头设置，上一次结果暂时保留。");
  window.clearTimeout(state.pollTimer);
  pollRun(runId);
}

async function startRun() {
  if (elements.button.disabled) return;
  state.selectedTotal = 0;
  elements.button.disabled = true;
  elements.buttonLabel.textContent = "正在启动";
  setStatus("running", "正在启动检测");
  setProgress(2, "正在提交检测任务…");
  try {
    const payload = await api("/api/runs", {
      method: "POST",
      headers: { "X-Camera-Batch-Action": "start" },
    });
    followRun(payload.run_id);
  } catch (error) {
    if (error.status === 409 && error.payload?.run_id) {
      followRun(error.payload.run_id);
      return;
    }
    renderFailed({ error: error.message, elapsed_s: 0 });
    elements.button.disabled = false;
  }
}

async function loadLatest() {
  try {
    const payload = await api("/api/latest");
    if (payload.run) {
      renderCompleted(payload.run);
      return;
    }
    showMessage("还没有检测结果。点击“开始检测”读取全部已启用摄像头。");
  } catch (error) {
    showMessage(`无法读取最近一次结果：${error.message}`, true);
  }
}

elements.button.addEventListener("click", startRun);
elements.dialogClose.addEventListener("click", () => elements.dialog.close());
elements.dialog.addEventListener("click", (event) => {
  if (event.target === elements.dialog) elements.dialog.close();
});

loadLatest();
"""
