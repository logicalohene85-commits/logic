const MAX_UPLOAD_BYTES = 4 * 1024 * 1024;
const ACCEPTED_TYPES = new Set([
  "image/jpeg",
  "image/png",
  "image/webp",
  "image/bmp",
  "image/x-ms-bmp",
]);
const BOX_COLOURS = ["#00A86B", "#1F6FEB", "#D97706", "#C2185B", "#6D28D9", "#0F766E"];

const state = {
  page: "home",
  selectedFile: null,
  selectedSource: "upload",
  imageUrl: null,
  analysis: null,
  latest: null,
  error: "",
  notice: "",
  confidence: 0.25,
  iou: 0.45,
  stats: { runs: 0, detections: 0, confidenceTotal: 0, confidenceCount: 0 },
  cameraStream: null,
};

const content = document.getElementById("app-content");

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (character) => {
    const entities = {
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    };
    return entities[character];
  });
}

function navigate(page) {
  const nextHash = `#/${page}`;
  if (window.location.hash === nextHash) {
    renderPage();
    return;
  }
  window.location.hash = nextHash;
}

function pageFromHash() {
  const page = window.location.hash.replace(/^#\/?/, "");
  return ["home", "detect", "camera", "help"].includes(page) ? page : "home";
}

function renderPage() {
  const nextPage = pageFromHash();
  if (state.page === "camera" && nextPage !== "camera") stopCamera();
  state.page = nextPage;
  document.querySelectorAll(".nav-link").forEach((button) => {
    if (button.dataset.page === state.page) {
      button.setAttribute("aria-current", "page");
    } else {
      button.removeAttribute("aria-current");
    }
  });
  content.innerHTML = {
    home: homePage,
    detect: () => workspacePage("Detect", "One image per analysis", "Analyse image"),
    camera: cameraPage,
    help: helpPage,
  }[state.page]();
  bindPageEvents();
  if (state.page === "home" && state.latest?.analysis?.ok) {
    drawCanvas(
      document.getElementById("home-preview"),
      latestImageUrl(),
      state.latest.analysis,
      true,
    );
  }
  if (state.page === "detect" || (state.page === "camera" && state.selectedFile)) {
    drawWorkspaceCanvases();
  }
}

function pageHeading(title, description, extra = "") {
  return `<div class="page-heading"><div><h1>${escapeHtml(title)}</h1><p class="lede">${escapeHtml(description)}</p></div>${extra}</div>`;
}

function scopeNote() {
  return '<p class="notice">This model is subject-specific. It is not a validated general-purpose face detector, and it does not identify people.</p>';
}

function homePage() {
  const { runs, detections, confidenceTotal, confidenceCount } = state.stats;
  const mean = confidenceCount ? `${((confidenceTotal / confidenceCount) * 100).toFixed(1)}%` : null;
  const summary = runs
    ? `<dl class="readouts"><div class="readout"><dt>Analyses</dt><dd>${runs}</dd></div><div class="readout"><dt>Detections</dt><dd>${detections}</dd></div>${mean ? `<div class="readout"><dt>Mean confidence</dt><dd>${mean}</dd></div>` : ""}</dl>`
    : '<p class="muted">No analyses yet. Counts appear here after you analyse an image.</p>';
  const recent = state.latest?.analysis?.ok
    ? `<canvas id="home-preview" class="recent-preview" aria-label="Latest annotated result"></canvas><p class="recent-meta">${escapeHtml(state.latest.file.name)} | ${state.latest.analysis.count} detection${state.latest.analysis.count === 1 ? "" : "s"} | ${formatMs(state.latest.analysis.total_ms)}</p><button class="button" type="button" id="open-latest">Open this result</button>`
    : "";
  const warning = state.notice
    ? `<p class="notice notice-warning" role="alert">${escapeHtml(state.notice)}</p>`
    : "";
  return `${pageHeading("Analyse an image", "Upload a photo or take a snapshot. Analysis starts only when you choose Analyse image.")}${scopeNote()}<div class="layout-home"><section><div class="surface"><div class="dropzone"><p><strong>Choose an image to begin</strong></p><p class="caption">JPEG, PNG, WebP or BMP, up to 4 MB</p><label class="file-button" for="home-upload">Choose image</label><input id="home-upload" class="file-input" type="file" accept="image/jpeg,image/png,image/webp,image/bmp" /></div></div>${warning}<a class="text-link" href="#/camera">Take a snapshot with the camera</a><p class="privacy-note">Images are analysed in memory and are not stored.</p><div class="flow-line"><span>Choose an image</span><span>Analyse</span><span>Review and download</span></div></section><aside><h2>This session</h2>${summary}${recent}</aside></div>`;
}

function workspacePage(title, note, analyseLabel) {
  const file = state.selectedFile;
  const preview = file && state.imageUrl
    ? `<img id="image-preview" class="image-preview" src="${escapeHtml(state.imageUrl)}" alt="Selected image preview" /><p class="file-meta">${escapeHtml(file.name)} | ${formatBytes(file.size)}</p>`
    : '<div class="empty-state"><strong>No image selected</strong>Choose an image file to prepare an analysis.</div>';
  const sourceControls = `<label class="file-button" for="detect-upload">${file ? "Choose another image" : "Choose image"}</label><input id="detect-upload" class="file-input" type="file" accept="image/jpeg,image/png,image/webp,image/bmp" />`;
  const action = file
    ? `<div class="button-row"><button id="analyse-image" class="button button-primary" type="button">${escapeHtml(analyseLabel)}</button><button id="clear-image" class="button" type="button">Clear image</button></div>`
    : "";
  const result = resultPanel();
  const warning = state.notice
    ? `<p class="notice notice-warning" role="alert">${escapeHtml(state.notice)}</p>`
    : "";
  return `${pageHeading(title, title === "Camera" ? "Take a snapshot and analyse it as a single still frame." : "Choose an image, adjust thresholds if needed, then analyse it.")}${scopeNote()}<details class="settings"><summary>Params - detection thresholds</summary><div class="settings-grid"><label><span class="setting-label">Confidence threshold</span><input id="confidence-range" type="range" min="0.01" max="0.99" step="0.01" value="${state.confidence}" /><span id="confidence-value" class="setting-value">${state.confidence.toFixed(2)}</span></label><label><span class="setting-label">Overlap threshold (IoU)</span><input id="iou-range" type="range" min="0.10" max="0.95" step="0.05" value="${state.iou}" /><span id="iou-value" class="setting-value">${state.iou.toFixed(2)}</span></label></div><p class="caption">Applies to your next analysis.</p></details><div class="layout-workspace"><section class="surface"><div class="surface-header"><h2>${title === "Camera" && !file ? "Snapshot" : title === "Camera" ? "Captured image" : "Image"}</h2><span class="surface-note">${escapeHtml(note)}</span></div>${title === "Camera" && !file ? cameraCaptureMarkup() : `${sourceControls}${preview}${action}`}${warning}</section><section class="surface"><div class="surface-header"><h2>Results</h2><span class="surface-note">${resultSummary()}</span></div>${result}</section></div>`;
}

function cameraCaptureMarkup() {
  return `<video id="camera-video" class="camera-video" autoplay playsinline muted></video><p class="caption">Your browser will ask for camera access. Only the captured still frame is analysed.</p><div class="camera-controls"><button id="start-camera" class="button" type="button">Start camera</button><button id="capture-frame" class="button button-primary" type="button" disabled>Take snapshot</button><label class="file-button" for="camera-upload">Choose image instead</label><input id="camera-upload" class="file-input" type="file" accept="image/jpeg,image/png,image/webp,image/bmp" /></div><p id="camera-message" class="caption" role="status"></p>`;
}

function resultSummary() {
  if (state.error) return "Unavailable";
  if (!state.analysis) return "Not analysed yet";
  if (!state.analysis.ok) return "Unavailable";
  const count = state.analysis.count;
  return `${count} detection${count === 1 ? "" : "s"}${state.analysis.total_ms > 0 ? ` - ${formatMs(state.analysis.total_ms)}` : ""}`;
}

function resultPanel() {
  const analysis = state.analysis;
  if (state.error) {
    return `<div class="notice notice-warning" role="alert">${escapeHtml(state.error)}</div><p class="caption">Your image was not stored.</p>`;
  }
  if (!analysis?.ok) {
    return '<div class="empty-state"><strong>Prediction results will appear here</strong>Choose an image and select Analyse image. Results are shown only for an analysis you requested.</div>';
  }
  const detections = analysis.detections;
  const rows = detections.length
    ? `<ul class="detection-list">${detections.map((detection, index) => `<li class="detection-row"><span><span class="swatch" aria-hidden="true" style="background-color:${BOX_COLOURS[index % BOX_COLOURS.length]}"></span> ${escapeHtml(detection.label)}</span><span>${(detection.confidence * 100).toFixed(1)}%</span></li>`).join("")}</ul>`
    : '<p class="notice">Nothing matched at this confidence level. A clearer photo or a lower confidence threshold may find more.</p>';
  const confidenceRange = analysis.min_confidence === null
    ? ""
    : `<div class="readout"><dt>Confidence range</dt><dd>${(analysis.min_confidence * 100).toFixed(1)}% - ${(analysis.max_confidence * 100).toFixed(1)}%</dd></div>`;
  const details = `<dl class="readouts"><div class="readout"><dt>Detections</dt><dd>${analysis.count}</dd></div>${analysis.mean_confidence === null ? "" : `<div class="readout"><dt>Mean confidence</dt><dd>${(analysis.mean_confidence * 100).toFixed(1)}%</dd></div>`}${confidenceRange}<div class="readout"><dt>Inference</dt><dd>${formatMs(analysis.inference_ms)}</dd></div><div class="readout"><dt>Total</dt><dd>${formatMs(analysis.total_ms)}</dd></div><div class="readout"><dt>Threshold</dt><dd>${analysis.confidence_threshold.toFixed(2)}</dd></div><div class="readout"><dt>Overlap</dt><dd>${analysis.iou_threshold.toFixed(2)}</dd></div></dl><p class="caption">${escapeHtml(analysis.model)} | ${analysis.image_width} x ${analysis.image_height} px</p>${detections.length ? detectionTable(detections) : '<p class="caption">No boxes were produced for this image.</p>'}`;
  const raw = {
    file: state.selectedFile?.name || "image",
    model: analysis.model,
    detections,
  };
  return `<p><strong>${analysis.count} detection${analysis.count === 1 ? "" : "s"} found</strong> - ${formatMs(analysis.total_ms)} total</p><div class="canvas-pair"><figure><canvas id="source-canvas"></canvas><figcaption>Original</figcaption></figure><figure><canvas id="annotated-canvas"></canvas><figcaption>Annotated</figcaption></figure></div>${rows}<button id="download-image" class="button" type="button">Download annotated PNG</button><div class="tabs" role="tablist" aria-label="Result views"><button class="tab-button" type="button" role="tab" data-tab="details" aria-selected="true">Details</button><button class="tab-button" type="button" role="tab" data-tab="json" aria-selected="false">JSON</button></div><section id="details-panel" class="tab-panel">${details}</section><section id="json-panel" class="tab-panel" hidden><pre class="json-output">${escapeHtml(JSON.stringify(raw, null, 2))}</pre></section>`;
}

function detectionTable(detections) {
  return `<div class="table-wrap"><table class="data-table"><thead><tr><th>Class</th><th>Confidence</th><th>x1 (px)</th><th>y1 (px)</th><th>Width (px)</th><th>Height (px)</th></tr></thead><tbody>${detections.map((item) => `<tr><td>${escapeHtml(item.label)}</td><td>${Number(item.confidence).toFixed(4)}</td><td>${Number(item.x1).toFixed(1)}</td><td>${Number(item.y1).toFixed(1)}</td><td>${Number(item.width).toFixed(1)}</td><td>${Number(item.height).toFixed(1)}</td></tr>`).join("")}</tbody></table></div>`;
}

function cameraPage() {
  if (state.selectedFile && state.selectedSource === "camera") {
    return workspacePage("Camera", "One still frame per capture", "Analyse snapshot");
  }
  const warning = state.notice
    ? `<p class="notice notice-warning" role="alert">${escapeHtml(state.notice)}</p>`
    : "";
  return `${pageHeading("Camera", "Take a snapshot and analyse it the same way as an upload.")}${scopeNote()}<div class="layout-workspace"><section class="surface"><div class="surface-header"><h2>Snapshot</h2><span class="surface-note">One still frame</span></div>${cameraCaptureMarkup()}${warning}</section><section class="surface"><div class="surface-header"><h2>Results</h2><span class="surface-note">${resultSummary()}</span></div>${resultPanel()}</section></div>`;
}

function helpPage() {
  return `${pageHeading("Help", "How LOGIC works and what the results mean.")}<section class="help-section"><h2>How it works</h2><ol class="step-list"><li><strong>Upload or capture.</strong> Choose a photo on Detect, or take a snapshot on Camera.</li><li><strong>Analyse.</strong> Press Analyse image. The image is processed in memory and an annotated result is returned.</li><li><strong>Review and download.</strong> Check the marked image and confidence scores, then download the PNG if needed.</li></ol></section><section class="help-section"><h2>Reading results</h2><ul><li>Each outline marks one detection.</li><li>Confidence is the model's score for that detection; the threshold filters weaker scores.</li><li>Overlap threshold controls how much two boxes may overlap before a duplicate is removed.</li><li>Details and JSON show the measured thresholds, timing and box coordinates.</li></ul></section><section class="help-section"><h2>Your images</h2><ul><li>Images are sent to the inference endpoint for that request and are not saved to storage.</li><li>No account or upload history is kept by LOGIC.</li><li>Only analyse images of people who know their image is being analysed.</li></ul><p class="notice">Detection is not recognition. LOGIC locates objects; it does not identify people, compare faces or build profiles. Do not use it for surveillance or access decisions.</p></section><section class="help-section"><h2>Limits</h2><ul><li>The registered model is subject-specific, not a validated general-purpose face detector.</li><li>It may miss unfamiliar subjects, poor lighting, extreme angles or blur; no evaluation metrics are recorded yet.</li><li>Camera capture is one still frame, not continuous video.</li><li>For Vercel deployments, uploads are limited to 4 MB per image.</li></ul></section>`;
}

function bindPageEvents() {
  const homeUpload = document.getElementById("home-upload");
  homeUpload?.addEventListener("change", () => {
    if (homeUpload.files?.[0] && selectFile(homeUpload.files[0], "upload")) {
      navigate("detect");
    }
  });

  const fileInput = document.getElementById("detect-upload");
  fileInput?.addEventListener("change", () => {
    if (fileInput.files?.[0]) selectFile(fileInput.files[0], state.page === "camera" ? "camera" : "upload");
  });
  const cameraUpload = document.getElementById("camera-upload");
  cameraUpload?.addEventListener("change", () => {
    if (cameraUpload.files?.[0] && selectFile(cameraUpload.files[0], "upload")) {
      navigate("detect");
    }
  });

  document.getElementById("analyse-image")?.addEventListener("click", runAnalysis);
  document.getElementById("clear-image")?.addEventListener("click", clearSelectedFile);
  document.getElementById("open-latest")?.addEventListener("click", openLatest);
  document.getElementById("download-image")?.addEventListener("click", downloadAnnotated);

  document.querySelectorAll(".tab-button").forEach((button) => {
    button.addEventListener("click", () => selectTab(button.dataset.tab));
  });

  const confidence = document.getElementById("confidence-range");
  confidence?.addEventListener("input", () => {
    state.confidence = Number(confidence.value);
    document.getElementById("confidence-value").textContent = state.confidence.toFixed(2);
  });
  const iou = document.getElementById("iou-range");
  iou?.addEventListener("input", () => {
    state.iou = Number(iou.value);
    document.getElementById("iou-value").textContent = state.iou.toFixed(2);
  });

  document.getElementById("start-camera")?.addEventListener("click", startCamera);
  document.getElementById("capture-frame")?.addEventListener("click", captureFrame);
}

function selectFile(file, source) {
  state.notice = "";
  if (!ACCEPTED_TYPES.has(file.type)) {
    state.notice = "Choose a JPEG, PNG, WebP or BMP image.";
    renderPage();
    return false;
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    state.notice = "Images must be 4 MB or smaller on this deployment.";
    renderPage();
    return false;
  }
  revokeCurrentImageUrl();
  stopCamera();
  state.selectedFile = file;
  state.selectedSource = source;
  state.imageUrl = URL.createObjectURL(file);
  state.analysis = null;
  state.error = "";
  state.notice = "";
  if (state.page === "home") return true;
  renderPage();
  return true;
}

function clearSelectedFile() {
  revokeCurrentImageUrl();
  state.selectedFile = null;
  state.imageUrl = null;
  state.analysis = null;
  state.error = "";
  state.notice = "";
  renderPage();
}

function openLatest() {
  if (!state.latest) return;
  state.selectedFile = state.latest.file;
  state.selectedSource = state.latest.source;
  state.imageUrl = latestImageUrl();
  state.analysis = state.latest.analysis;
  state.error = "";
  navigate("detect");
}

function latestImageUrl() {
  if (!state.latest) return null;
  if (!state.latest.imageUrl) {
    state.latest.imageUrl = URL.createObjectURL(state.latest.file);
  }
  return state.latest.imageUrl;
}

function revokeCurrentImageUrl() {
  if (!state.imageUrl) return;
  if (state.latest?.imageUrl === state.imageUrl) {
    state.latest.imageUrl = null;
  }
  URL.revokeObjectURL(state.imageUrl);
  state.imageUrl = null;
}

async function runAnalysis(event) {
  if (!state.selectedFile) return;
  const button = event.currentTarget;
  button.disabled = true;
  button.textContent = "Analysing...";
  state.error = "";
  const form = new FormData();
  form.append("file", state.selectedFile, state.selectedFile.name);
  form.append("confidence", String(state.confidence));
  form.append("iou", String(state.iou));
  try {
    const response = await fetch("/api/predict", { method: "POST", body: form });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Image analysis is temporarily unavailable.");
    }
    state.analysis = { ...payload, ok: true };
    state.error = "";
    updateSession(payload);
    state.latest = {
      file: state.selectedFile,
      source: state.selectedSource,
      imageUrl: state.imageUrl,
      analysis: state.analysis,
    };
    renderPage();
  } catch (error) {
    state.analysis = null;
    state.error = error instanceof Error
      ? error.message
      : "Image analysis is temporarily unavailable. Please try again.";
    renderPage();
  }
}

function updateSession(analysis) {
  state.stats.runs += 1;
  state.stats.detections += analysis.count;
  for (const detection of analysis.detections) {
    state.stats.confidenceTotal += detection.confidence;
    state.stats.confidenceCount += 1;
  }
}

function selectTab(tab) {
  const details = document.getElementById("details-panel");
  const json = document.getElementById("json-panel");
  if (!details || !json) return;
  details.hidden = tab !== "details";
  json.hidden = tab !== "json";
  document.querySelectorAll(".tab-button").forEach((button) => {
    button.setAttribute("aria-selected", String(button.dataset.tab === tab));
  });
}

function drawWorkspaceCanvases() {
  if (!state.analysis?.ok || !state.imageUrl) return;
  drawCanvas(document.getElementById("source-canvas"), state.imageUrl, state.analysis, false);
  drawCanvas(document.getElementById("annotated-canvas"), state.imageUrl, state.analysis, true);
}

function drawCanvas(canvas, imageUrl, analysis, annotated) {
  if (!canvas || !imageUrl || !analysis) return;
  const image = new Image();
  image.onload = () => {
    const width = analysis.image_width;
    const height = analysis.image_height;
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    context.drawImage(image, 0, 0, width, height);
    if (!annotated) return;
    const lineWidth = Math.max(2, Math.round(Math.min(width, height) / 300));
    const fontSize = Math.max(12, Math.round(Math.min(width, height) / 32));
    context.font = `${fontSize}px system-ui, sans-serif`;
    analysis.boxes.forEach((box, index) => {
      const colour = BOX_COLOURS[index % BOX_COLOURS.length];
      const x = Math.max(0, Math.min(box.x1, width - 1));
      const y = Math.max(0, Math.min(box.y1, height - 1));
      const right = Math.max(0, Math.min(box.x2, width - 1));
      const bottom = Math.max(0, Math.min(box.y2, height - 1));
      context.strokeStyle = colour;
      context.lineWidth = lineWidth;
      context.strokeRect(x, y, right - x, bottom - y);
      const caption = `${box.label} ${box.confidence.toFixed(2)}`;
      const labelWidth = context.measureText(caption).width + 8;
      const labelHeight = fontSize + 8;
      const labelY = Math.max(0, y - labelHeight);
      context.fillStyle = colour;
      context.fillRect(x, labelY, Math.min(width - x, labelWidth), labelHeight);
      context.fillStyle = "#ffffff";
      context.fillText(caption, x + 4, labelY + fontSize);
    });
  };
  image.src = imageUrl;
}

async function downloadAnnotated() {
  const canvas = document.getElementById("annotated-canvas");
  if (!canvas || !state.selectedFile) return;
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
  if (!blob) {
    state.error = "The annotated PNG could not be created.";
    renderPage();
    return;
  }
  const link = document.createElement("a");
  const stem = state.selectedFile.name.replace(/\.[^.]+$/, "").replace(/[^\w.-]+/g, "_") || "image";
  link.href = URL.createObjectURL(blob);
  link.download = `${stem}_logic.png`;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

async function startCamera() {
  const message = document.getElementById("camera-message");
  const button = document.getElementById("start-camera");
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Camera access is not available in this browser.");
    }
    state.cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment" },
      audio: false,
    });
    const video = document.getElementById("camera-video");
    video.srcObject = state.cameraStream;
    document.getElementById("capture-frame").disabled = false;
    button.textContent = "Camera ready";
    message.textContent = "Camera is ready. Capture one still frame when you are ready.";
  } catch (error) {
    message.textContent = error instanceof Error
      ? error.message
      : "Camera access was not available.";
  }
}

function captureFrame() {
  const video = document.getElementById("camera-video");
  if (!video || !video.videoWidth || !video.videoHeight) return;
  const scale = Math.min(1, 4000 / Math.max(video.videoWidth, video.videoHeight));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
  canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  canvas.toBlob((blob) => {
    if (!blob) {
      state.notice = "The camera snapshot could not be captured.";
      renderPage();
      return;
    }
    const file = new File([blob], "camera_snapshot.jpg", { type: "image/jpeg" });
    if (selectFile(file, "camera")) navigate("camera");
  }, "image/jpeg", 0.9);
}

function stopCamera() {
  if (!state.cameraStream) return;
  state.cameraStream.getTracks().forEach((track) => track.stop());
  state.cameraStream = null;
}

function formatBytes(bytes) {
  return bytes >= 1024 * 1024
    ? `${(bytes / (1024 * 1024)).toFixed(1)} MB`
    : `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function formatMs(milliseconds) {
  if (typeof milliseconds !== "number" || milliseconds <= 0) return "Not measured";
  return milliseconds < 1 ? "<1 ms" : `${Math.round(milliseconds)} ms`;
}

async function checkHealth() {
  const label = document.getElementById("model-status");
  const indicator = document.getElementById("model-indicator");
  try {
    const response = await fetch("/api/health");
    if (!response.ok) throw new Error("Health check failed");
    const status = await response.json();
    if (status.model_available) {
      label.textContent = "Model available";
      indicator.className = "status-dot ready";
    } else {
      label.textContent = "Model unavailable";
      indicator.className = "status-dot unavailable";
    }
  } catch {
    label.textContent = "Model status unavailable";
    indicator.className = "status-dot unavailable";
  }
}

document.querySelectorAll(".nav-link").forEach((button) => {
  button.addEventListener("click", () => navigate(button.dataset.page));
});
window.addEventListener("hashchange", renderPage);
window.addEventListener("beforeunload", stopCamera);
renderPage();
checkHealth();
