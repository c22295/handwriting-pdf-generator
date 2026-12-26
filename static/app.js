/* Frontend logic for Universal Reference-Image Handwriting PDF Generator */
const state = {
  jobId: null,
  style: null,
  pool: [],
  activePaperId: "primary",
  previewUrls: { overlay: "", clean: "", ref: "" },
  activeTab: "overlay",
  pages: [],
  modalPageNum: null,
  pollTimer: null,
  // Interactive dual-box editor state
  refImgObj: null,
  paperQuad: null,      // 4x2 in original image coords [[x,y], ...] (TL, TR, BR, BL)
  writingBoxNorm: null, // [x0, y0, x1, y1] in upright paper [0, 1] coords
  canvasScale: 1,
  canvasPad: 18,
  regionDirty: false,
  dragTarget: null,     // { type: "quad", index } | { type: "box", handle } | { type: "box_move", startU, startV, origBox }
};

const $ = (id) => document.getElementById(id);

function showToast(msg, ms = 2800) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => t.classList.add("hidden"), ms);
}

function updateGenerateEnabled() {
  const hasStyle = Boolean(state.jobId);
  const hasText = Boolean($("textEditor").value.trim());
  $("generateBtn").disabled = !(hasStyle && hasText);
}

function updateCharCounter() {
  const n = $("textEditor").value.trim().length;
  $("charCounter").textContent = `${n} 字`;
  updateGenerateEnabled();
}

/* ==================== Homography Math (8x8 Gaussian Elimination) ==================== */
function solveLinear8(A, b) {
  const n = 8;
  const M = A.map((row, i) => row.concat([b[i]]));
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-10) return null;
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const div = M[col][col];
    for (let c = col; c <= n; c++) M[col][c] /= div;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col];
      for (let c = col; c <= n; c++) M[r][c] -= f * M[col][c];
    }
  }
  return M.map((row) => row[n]);
}

function computeHomography(srcPts, dstPts) {
  const A = [];
  const b = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = srcPts[i];
    const [u, v] = dstPts[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }
  const h = solveLinear8(A, b);
  if (!h) return null;
  return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];
}

function applyHomography(H, x, y) {
  const d = H[6] * x + H[7] * y + H[8];
  if (Math.abs(d) < 1e-8) return [x, y];
  return [(H[0] * x + H[1] * y + H[2]) / d, (H[3] * x + H[4] * y + H[5]) / d];
}

function getPaperTransforms() {
  if (!state.paperQuad || state.paperQuad.length !== 4) return null;
  const unit = [[0, 0], [1, 0], [1, 1], [0, 1]];
  const H_u2i = computeHomography(unit, state.paperQuad);
  const H_i2u = computeHomography(state.paperQuad, unit);
  if (!H_u2i || !H_i2u) return null;
  return { H_u2i, H_i2u };
}

function pointInPoly(pt, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    const intersect =
      yi > pt[1] !== yj > pt[1] &&
      pt[0] < ((xj - xi) * (pt[1] - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function setRegionDirty(dirty) {
  state.regionDirty = Boolean(dirty);
  const btn = $("reanalyzeBtn");
  if (!btn) return;
  if (state.regionDirty) {
    btn.textContent = "✅ 应用新框选（有未应用修改）";
    btn.classList.add("btn-dirty");
  } else {
    btn.textContent = "✅ 应用框选并重新分析";
    btn.classList.remove("btn-dirty");
  }
}

function computeQuadSkewDeg(quad) {
  if (!quad || quad.length !== 4) return 0;
  const radToDeg = 180 / Math.PI;
  const angTop = Math.atan2(quad[1][1] - quad[0][1], quad[1][0] - quad[0][0]) * radToDeg;
  const angBot = Math.atan2(quad[2][1] - quad[3][1], quad[2][0] - quad[3][0]) * radToDeg;
  const angLeft = Math.atan2(quad[3][0] - quad[0][0], quad[3][1] - quad[0][1]) * radToDeg;
  const angRight = Math.atan2(quad[2][0] - quad[1][0], quad[2][1] - quad[1][1]) * radToDeg;
  return Math.max(Math.abs(angTop - angBot), Math.abs(angLeft - angRight));
}

function updateQuadSkewWarning() {
  const el = $("quadSkewWarn");
  if (!el || !state.paperQuad) return;
  const skew = computeQuadSkewDeg(state.paperQuad);
  if (skew > 5.0) {
    el.textContent = `⚠️ 当前绿框对边夹角相差 ${skew.toFixed(1)}°，生成文字可能会越往下越倾斜。如原图本是平铺纸面，可点击下方「📐 拉直绿框」或「🖼️ 铺满整图（无透视）」。`;
    el.classList.remove("hidden");
  } else {
    el.classList.add("hidden");
  }
}

/* ==================== Interactive Region Canvas ==================== */
function initRegionStateFromStyle(style) {
  const rw = style.ref_width || 1000;
  const rh = style.ref_height || 1400;
  if (style.paper_quad && style.paper_quad.length === 4) {
    state.paperQuad = style.paper_quad.map((p) => [p[0], p[1]]);
  } else {
    state.paperQuad = [[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]];
  }
  if (style.writing_box_norm && style.writing_box_norm.length === 4) {
    state.writingBoxNorm = style.writing_box_norm.slice(0, 4);
  } else {
    state.writingBoxNorm = [0.08, 0.08, 0.92, 0.92];
  }
  $("preserveOutsideCheck").checked = style.preserve_outside_writing_box !== false;
  $("ruledModeSelect").value = style.ruled_mode || "auto";
  setRegionDirty(false);
}

function loadRefImageForCanvas(url) {
  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      state.refImgObj = img;
      drawRegionCanvas();
      resolve();
    };
    img.onerror = () => resolve();
    img.src = url;
  });
}

function getBoxCanvasHandles(H_u2i, sc, pad = state.canvasPad) {
  const [x0, y0, x1, y1] = state.writingBoxNorm;
  const xm = (x0 + x1) * 0.5;
  const ym = (y0 + y1) * 0.5;
  const defs = [
    { key: "tl", uv: [x0, y0], isCorner: true },
    { key: "tr", uv: [x1, y0], isCorner: true },
    { key: "br", uv: [x1, y1], isCorner: true },
    { key: "bl", uv: [x0, y1], isCorner: true },
    { key: "t", uv: [xm, y0], isCorner: false },
    { key: "r", uv: [x1, ym], isCorner: false },
    { key: "b", uv: [xm, y1], isCorner: false },
    { key: "l", uv: [x0, ym], isCorner: false },
  ];
  return defs.map((d) => {
    const p = applyHomography(H_u2i, d.uv[0], d.uv[1]);
    return { ...d, cx: p[0] * sc + pad, cy: p[1] * sc + pad };
  });
}

function drawRegionCanvas() {
  const canvas = $("regionCanvas");
  const img = state.refImgObj;
  if (!canvas || !img || !state.paperQuad || !state.writingBoxNorm) return;

  const PAD = state.canvasPad;
  const maxW = 540;
  const maxH = 440;
  const fitScale = Math.min(maxW / img.naturalWidth, maxH / img.naturalHeight, 1.5);
  const imgCssW = Math.max(120, Math.round(img.naturalWidth * fitScale));
  const imgCssH = Math.max(120, Math.round(img.naturalHeight * fitScale));
  const cssW = imgCssW + PAD * 2;
  const cssH = imgCssH + PAD * 2;
  const dpr = Math.max(2, Math.min(window.devicePixelRatio || 1, 3));
  const bw = Math.round(cssW * dpr);
  const bh = Math.round(cssH * dpr);
  if (canvas.width !== bw || canvas.height !== bh) {
    canvas.width = bw;
    canvas.height = bh;
  }
  canvas.style.width = `${cssW}px`;
  canvas.style.height = `${cssH}px`;
  const sc = imgCssW / img.naturalWidth;
  state.canvasScale = sc;
  state.canvasCssW = cssW;
  state.canvasCssH = cssH;

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.clearRect(0, 0, cssW, cssH);

  // Clean outer padding so edge corner handles are never clipped
  ctx.fillStyle = "#e2e8f0";
  ctx.fillRect(0, 0, cssW, cssH);
  ctx.drawImage(img, PAD, PAD, imgCssW, imgCssH);
  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 1;
  ctx.strokeRect(PAD - 0.5, PAD - 0.5, imgCssW + 1, imgCssH + 1);

  const qPts = state.paperQuad.map((p) => [p[0] * sc + PAD, p[1] * sc + PAD]);

  // Dim outside green paper quad (clipped strictly to image rect)
  ctx.save();
  ctx.beginPath();
  ctx.rect(PAD, PAD, imgCssW, imgCssH);
  ctx.moveTo(qPts[0][0], qPts[0][1]);
  ctx.lineTo(qPts[3][0], qPts[3][1]);
  ctx.lineTo(qPts[2][0], qPts[2][1]);
  ctx.lineTo(qPts[1][0], qPts[1][1]);
  ctx.closePath();
  ctx.fillStyle = "rgba(15, 23, 42, 0.42)";
  ctx.fill("evenodd");
  ctx.restore();

  // Draw blue writing box projected inside green quad
  const tf = getPaperTransforms();
  if (tf) {
    const [x0, y0, x1, y1] = state.writingBoxNorm;
    const bPts = [
      applyHomography(tf.H_u2i, x0, y0),
      applyHomography(tf.H_u2i, x1, y0),
      applyHomography(tf.H_u2i, x1, y1),
      applyHomography(tf.H_u2i, x0, y1),
    ].map((p) => [p[0] * sc + PAD, p[1] * sc + PAD]);

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(bPts[0][0], bPts[0][1]);
    for (let i = 1; i < 4; i++) ctx.lineTo(bPts[i][0], bPts[i][1]);
    ctx.closePath();
    ctx.fillStyle = "rgba(59, 130, 246, 0.08)";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = "#3b82f6";
    ctx.stroke();
    ctx.restore();

    const handles = getBoxCanvasHandles(tf.H_u2i, sc, PAD);
    for (const h of handles) {
      ctx.beginPath();
      ctx.arc(h.cx, h.cy, h.isCorner ? 6 : 5, 0, Math.PI * 2);
      ctx.fillStyle = h.isCorner ? "#3b82f6" : "#93c5fd";
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();
    }
  }

  // Draw green paper quad boundary & clearly labeled numbered corner handles on top
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(qPts[0][0], qPts[0][1]);
  for (let i = 1; i < 4; i++) ctx.lineTo(qPts[i][0], qPts[i][1]);
  ctx.closePath();
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = "#10b981";
  ctx.stroke();
  ctx.restore();

  ctx.save();
  ctx.font = "bold 10px system-ui, -apple-system, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (let i = 0; i < 4; i++) {
    ctx.beginPath();
    ctx.arc(qPts[i][0], qPts[i][1], 9, 0, Math.PI * 2);
    ctx.fillStyle = "#10b981";
    ctx.fill();
    ctx.lineWidth = 2.2;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(qPts[i][0], qPts[i][1], 10.2, 0, Math.PI * 2);
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(6, 78, 59, 0.55)";
    ctx.stroke();
    ctx.fillStyle = "#ffffff";
    ctx.fillText(String(i + 1), qPts[i][0], qPts[i][1] + 0.5);
  }
  ctx.restore();

  updateQuadSkewWarning();
}

function getCanvasPointerPos(ev) {
  const canvas = $("regionCanvas");
  const rect = canvas.getBoundingClientRect();
  const cssW = state.canvasCssW || rect.width;
  const cssH = state.canvasCssH || rect.height;
  return {
    cx: ((ev.clientX - rect.left) / rect.width) * cssW,
    cy: ((ev.clientY - rect.top) / rect.height) * cssH,
  };
}

function hitTestHandle(cx, cy) {
  if (!state.paperQuad || !state.writingBoxNorm) return null;
  const sc = state.canvasScale;
  const PAD = state.canvasPad;
  // 1. Green paper quad corners (highest priority)
  for (let i = 0; i < 4; i++) {
    const px = state.paperQuad[i][0] * sc + PAD;
    const py = state.paperQuad[i][1] * sc + PAD;
    if (Math.hypot(cx - px, cy - py) <= 18) {
      return { type: "quad", index: i };
    }
  }
  // 2. Blue writing box corner/edge handles
  const tf = getPaperTransforms();
  if (tf) {
    const handles = getBoxCanvasHandles(tf.H_u2i, sc, PAD);
    for (const h of handles) {
      if (Math.hypot(cx - h.cx, cy - h.cy) <= 13) {
        return { type: "box", handle: h.key };
      }
    }
    // 3. Inside blue box -> move entire box
    const [x0, y0, x1, y1] = state.writingBoxNorm;
    const bPts = [
      applyHomography(tf.H_u2i, x0, y0),
      applyHomography(tf.H_u2i, x1, y0),
      applyHomography(tf.H_u2i, x1, y1),
      applyHomography(tf.H_u2i, x0, y1),
    ].map((p) => [p[0] * sc + PAD, p[1] * sc + PAD]);
    if (pointInPoly([cx, cy], bPts)) {
      const [u, v] = applyHomography(tf.H_i2u, (cx - PAD) / sc, (cy - PAD) / sc);
      return { type: "box_move", startU: u, startV: v, origBox: state.writingBoxNorm.slice() };
    }
  }
  return null;
}

function bindRegionCanvasEvents() {
  const canvas = $("regionCanvas");
  if (!canvas) return;

  canvas.addEventListener("pointerdown", (ev) => {
    const { cx, cy } = getCanvasPointerPos(ev);
    const hit = hitTestHandle(cx, cy);
    if (!hit) return;
    state.dragTarget = hit;
    canvas.setPointerCapture(ev.pointerId);
    canvas.style.cursor = "grabbing";
  });

  canvas.addEventListener("pointermove", (ev) => {
    const { cx, cy } = getCanvasPointerPos(ev);
    const sc = state.canvasScale;
    if (!state.dragTarget) {
      const hit = hitTestHandle(cx, cy);
      if (!hit) canvas.style.cursor = "default";
      else if (hit.type === "box_move") canvas.style.cursor = "move";
      else canvas.style.cursor = "grab";
      return;
    }

    const img = state.refImgObj;
    const PAD = state.canvasPad;
    const ix = clamp((cx - PAD) / sc, 0, img.naturalWidth - 1);
    const iy = clamp((cy - PAD) / sc, 0, img.naturalHeight - 1);

    if (state.dragTarget.type === "quad") {
      state.paperQuad[state.dragTarget.index] = [ix, iy];
      setRegionDirty(true);
      drawRegionCanvas();
      return;
    }

    const tf = getPaperTransforms();
    if (!tf) return;
    const [uRaw, vRaw] = applyHomography(tf.H_i2u, ix, iy);
    const u = clamp(uRaw, 0.01, 0.99);
    const v = clamp(vRaw, 0.01, 0.99);
    const minSize = 0.12;

    if (state.dragTarget.type === "box_move") {
      const [ox0, oy0, ox1, oy1] = state.dragTarget.origBox;
      const bw = ox1 - ox0;
      const bh = oy1 - oy0;
      const du = u - state.dragTarget.startU;
      const dv = v - state.dragTarget.startV;
      const nx0 = clamp(ox0 + du, 0.01, 0.99 - bw);
      const ny0 = clamp(oy0 + dv, 0.01, 0.99 - bh);
      state.writingBoxNorm = [nx0, ny0, nx0 + bw, ny0 + bh];
      setRegionDirty(true);
      drawRegionCanvas();
      return;
    }

    let [x0, y0, x1, y1] = state.writingBoxNorm;
    const k = state.dragTarget.handle;
    if (k.includes("l")) x0 = clamp(u, 0.01, x1 - minSize);
    if (k.includes("r")) x1 = clamp(u, x0 + minSize, 0.99);
    if (k.includes("t")) y0 = clamp(v, 0.01, y1 - minSize);
    if (k.includes("b")) y1 = clamp(v, y0 + minSize, 0.99);
    state.writingBoxNorm = [x0, y0, x1, y1];
    setRegionDirty(true);
    drawRegionCanvas();
  });

  const endDrag = () => {
    state.dragTarget = null;
    canvas.style.cursor = "default";
  };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
}

/* ==================== Fonts & Style Controls ==================== */
async function loadFonts(selectedId = null) {
  try {
    const res = await fetch("/api/fonts");
    const data = await res.json();
    const sel = $("fontSelect");
    sel.innerHTML = "";
    for (const f of data.fonts || []) {
      const opt = document.createElement("option");
      opt.value = f.id;
      const covPct = Math.round((f.simplified_coverage || 0) * 100);
      opt.textContent = `${f.name} · 简中覆盖 ${covPct}%`;
      sel.appendChild(opt);
    }
    if (selectedId) sel.value = selectedId;
  } catch (err) {
    console.error("Failed to load fonts:", err);
  }
}

function applyStyleToControls(style) {
  $("inkColorInput").value = style.ink_color_hex || "#232226";
  $("inkColorLabel").textContent = style.ink_color_hex || "#232226";
  $("strokeScale").value = "1.0";
  $("strokeScaleVal").textContent = "1.00×";

  const fs = Math.round(style.font_size_px || 40);
  $("fontSizeInput").value = Math.min(80, Math.max(20, fs));
  $("fontSizeVal").textContent = `${$("fontSizeInput").value}px`;

  const ls = Math.round(style.line_spacing_px || 62);
  $("lineSpacingInput").value = Math.min(130, Math.max(28, ls));
  $("lineSpacingVal").textContent = `${$("lineSpacingInput").value}px`;

  $("slantInput").value = style.slant_deg || 0;
  $("slantVal").textContent = `${Number(style.slant_deg || 0).toFixed(1)}°`;

  $("messinessInput").value = style.messiness ?? 0.65;
  $("messinessVal").textContent = Number(style.messiness ?? 0.65).toFixed(2);

  const defaultLs = Math.round(((style.letter_spacing_ratio ?? -0.10) * (style.font_size_px || 34)) * 2) / 2;
  const clampedLs = Math.min(10, Math.max(-10, defaultLs));
  $("letterSpacingInput").value = clampedLs;
  $("letterSpacingVal").textContent = `${clampedLs.toFixed(1)}px`;

  $("opacityInput").value = style.ink_opacity ?? 0.88;
  $("opacityVal").textContent = Number(style.ink_opacity ?? 0.88).toFixed(2);

  $("keepBgCheck").checked = Boolean(style.has_background);
  $("keepBgCheck").disabled = !style.has_background;

  if (style.font_id) {
    $("fontSelect").value = style.font_id;
  }

  // Summary tags
  const tagsRow = $("styleTags");
  tagsRow.innerHTML = "";
  const colorTag = document.createElement("span");
  colorTag.className = "tag";
  colorTag.innerHTML = `<span class="swatch" style="background:${style.ink_color_hex}"></span>${(style.summary_tags || [])[0] || "墨色"}`;
  tagsRow.appendChild(colorTag);
  for (const text of (style.summary_tags || []).slice(1)) {
    const sp = document.createElement("span");
    sp.className = "tag";
    sp.textContent = text;
    tagsRow.appendChild(sp);
  }
  const fontTag = document.createElement("span");
  fontTag.className = "tag";
  fontTag.textContent = `匹配字体: ${style.font_name || "默认"}`;
  tagsRow.appendChild(fontTag);
}

async function loadGlyphBanks(selectedId = null) {
  const sel = $("glyphBankSelect");
  if (!sel) return;
  try {
    const res = await fetch("/api/glyph-banks");
    const data = await res.json();
    const banks = data.banks || [];
    sel.innerHTML = "";
    const noneOpt = document.createElement("option");
    noneOpt.value = "";
    noneOpt.textContent = "不使用（仅用开源手写字库）";
    sel.appendChild(noneOpt);
    for (const b of banks) {
      const opt = document.createElement("option");
      opt.value = b.bank_id;
      opt.textContent = `${b.name} · ${b.char_count} 字 / ${b.variant_count} 样本`;
      opt.dataset.previewUrl = b.preview_url || `/api/glyph-banks/${b.bank_id}/preview.png`;
      sel.appendChild(opt);
    }
    if (selectedId) sel.value = selectedId;
    updateGlyphBankPreviewUI();
  } catch (err) {
    console.error("Failed to load glyph banks:", err);
  }
}

function updateGlyphBankPreviewUI() {
  const sel = $("glyphBankSelect");
  const wrap = $("glyphBankPreviewWrap");
  const img = $("glyphBankPreviewImg");
  const delBtn = $("deleteGlyphBankBtn");
  if (!sel || !wrap || !img || !delBtn) return;
  const val = sel.value;
  if (!val) {
    wrap.classList.add("hidden");
    delBtn.classList.add("hidden");
    return;
  }
  const opt = sel.selectedOptions[0];
  img.src = (opt?.dataset?.previewUrl || `/api/glyph-banks/${val}/preview.png`) + `?v=${Date.now()}`;
  wrap.classList.remove("hidden");
  delBtn.classList.remove("hidden");
}

function collectOverrides() {
  return {
    font_id: $("fontSelect").value || undefined,
    glyph_bank_id: $("glyphBankSelect") ? $("glyphBankSelect").value || undefined : undefined,
    ink_color_hex: $("inkColorInput").value,
    stroke_scale: parseFloat($("strokeScale").value),
    font_size_px: parseFloat($("fontSizeInput").value),
    line_spacing_px: parseFloat($("lineSpacingInput").value),
    slant_deg: parseFloat($("slantInput").value),
    messiness: parseFloat($("messinessInput").value),
    letter_spacing: parseFloat($("letterSpacingInput").value),
    ink_opacity: parseFloat($("opacityInput").value),
    keep_background: $("keepBgCheck").checked,
    multi_page_variation: $("variationCheck").checked,
    auto_fit_pages: $("autoFitCheck") ? $("autoFitCheck").checked : true,
    snap_ruled_lines: Boolean(state.style && state.style.has_ruled_lines),
  };
}

function setActiveTab(tab) {
  state.activeTab = tab;
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tab);
  });
  const canvas = $("regionCanvas");
  const img = $("refPreviewImg");
  if (tab === "overlay") {
    canvas.classList.remove("hidden");
    img.classList.add("hidden");
    $("regionToolbar").classList.remove("hidden");
    drawRegionCanvas();
  } else {
    canvas.classList.add("hidden");
    img.classList.remove("hidden");
    $("regionToolbar").classList.add("hidden");
    const url = state.previewUrls[tab];
    if (url) img.src = url;
  }
}

function getActivePoolItem() {
  return state.pool.find((x) => x.paper_id === state.activePaperId) || state.pool[0] || null;
}

function renderPaperPool() {
  const list = $("paperPoolList");
  const badge = $("poolCountBadge");
  if (!list || !badge) return;
  const n = state.pool.length;
  badge.textContent =
    n > 1
      ? `已加载 ${n} 张底纸 · 多页生成时自动轮换（点击可单独框选每张纸）`
      : `已加载 1 张底纸 · 再上传多张即可在多页生成时自动轮换（最多 8 张）`;
  const dropTitle = $("refDropContent")?.querySelector(".drop-title");
  if (dropTitle && n > 0) {
    dropTitle.textContent = `已加载 ${n} 张参考图 · 继续点击或拖入即可追加底纸（最多 8 张）`;
  }
  list.innerHTML = "";
  for (const item of state.pool) {
    const card = document.createElement("div");
    card.className = "paper-thumb-card" + (item.paper_id === state.activePaperId ? " active" : "");
    card.title = item.is_primary ? "主风格与默认底纸" : `点击查看/调整 ${item.label} 的框选`;
    card.innerHTML = `
      <img src="${item.ref_preview_url}" alt="${item.label}" />
      <div class="paper-thumb-label">${item.label}</div>
      ${item.is_primary ? "" : `<button type="button" class="paper-thumb-remove" data-del-paper="${item.paper_id}" title="移除此底纸">×</button>`}
    `;
    card.addEventListener("click", (ev) => {
      if (ev.target && ev.target.dataset && ev.target.dataset.delPaper) return;
      selectPoolPaper(item.paper_id);
    });
    const delBtn = card.querySelector("[data-del-paper]");
    if (delBtn) {
      delBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        deletePoolPaper(item.paper_id);
      });
    }
    list.appendChild(card);
  }
}

async function selectPoolPaper(paperId) {
  if (!state.jobId || paperId === state.activePaperId) return;
  if (state.regionDirty) {
    await reanalyzeWithRegions(false, null);
  }
  const target = state.pool.find((x) => x.paper_id === paperId);
  if (!target) return;
  state.activePaperId = target.paper_id;
  state.previewUrls = {
    overlay: target.overlay_preview_url,
    clean: target.clean_paper_url,
    ref: target.ref_preview_url,
  };
  initRegionStateFromStyle(target.style);
  await loadRefImageForCanvas(target.ref_preview_url);
  setActiveTab(state.activeTab);
  renderPaperPool();
}

async function deletePoolPaper(paperId) {
  if (!state.jobId || paperId === "primary") return;
  try {
    const res = await fetch(`/api/jobs/${state.jobId}/papers/${paperId}`, { method: "DELETE" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "移除失败");
    state.pool = data.pool || [];
    if (state.activePaperId === paperId) {
      state.activePaperId = "primary";
      const primary = getActivePoolItem();
      if (primary) {
        state.style = primary.style;
        state.previewUrls = {
          overlay: primary.overlay_preview_url,
          clean: primary.clean_paper_url,
          ref: primary.ref_preview_url,
        };
        initRegionStateFromStyle(primary.style);
        await loadRefImageForCanvas(primary.ref_preview_url);
        setActiveTab(state.activeTab);
      }
    }
    renderPaperPool();
    showToast("已移除该底纸");
  } catch (err) {
    showToast(`移除失败: ${err.message}`, 4000);
  }
}

async function addPoolFiles(fileList) {
  const files = Array.from(fileList || []).filter(Boolean);
  if (!files.length || !state.jobId) return;
  $("styleLoading").classList.remove("hidden");
  const fd = new FormData();
  for (const f of files) fd.append("files", f);
  try {
    const res = await fetch(`/api/jobs/${state.jobId}/papers`, { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "添加底纸失败");
    state.pool = data.pool || [];
    renderPaperPool();
    const addedIds = data.added || [];
    if (addedIds.length > 0) {
      await selectPoolPaper(addedIds[addedIds.length - 1]);
    }
    showToast(`已添加 ${addedIds.length} 张底纸到轮换池（共 ${state.pool.length} 张）`);
  } catch (err) {
    showToast(`添加底纸失败: ${err.message}`, 4000);
  } finally {
    $("styleLoading").classList.add("hidden");
    if ($("addPoolInput")) $("addPoolInput").value = "";
  }
}

async function handleRefFiles(fileList, forceReplace = false) {
  const files = Array.from(fileList || []).filter(Boolean);
  if (!files.length) return;
  if (!forceReplace && state.jobId && state.pool.length > 0) {
    await addPoolFiles(files);
    if ($("refInput")) $("refInput").value = "";
    return;
  }
  const firstFile = files[0];
  const extraFiles = files.slice(1);
  $("styleLoading").classList.remove("hidden");
  $("styleResult").classList.add("hidden");

  const fd = new FormData();
  fd.append("file", firstFile);
  try {
    const res = await fetch("/api/analyze-style", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "分析失败");

    state.jobId = data.job_id;
    state.style = data.style;
    state.pool = data.pool || [];
    state.activePaperId = "primary";
    state.previewUrls = {
      overlay: data.overlay_preview_url,
      clean: data.clean_paper_url,
      ref: data.ref_preview_url,
    };
    await loadFonts(data.style.font_id);
    applyStyleToControls(data.style);
    initRegionStateFromStyle(data.style);
    await loadRefImageForCanvas(data.ref_preview_url);
    renderPaperPool();
    setActiveTab("overlay");
    $("styleResult").classList.remove("hidden");
    updateGenerateEnabled();

    if (extraFiles.length > 0) {
      const fdExtra = new FormData();
      for (const ef of extraFiles) fdExtra.append("files", ef);
      const rEx = await fetch(`/api/jobs/${state.jobId}/papers`, { method: "POST", body: fdExtra });
      const dEx = await rEx.json();
      if (rEx.ok && dEx.pool) {
        state.pool = dEx.pool;
        renderPaperPool();
      }
      showToast(`已加载 ${state.pool.length} 张参考图进入底纸轮换池！多页生成时将自动轮换`);
    } else {
      showToast("风格分析完成！继续点击上传区或「➕ 添加更多底纸」即可追加底纸");
    }
  } catch (err) {
    showToast(`分析失败: ${err.message}`, 4000);
  } finally {
    $("styleLoading").classList.add("hidden");
    if ($("refInput")) $("refInput").value = "";
    if ($("replacePrimaryInput")) $("replacePrimaryInput").value = "";
  }
}

async function handleRefFile(file) {
  if (!file) return;
  return handleRefFiles([file]);
}

async function reanalyzeWithRegions(reset = false, hasBackgroundOverride = null) {
  if (!state.jobId) return false;
  const btn = reset ? $("resetRegionBtn") : $("reanalyzeBtn");
  const origText = btn.textContent;
  btn.disabled = true;
  btn.textContent = "分析中...";
  try {
    const body = reset
      ? {
          paper_id: state.activePaperId,
          reset: true,
          ruled_mode: "auto",
          preserve_outside_writing_box: true,
        }
      : {
          paper_id: state.activePaperId,
          paper_quad: state.paperQuad,
          writing_box_norm: state.writingBoxNorm,
          has_background_override: hasBackgroundOverride,
          preserve_outside_writing_box: $("preserveOutsideCheck").checked,
          ruled_mode: $("ruledModeSelect").value,
          reset: false,
        };
    const res = await fetch(`/api/jobs/${state.jobId}/reanalyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "重新分析失败");

    if (data.pool) {
      state.pool = data.pool;
      renderPaperPool();
    }
    state.previewUrls = {
      overlay: data.overlay_preview_url,
      clean: data.clean_paper_url,
      ref: data.ref_preview_url,
    };
    if (state.activePaperId === "primary") {
      state.style = data.style;
      applyStyleToControls(data.style);
    }
    initRegionStateFromStyle(data.style);
    drawRegionCanvas();
    if (state.activeTab === "clean") $("refPreviewImg").src = data.clean_paper_url;
    setRegionDirty(false);
    showToast(reset ? "已重置当前底纸为自动框选" : "已按新框选重新分析！可切换「擦除后的干净底纸」预览效果");
    return true;
  } catch (err) {
    showToast(`重新分析失败: ${err.message}`, 4000);
    return false;
  } finally {
    btn.disabled = false;
    if (reset) {
      btn.textContent = origText;
    } else if (!state.regionDirty) {
      btn.textContent = "✅ 应用框选并重新分析";
    } else {
      btn.textContent = origText;
    }
  }
}

async function handlePdfFile(file) {
  if (!file) return;
  const st = $("pdfStatus");
  st.className = "inline-status";
  st.innerHTML = `<span class="spinner"></span> 正在解析 ${file.name}...`;
  st.classList.remove("hidden");

  const fd = new FormData();
  fd.append("file", file);
  try {
    const res = await fetch("/api/parse-pdf", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "PDF 解析失败");

    $("textEditor").value = data.text || "";
    updateCharCounter();
    $("pdfDropContent").querySelector(".drop-title").textContent = `已加载 PDF: ${file.name}`;

    if (data.warning) {
      st.className = "inline-status warn";
      st.textContent = data.warning;
    } else {
      st.className = "inline-status ok";
      st.textContent = `解析成功：共 ${data.source_pages} 页，提取 ${data.paragraph_count} 个段落、${data.char_count} 个字符`;
    }
  } catch (err) {
    st.className = "inline-status warn";
    st.textContent = `解析失败: ${err.message}`;
  }
}

function renderGallery(meta) {
  state.pages = meta.pages || [];
  $("resultSummary").textContent = `共生成 ${state.pages.length} 页手写图片，并已汇总为一个 PDF 文件`;
  $("downloadPdfBtn").href = meta.pdf_url;
  $("downloadZipBtn").href = meta.zip_url;

  const grid = $("galleryGrid");
  grid.innerHTML = "";
  for (const p of state.pages) {
    const card = document.createElement("div");
    card.className = "page-card";
    const sheetTag =
      state.pool.length > 1 && typeof p.paper_index === "number"
        ? ` · 底纸 ${p.paper_index + 1}`
        : "";
    card.innerHTML = `
      <img class="page-thumb" src="${p.url}" alt="第 ${p.page_num} 页" data-page="${p.page_num}" />
      <div class="page-card-footer">
        <strong>第 ${p.page_num} 页${sheetTag}</strong>
        <div class="page-actions">
          <button class="btn btn-outline btn-sm" data-edit="${p.page_num}">查看/编辑</button>
          <button class="btn btn-outline btn-sm" data-regen="${p.page_num}">重生成</button>
        </div>
      </div>
    `;
    grid.appendChild(card);
  }

  grid.querySelectorAll("[data-page], [data-edit]").forEach((el) => {
    el.addEventListener("click", () => {
      const pn = Number(el.dataset.page || el.dataset.edit);
      openPageModal(pn);
    });
  });

  grid.querySelectorAll("[data-regen]").forEach((el) => {
    el.addEventListener("click", () => {
      const pn = Number(el.dataset.regen);
      regeneratePage(pn, null, el);
    });
  });

  $("step3").classList.remove("hidden");
  $("step3").scrollIntoView({ behavior: "smooth", block: "start" });
}

function openPageModal(pageNum) {
  const p = state.pages.find((x) => Number(x.page_num) === Number(pageNum));
  if (!p) return;
  state.modalPageNum = p.page_num;
  $("modalTitle").textContent = `第 ${p.page_num} 页预览与编辑`;
  $("modalImg").src = p.url;
  $("modalText").value = p.text || "";
  $("pageModal").classList.remove("hidden");
}

function closePageModal() {
  $("pageModal").classList.add("hidden");
  state.modalPageNum = null;
}

async function regeneratePage(pageNum, customText = null, triggerBtn = null) {
  if (!state.jobId) return;
  if (triggerBtn) {
    triggerBtn.disabled = true;
    triggerBtn.textContent = "生成中...";
  }
  try {
    const body = { overrides: collectOverrides() };
    if (customText !== null) body.text = customText;
    const res = await fetch(`/api/jobs/${state.jobId}/regenerate/${pageNum}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "重新生成失败");

    const updated = data.page;
    const idx = state.pages.findIndex((x) => Number(x.page_num) === Number(pageNum));
    if (idx !== -1) state.pages[idx] = updated;

    $("downloadPdfBtn").href = data.pdf_url;
    $("downloadZipBtn").href = data.zip_url;
    const thumb = document.querySelector(`.page-thumb[data-page="${pageNum}"]`);
    if (thumb) thumb.src = updated.url;
    if (state.modalPageNum === pageNum) {
      $("modalImg").src = updated.url;
      $("modalText").value = updated.text;
    }
    showToast(`第 ${pageNum} 页已重新生成，汇总 PDF 已同步更新！`);
  } catch (err) {
    showToast(`重新生成失败: ${err.message}`, 4000);
  } finally {
    if (triggerBtn) {
      triggerBtn.disabled = false;
      triggerBtn.textContent = triggerBtn.id === "modalRegenBtn" ? "🔄 仅重新生成此页" : "重生成";
    }
  }
}

async function startGeneration() {
  if (!state.jobId || !$("textEditor").value.trim()) return;
  if (state.regionDirty) {
    $("progressWrap").classList.remove("hidden");
    $("progressBar").style.width = "4%";
    $("progressText").textContent = "检测到未应用的框选修改，正在自动重新分析...";
    const ok = await reanalyzeWithRegions(false, null);
    if (!ok) {
      $("generateBtn").disabled = false;
      return;
    }
  }
  $("generateBtn").disabled = true;
  $("progressWrap").classList.remove("hidden");
  $("progressBar").style.width = "8%";
  $("progressText").textContent = "正在提交任务...";

  try {
    const res = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        job_id: state.jobId,
        text: $("textEditor").value,
        overrides: collectOverrides(),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "启动生成失败");

    clearInterval(state.pollTimer);
    state.pollTimer = setInterval(async () => {
      try {
        const sr = await fetch(`/api/jobs/${state.jobId}/status`);
        const st = await sr.json();
        if (st.state === "running") {
          const pct = st.total > 0 ? Math.min(96, Math.round((st.current / st.total) * 90 + 5)) : 12;
          $("progressBar").style.width = `${pct}%`;
          $("progressText").textContent = st.message || "正在生成...";
        } else if (st.state === "done") {
          clearInterval(state.pollTimer);
          $("progressBar").style.width = "100%";
          $("progressText").textContent = st.message || "全部完成！";
          $("generateBtn").disabled = false;
          renderGallery(st.result);
          showToast("所有手写图片与汇总 PDF 生成完成！");
        } else if (st.state === "error") {
          clearInterval(state.pollTimer);
          $("progressText").textContent = st.message || "生成失败";
          $("generateBtn").disabled = false;
          showToast(st.message || "生成失败", 4500);
        }
      } catch (pollErr) {
        console.error(pollErr);
      }
    }, 650);
  } catch (err) {
    $("generateBtn").disabled = false;
    $("progressText").textContent = err.message;
    showToast(`生成失败: ${err.message}`, 4000);
  }
}

function wireDropzone(el, onFiles, multi = false) {
  ["dragenter", "dragover"].forEach((ev) =>
    el.addEventListener(ev, (e) => {
      e.preventDefault();
      el.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((ev) =>
    el.addEventListener(ev, (e) => {
      e.preventDefault();
      el.classList.remove("dragover");
    })
  );
  el.addEventListener("drop", (e) => {
    const files = e.dataTransfer?.files;
    if (!files || !files.length) return;
    if (multi) onFiles(files);
    else onFiles(files[0]);
  });
}

document.addEventListener("DOMContentLoaded", () => {
  loadFonts();
  loadGlyphBanks();
  updateCharCounter();
  bindRegionCanvasEvents();

  $("refInput").addEventListener("change", (e) => handleRefFiles(e.target.files, false));
  $("addPoolInput").addEventListener("change", (e) => addPoolFiles(e.target.files));
  if ($("replacePrimaryInput")) {
    $("replacePrimaryInput").addEventListener("change", (e) => handleRefFiles(e.target.files, true));
  }
  $("pdfInput").addEventListener("change", (e) => handlePdfFile(e.target.files?.[0]));
  wireDropzone($("refDropzone"), (files) => handleRefFiles(files, false), true);
  wireDropzone($("pdfDropzone"), handlePdfFile, false);

  $("textEditor").addEventListener("input", updateCharCounter);
  $("generateBtn").addEventListener("click", startGeneration);

  $("reanalyzeBtn").addEventListener("click", () => reanalyzeWithRegions(false, null));
  $("resetRegionBtn").addEventListener("click", () => reanalyzeWithRegions(true, null));
  $("preserveOutsideCheck").addEventListener("change", () => {
    if (state.jobId) setRegionDirty(true);
  });
  $("ruledModeSelect").addEventListener("change", () => {
    if (state.jobId) setRegionDirty(true);
  });
  $("straightenQuadBtn").addEventListener("click", () => {
    if (!state.paperQuad || !state.refImgObj) return;
    const W = state.refImgObj.naturalWidth;
    const H = state.refImgObj.naturalHeight;
    const q = state.paperQuad;
    const x0 = clamp(Math.min(q[0][0], q[3][0]), 0, W - 1);
    const x1 = clamp(Math.max(q[1][0], q[2][0]), 0, W - 1);
    const y0 = clamp(Math.min(q[0][1], q[1][1]), 0, H - 1);
    const y1 = clamp(Math.max(q[2][1], q[3][1]), 0, H - 1);
    if (x1 - x0 < 50 || y1 - y0 < 50) return;
    state.paperQuad = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
    drawRegionCanvas();
    reanalyzeWithRegions(false, null);
  });
  $("fullFrameBtn").addEventListener("click", () => {
    if (!state.refImgObj) return;
    const W = state.refImgObj.naturalWidth;
    const H = state.refImgObj.naturalHeight;
    state.paperQuad = [[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]];
    drawRegionCanvas();
    reanalyzeWithRegions(false, false);
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => setActiveTab(btn.dataset.tab));
  });

  // Live slider value labels
  $("inkColorInput").addEventListener("input", (e) => ($("inkColorLabel").textContent = e.target.value));
  $("strokeScale").addEventListener("input", (e) => ($("strokeScaleVal").textContent = `${Number(e.target.value).toFixed(2)}×`));
  $("fontSizeInput").addEventListener("input", (e) => ($("fontSizeVal").textContent = `${e.target.value}px`));
  $("lineSpacingInput").addEventListener("input", (e) => ($("lineSpacingVal").textContent = `${e.target.value}px`));
  $("slantInput").addEventListener("input", (e) => ($("slantVal").textContent = `${Number(e.target.value).toFixed(1)}°`));
  $("messinessInput").addEventListener("input", (e) => ($("messinessVal").textContent = Number(e.target.value).toFixed(2)));
  $("letterSpacingInput").addEventListener("input", (e) => ($("letterSpacingVal").textContent = `${Number(e.target.value).toFixed(1)}px`));
  $("opacityInput").addEventListener("input", (e) => ($("opacityVal").textContent = Number(e.target.value).toFixed(2)));

  // Custom font upload
  $("fontUploadInput").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await fetch("/api/fonts/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "字体上传失败");
      await loadFonts(data.font.id);
      showToast(`已导入自定义字体：${data.font.name}`);
    } catch (err) {
      showToast(`字体上传失败: ${err.message}`, 4000);
    }
  });

  // Personal glyph bank (fixed-grid sample card)
  if ($("glyphBankSelect")) {
    $("glyphBankSelect").addEventListener("change", updateGlyphBankPreviewUI);
  }
  if ($("glyphCardInput")) {
    $("glyphCardInput").addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const fd = new FormData();
      fd.append("file", file);
      fd.append("name", file.name.replace(/\.[^.]+$/, ""));
      showToast("正在识别样本卡定位点并提取个人字形...", 5000);
      try {
        const res = await fetch("/api/glyph-banks/upload", { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "样本卡识别失败");
        await loadGlyphBanks(data.bank.bank_id);
        const modeText = data.bank.used_fiducials ? "四角自动矫正成功" : "按平面图直接切分";
        showToast(`提取完成（${modeText}）：共 ${data.bank.char_count} 个字符 / ${data.bank.variant_count} 个样本！`, 4500);
      } catch (err) {
        showToast(`样本卡识别失败: ${err.message}`, 4500);
      } finally {
        e.target.value = "";
      }
    });
  }
  if ($("deleteGlyphBankBtn")) {
    $("deleteGlyphBankBtn").addEventListener("click", async () => {
      const id = $("glyphBankSelect")?.value;
      if (!id) return;
      try {
        const res = await fetch(`/api/glyph-banks/${id}`, { method: "DELETE" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "删除失败");
        await loadGlyphBanks("");
        showToast("已删除该个人字形库");
      } catch (err) {
        showToast(`删除失败: ${err.message}`, 4000);
      }
    });
  }

  // Modal events
  $("modalCloseBtn").addEventListener("click", closePageModal);
  $("modalCloseBg").addEventListener("click", closePageModal);
  $("modalRegenBtn").addEventListener("click", () => {
    if (state.modalPageNum !== null) {
      regeneratePage(state.modalPageNum, $("modalText").value, $("modalRegenBtn"));
    }
  });
});
