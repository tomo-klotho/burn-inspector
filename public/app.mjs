import {
  renderZeroFilterLevels,
  renderSineBandingCheck,
  samplePatchMedianRgb,
  computeBurnMetrics,
  runBilateralCpu,
} from './compute-core.mjs';
import {
  processEntireVideo,
  seekVideoToTime,
  waitForVideoMetadata,
} from './video-processor.mjs';
import {
  checkOllamaMolmoStatus,
  runMolmo3HybridGrounding,
  synthesizeMolmoHybridClean,
} from './molmo3-client.mjs';

const els = {
  fileUpload: document.getElementById('file-upload'),
  jpegWarning: document.getElementById('jpeg-warning'),
  dropzone: document.getElementById('dropzone'),
  emptyPrompt: document.getElementById('empty-prompt'),
  emptyTitle: document.getElementById('empty-title'),
  emptyHint: document.getElementById('empty-hint'),
  viewportFrame: document.getElementById('viewport-frame'),
  canvasStack: document.getElementById('canvas-stack'),
  canvasMain: document.getElementById('canvas-main'),
  canvasOrigOverlay: document.getElementById('canvas-orig-overlay'),
  splitDivider: document.getElementById('split-divider'),
  splitBadges: document.getElementById('split-badges'),
  afterModeBadge: document.getElementById('after-mode-badge'),
  probeMarker: document.getElementById('probe-marker'),
  chkInspectCleaned: document.getElementById('chk-inspect-cleaned'),
  chkSplitCompare: document.getElementById('chk-split-compare'),
  btnHoldOrig: document.getElementById('btn-hold-orig'),
  videoBar: document.getElementById('video-bar'),
  hiddenVideoDecoder: document.getElementById('hidden-video-decoder'),
  btnPrev10f: document.getElementById('btn-prev-10f'),
  btnPrev1f: document.getElementById('btn-prev-1f'),
  btnPlayPause: document.getElementById('btn-play-pause'),
  btnNext1f: document.getElementById('btn-next-1f'),
  btnNext10f: document.getElementById('btn-next-10f'),
  rngVideoFrame: document.getElementById('rng-video-frame'),
  videoFrameReadout: document.getElementById('video-frame-readout'),
  inpVideoFps: document.getElementById('inp-video-fps'),
  btnZoomFit: document.getElementById('btn-zoom-fit'),
  btnZoom100: document.getElementById('btn-zoom-100'),
  btnZoom200: document.getElementById('btn-zoom-200'),
  engineStatus: document.getElementById('engine-status'),
  refSwatch: document.getElementById('ref-swatch'),
  refRgbText: document.getElementById('ref-rgb-text'),
  refCoordText: document.getElementById('ref-coord-text'),
  rngLevelsGain: document.getElementById('rng-levels-gain'),
  outLevelsGain: document.getElementById('out-levels-gain'),
  btnAddSpot: document.getElementById('btn-add-spot'),
  spotList: document.getElementById('spot-list'),
  metricStripe: document.getElementById('metric-stripe'),
  metricChroma: document.getElementById('metric-chroma'),
  rngRadius: document.getElementById('rng-radius'),
  outRadius: document.getElementById('out-radius'),
  rngChromaSigma: document.getElementById('rng-chroma-sigma'),
  outChromaSigma: document.getElementById('out-chroma-sigma'),
  rngPasses: document.getElementById('rng-passes'),
  outPasses: document.getElementById('out-passes'),
  rngLumaSigma: document.getElementById('rng-luma-sigma'),
  outLumaSigma: document.getElementById('out-luma-sigma'),
  rngChromaBoost: document.getElementById('rng-chroma-boost'),
  outChromaBoost: document.getElementById('out-chroma-boost'),
  chkDither: document.getElementById('chk-dither'),
  chkFlattenBg: document.getElementById('chk-flatten-bg'),
  btnRerunClean: document.getElementById('btn-rerun-clean'),
  pillMolmoMask: document.getElementById('pill-molmo-mask'),
  btnCheckOllama: document.getElementById('btn-check-ollama'),
  ollamaDot: document.getElementById('ollama-dot'),
  ollamaStatusText: document.getElementById('ollama-status-text'),
  rngMolmoSigma: document.getElementById('rng-molmo-sigma'),
  outMolmoSigma: document.getElementById('out-molmo-sigma'),
  rngMolmoProtectRadius: document.getElementById('rng-molmo-protect-radius'),
  outMolmoProtectRadius: document.getElementById('out-molmo-protect-radius'),
  inpOllamaModel: document.getElementById('inp-ollama-model'),
  inpOllamaUrl: document.getElementById('inp-ollama-url'),
  chkMolmoBg: document.getElementById('chk-molmo-bg'),
  btnRunMolmo: document.getElementById('btn-run-molmo'),
  btnCancelMolmo: document.getElementById('btn-cancel-molmo'),
  btnResetMolmo: document.getElementById('btn-reset-molmo'),
  molmoProgressBox: document.getElementById('molmo-progress-box'),
  molmoProgressLabel: document.getElementById('molmo-progress-label'),
  molmoProgress: document.getElementById('molmo-progress'),
  molmoProgressStatus: document.getElementById('molmo-progress-status'),
  videoExportBlock: document.getElementById('video-export-block'),
  selVideoBitrate: document.getElementById('sel-video-bitrate'),
  btnExportVideo: document.getElementById('btn-export-video'),
  btnCancelVideo: document.getElementById('btn-cancel-video'),
  videoProgressBox: document.getElementById('video-progress-box'),
  videoProgressLabel: document.getElementById('video-progress-label'),
  videoProgressPct: document.getElementById('video-progress-pct'),
  videoProgress: document.getElementById('video-progress'),
  videoProgressStatus: document.getElementById('video-progress-status'),
  btnExportCleaned: document.getElementById('btn-export-cleaned'),
  btnExportEvidence: document.getElementById('btn-export-evidence'),
  btnExportView: document.getElementById('btn-export-view'),
  evidenceDialog: document.getElementById('evidence-dialog'),
  evidencePreviewImg: document.getElementById('evidence-preview-img'),
  btnDownloadDialogPng: document.getElementById('btn-download-dialog-png'),
};

const state = {
  mediaType: 'image', // 'image' | 'video'
  fileName: 'image',
  width: 0,
  height: 0,
  origRgba: null,
  baseGentleCleanedRgba: null,
  cleanedRgba: null,
  naturalBoostRgba: null,
  isolatedMapRgba: null,
  molmoMaskRgba: null,
  molmoStrongRgba: null,
  molmoGrounding: null,
  molmoAbort: null,
  molmoTuneTimer: 0,
  beforeMetrics: null,
  baseAfterMetrics: null,
  viewMode: 'levels',
  refRgb: [239, 189, 166],
  probeCoord: null,
  spots: [],
  zoomMode: 'fit',
  splitPct: 50,
  jobCounter: 0,
  interactiveJobId: 0,
  latestEvidenceBlobUrl: null,

  // Video-specific state
  videoEl: null,
  videoObjectUrl: null,
  videoSourceBlob: null,
  videoFps: 24,
  videoTotalFrames: 0,
  videoCurrentFrame: 0,
  videoPlaying: false,
  videoPlayRaf: 0,
  seekInFlight: false,
  queuedSeekFrame: null,
  holdingOriginal: false,
  liveComputeTimer: 0,
  videoBatchAbort: null,
  isBatchRunning: false,
};

// Offscreen frame grabber reused across scrubs
const grabCanvas = document.createElement('canvas');
const grabCtx = grabCanvas.getContext('2d', { willReadFrequently: true });

function syncRangeFallbackProgress(slider) {
  if (!CSS.supports('accent-color', 'auto')) {
    const min = Number(slider.min || 0);
    const max = Number(slider.max || 100);
    const val = Number(slider.value || 0);
    const pct = ((val - min) / Math.max(1e-6, max - min)) * 100;
    slider.style.setProperty('--progress', `${pct}%`);
  }
}

document.querySelectorAll('input[type="range"]').forEach((slider) => {
  slider.addEventListener('input', () => syncRangeFallbackProgress(slider));
  syncRangeFallbackProgress(slider);
});

// Set up WebGPU / CPU Worker with support for both interactive and batch-frame promises
const pendingBatchJobs = new Map();
let computeWorker = null;

try {
  computeWorker = new Worker(new URL('./compute-worker.mjs', import.meta.url), {
    type: 'module',
  });
  computeWorker.addEventListener('message', ({ data }) => {
    const batchWaiter = pendingBatchJobs.get(data.jobId);
    if (batchWaiter) {
      pendingBatchJobs.delete(data.jobId);
      if (data.error) {
        batchWaiter.reject(new Error(data.error));
      } else {
        batchWaiter.resolve({
          cleanedRgba: new Uint8ClampedArray(data.cleanedBuffer),
          backend: data.backend,
          elapsedMs: data.elapsedMs,
        });
      }
      return;
    }

    if (data.jobId !== state.interactiveJobId) return;
    if (data.error) {
      els.engineStatus.textContent = `エラー: ${data.error}`;
      return;
    }
    applyComputedBuffers(
      new Uint8ClampedArray(data.cleanedBuffer),
      new Uint8ClampedArray(data.naturalBoostBuffer),
      new Uint8ClampedArray(data.isolatedMapBuffer),
      data.beforeMetrics,
      data.afterMetrics,
      `${data.backend} (${data.elapsedMs} ms)`
    );
  });
} catch {
  computeWorker = null;
}

function cleanSingleFrameBatch(rgba, width, height, options) {
  const batchOpts = { ...options, cleanOnly: true };
  if (computeWorker) {
    const jobId = ++state.jobCounter;
    return new Promise((resolve, reject) => {
      pendingBatchJobs.set(jobId, { resolve, reject });
      computeWorker.postMessage(
        {
          jobId,
          rgbaBuffer: rgba.buffer,
          width,
          height,
          options: batchOpts,
        },
        [rgba.buffer]
      );
    }).then((r) => r.cleanedRgba);
  }
  const out = runBilateralCpu(rgba, width, height, batchOpts);
  return Promise.resolve(out.cleanedRgba);
}

function updateMetricsReadout(beforeMetrics, afterMetrics) {
  if (!beforeMetrics || !afterMetrics) return;
  const sBefore = beforeMetrics.stripeScore;
  const sAfter = afterMetrics.stripeScore;
  const dropPct = sBefore > 0.01 ? Math.round(((sBefore - sAfter) / sBefore) * 100) : 0;
  els.metricStripe.textContent = `${sBefore.toFixed(2)} → ${sAfter.toFixed(2)} (${dropPct >= 0 ? '-' : '+'}${Math.abs(dropPct)}%)`;
  els.metricChroma.textContent = `${beforeMetrics.chromaStd.toFixed(2)} → ${afterMetrics.chromaStd.toFixed(2)}`;
}

function applyComputedBuffers(cleaned, boost, map, beforeMetrics, afterMetrics, statusLabel) {
  state.baseGentleCleanedRgba = cleaned;
  state.naturalBoostRgba = boost;
  state.isolatedMapRgba = map;
  state.beforeMetrics = beforeMetrics;
  state.baseAfterMetrics = afterMetrics;

  if (state.molmoGrounding && state.molmoStrongRgba) {
    reapplyMolmoSynthesis();
  } else {
    state.cleanedRgba = cleaned;
    updateMetricsReadout(beforeMetrics, afterMetrics);
  }

  els.engineStatus.textContent = statusLabel;
  els.btnExportCleaned.disabled = false;
  els.btnExportEvidence.disabled = false;
  els.btnExportView.disabled = false;
  if (els.btnRunMolmo) els.btnRunMolmo.disabled = false;

  renderActiveView();
}

function getOptionsFromControls() {
  const chromaBoost = Number(els.rngChromaBoost.value);
  return {
    radius: Number(els.rngRadius.value),
    stride: 4,
    lumaSigma: Number(els.rngLumaSigma.value),
    chromaSigma: Number(els.rngChromaSigma.value),
    passes: Number(els.rngPasses.value),
    lumaBoost: Math.round(chromaBoost * 0.6),
    chromaBoost,
    dither: els.chkDither.checked,
    flattenBg: els.chkFlattenBg.checked,
    bgTolerance: 16,
  };
}

function triggerCompute() {
  if (!state.origRgba || state.isBatchRunning) return;
  const jobId = ++state.jobCounter;
  state.interactiveJobId = jobId;
  const options = getOptionsFromControls();
  els.engineStatus.textContent = '解析・クレンジング演算中…';

  if (computeWorker) {
    const copy = new Uint8ClampedArray(state.origRgba);
    computeWorker.postMessage(
      {
        jobId,
        rgbaBuffer: copy.buffer,
        width: state.width,
        height: state.height,
        options,
      },
      [copy.buffer]
    );
  } else {
    requestAnimationFrame(() => {
      const t0 = performance.now();
      const out = runBilateralCpu(state.origRgba, state.width, state.height, options);
      const ms = Math.round(performance.now() - t0);
      applyComputedBuffers(
        out.cleanedRgba,
        out.naturalBoostRgba,
        out.isolatedMapRgba,
        out.beforeMetrics,
        out.afterMetrics,
        `CPU Main (${ms} ms)`
      );
    });
  }
}

function setRefPoint(x, y, customLabel = null) {
  if (!state.origRgba) return;
  const cx = Math.max(0, Math.min(state.width - 1, Math.round(x)));
  const cy = Math.max(0, Math.min(state.height - 1, Math.round(y)));
  const rgb = samplePatchMedianRgb(state.origRgba, state.width, state.height, cx, cy, 10);

  state.refRgb = rgb;
  state.probeCoord = { x: cx, y: cy };

  els.refSwatch.style.setProperty('--swatch-rgb', `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`);
  els.refRgbText.textContent = `RGB(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
  els.refCoordText.textContent = customLabel
    ? `${customLabel} — 座標 (${cx}, ${cy})`
    : `座標 (${cx}, ${cy}) 周辺中央値`;

  updateProbeMarkerPosition();
  if (state.viewMode === 'levels') {
    renderActiveView();
  }
}

function updateProbeMarkerPosition() {
  if (!state.probeCoord || !state.width) {
    els.probeMarker.hidden = true;
    return;
  }
  els.probeMarker.hidden = false;
  els.probeMarker.style.left = `${(state.probeCoord.x / state.width) * 100}%`;
  els.probeMarker.style.top = `${(state.probeCoord.y / state.height) * 100}%`;
}

function findTonePresetPoint(kind) {
  if (!state.origRgba) return null;
  const { origRgba: d, width: w, height: h } = state;

  if (kind === 'bg') {
    return { x: 16, y: 16, label: 'グレー背景' };
  }

  const step = Math.max(4, Math.floor(Math.min(w, h) / 120));
  let best = null;
  let bestScore = -1e9;

  for (let y = step * 2; y < h - step * 2; y += step) {
    for (let x = step * 2; x < w - step * 2; x += step) {
      const o = (y * w + x) * 4;
      const r = d[o], g = d[o + 1], b = d[o + 2];
      const o2 = ((y + 4) * w + (x + 4)) * 4;
      const diff = Math.abs(r - d[o2]) + Math.abs(g - d[o2 + 1]) + Math.abs(b - d[o2 + 2]);
      if (diff > 10) continue;

      let score = -1e9;
      if (kind === 'skin' && r > 210 && g > 160 && r - b > 35 && r - g > 20) {
        score = 300 - diff * 5 - Math.abs(x - w * 0.22) * 0.05;
      } else if (kind === 'white' && r > 212 && g > 208 && b > 208 && Math.max(r, g, b) - Math.min(r, g, b) < 22) {
        score = r + g + b - diff * 6;
      } else if (kind === 'dark' && Math.max(r, g, b) < 88 && Math.max(r, g, b) > 18) {
        score = 180 - diff * 6;
      }

      if (score > bestScore) {
        bestScore = score;
        best = { x, y };
      }
    }
  }
  const labels = { skin: '肌トーン', white: '白シャツ', dark: '黒髪・濃色' };
  return best ? { ...best, label: labels[kind] } : { x: w >> 1, y: h >> 1, label: labels[kind] };
}

function seedInitialSpots() {
  state.spots = [];
  const candidates = [
    { kind: 'skin', title: '肌（顔・脚）' },
    { kind: 'white', title: '白シャツ・明部' },
    { kind: 'dark', title: '髪・濃色部' },
  ];

  for (const c of candidates) {
    const pt = findTonePresetPoint(c.kind);
    if (pt) {
      const rgb = samplePatchMedianRgb(state.origRgba, state.width, state.height, pt.x, pt.y, 10);
      state.spots.push({
        label: c.title,
        x: pt.x,
        y: pt.y,
        rgb,
        gain: Number(els.rngLevelsGain.value),
      });
    }
  }
  renderSpotList();
}

function renderSpotList() {
  els.spotList.innerHTML = '';
  state.spots.forEach((spot, idx) => {
    const li = document.createElement('li');
    li.className = 'spot-item';

    const jumpBtn = document.createElement('button');
    jumpBtn.type = 'button';
    jumpBtn.className = 'spot-jump';
    jumpBtn.textContent = `${idx + 1}. ${spot.label} (${spot.x}, ${spot.y}) — x${spot.gain}`;
    jumpBtn.addEventListener('click', () => {
      els.rngLevelsGain.value = String(spot.gain);
      syncLabels();
      setRefPoint(spot.x, spot.y, spot.label);
    });

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'spot-del';
    delBtn.setAttribute('aria-label', `${spot.label} を削除`);
    delBtn.textContent = '✕';
    delBtn.addEventListener('click', () => {
      state.spots.splice(idx, 1);
      renderSpotList();
    });

    li.append(jumpBtn, delBtn);
    els.spotList.appendChild(li);
  });
  els.btnAddSpot.disabled = !state.origRgba || state.spots.length >= 4;
}

function applyCanvasDisplaySize() {
  if (!state.width || !state.height) return;
  let dispW = state.width;
  let dispH = state.height;

  if (state.zoomMode === 'fit') {
    const availW = Math.max(320, els.dropzone.clientWidth - 36);
    const availH = Math.max(300, els.dropzone.clientHeight - 36);
    const scale = Math.min(1.0, availW / state.width, availH / state.height);
    dispW = Math.round(state.width * scale);
    dispH = Math.round(state.height * scale);
  } else {
    dispW = Math.round(state.width * state.zoomMode);
    dispH = Math.round(state.height * state.zoomMode);
  }

  els.canvasMain.style.width = `${dispW}px`;
  els.canvasMain.style.height = `${dispH}px`;
  els.canvasOrigOverlay.style.width = `${dispW}px`;
  els.canvasOrigOverlay.style.height = `${dispH}px`;
}

function updateOrigOverlayCanvas() {
  if (!state.origRgba) return;
  const { width: w, height: h } = state;
  if (els.canvasOrigOverlay.width !== w || els.canvasOrigOverlay.height !== h) {
    els.canvasOrigOverlay.width = w;
    els.canvasOrigOverlay.height = h;
  }
  els.canvasOrigOverlay.getContext('2d').putImageData(new ImageData(state.origRgba, w, h), 0, 0);
}

function renderActiveView() {
  if (!state.origRgba) return;
  const { width: w, height: h } = state;

  if (els.canvasMain.width !== w || els.canvasMain.height !== h) {
    els.canvasMain.width = w;
    els.canvasMain.height = h;
    updateOrigOverlayCanvas();
    applyCanvasDisplaySize();
  }

  const useCleanedSource = els.chkInspectCleaned.checked && state.cleanedRgba;
  const activeSource = useCleanedSource ? state.cleanedRgba : state.origRgba;
  const gain = Number(els.rngLevelsGain.value);

  const modeBadgeLabels = {
    levels: useCleanedSource ? '除去後 RGB拡大' : '元 RGBレベル拡大',
    boost: useCleanedSource ? '除去後 色滲み強調' : '色滲み強調',
    map: 'グレー正規化マップ',
    sine: 'サイン波検査',
    cleaned: state.molmoGrounding ? 'Molmo 3 ディープ除去後' : '除去後 (After)',
    'molmo-mask': 'AIマスク（桃:強除去 / 緑:保護）',
  };
  if (els.afterModeBadge) {
    els.afterModeBadge.textContent = modeBadgeLabels[state.viewMode] || '処理後';
  }

  let pixels = state.origRgba;
  if (!state.holdingOriginal) {
    if (state.viewMode === 'levels') {
      pixels = renderZeroFilterLevels(activeSource, w, h, state.refRgb, gain);
    } else if (state.viewMode === 'boost') {
      if (useCleanedSource && state.cleanedRgba) {
        pixels = renderZeroFilterLevels(state.cleanedRgba, w, h, state.refRgb, gain);
      } else if (state.naturalBoostRgba) {
        pixels = state.naturalBoostRgba;
      }
    } else if (state.viewMode === 'map') {
      pixels = state.isolatedMapRgba || state.origRgba;
    } else if (state.viewMode === 'sine') {
      pixels = renderSineBandingCheck(activeSource, w, h, 10);
    } else if (state.viewMode === 'cleaned') {
      pixels = state.cleanedRgba || state.origRgba;
    } else if (state.viewMode === 'molmo-mask') {
      pixels = state.molmoMaskRgba || state.origRgba;
    }
  }

  els.canvasMain.getContext('2d').putImageData(new ImageData(pixels, w, h), 0, 0);

  const showSplit = els.chkSplitCompare.checked && !state.holdingOriginal;
  els.canvasOrigOverlay.hidden = !showSplit;
  els.splitDivider.hidden = !showSplit;
  if (els.splitBadges) {
    els.splitBadges.hidden = !showSplit;
  }
}

function stopVideoPlayback() {
  if (state.videoPlayRaf) {
    cancelAnimationFrame(state.videoPlayRaf);
    state.videoPlayRaf = 0;
  }
  if (state.videoEl && !state.videoEl.paused) {
    state.videoEl.pause();
  }
  state.videoPlaying = false;
  els.btnPlayPause.textContent = '▶ 再生';
}

function cleanupPreviousVideo() {
  stopVideoPlayback();
  state.seekInFlight = false;
  state.queuedSeekFrame = null;
  if (state.videoEl) {
    state.videoEl.removeAttribute('src');
    state.videoEl.load();
    state.videoEl = null;
  }
  if (state.videoObjectUrl) {
    URL.revokeObjectURL(state.videoObjectUrl);
    state.videoObjectUrl = null;
  }
  state.videoSourceBlob = null;
}

function captureCurrentVideoFrame({ runClean = true } = {}) {
  const vid = state.videoEl;
  if (!vid || !vid.videoWidth) return;

  const w = vid.videoWidth;
  const h = vid.videoHeight;
  if (grabCanvas.width !== w || grabCanvas.height !== h) {
    grabCanvas.width = w;
    grabCanvas.height = h;
  }
  grabCtx.drawImage(vid, 0, 0, w, h);
  const imgData = grabCtx.getImageData(0, 0, w, h);

  state.width = w;
  state.height = h;
  state.origRgba = new Uint8ClampedArray(imgData.data);
  if (runClean) {
    clearMolmoState(false);
    state.baseGentleCleanedRgba = null;
    state.cleanedRgba = null;
    state.naturalBoostRgba = null;
    state.isolatedMapRgba = null;
  }

  updateOrigOverlayCanvas();
  renderActiveView();
  if (runClean) {
    triggerCompute();
  }
}

function updateVideoScrubberReadout(overrideFrameIdx = null) {
  if (!state.videoEl) return;
  const dur = Number.isFinite(state.videoEl.duration) ? state.videoEl.duration : 0;
  const fps = state.videoFps;
  state.videoTotalFrames = Math.max(1, Math.round(dur * fps));
  const maxIdx = Math.max(0, state.videoTotalFrames - 1);
  const curIdx =
    overrideFrameIdx !== null
      ? Math.max(0, Math.min(maxIdx, Math.round(overrideFrameIdx)))
      : Math.max(0, Math.min(maxIdx, Math.round(state.videoEl.currentTime * fps)));
  state.videoCurrentFrame = curIdx;

  els.rngVideoFrame.max = String(maxIdx);
  els.rngVideoFrame.value = String(curIdx);
  const dispSec = overrideFrameIdx !== null ? Math.min(dur, curIdx / fps) : state.videoEl.currentTime;
  const timeStr = `${dispSec.toFixed(2)}s / ${dur.toFixed(2)}s`;
  const labelText = `Frame ${curIdx} / ${maxIdx} (${timeStr})`;
  els.videoFrameReadout.textContent = labelText;
  els.rngVideoFrame.setAttribute('aria-valuetext', labelText);
  syncRangeFallbackProgress(els.rngVideoFrame);
}

async function seekToVideoFrame(frameIndex) {
  if (!state.videoEl || state.isBatchRunning) return;
  stopVideoPlayback();
  const maxIdx = Math.max(0, state.videoTotalFrames - 1);
  const targetIdx = Math.max(0, Math.min(maxIdx, Math.round(frameIndex)));
  state.queuedSeekFrame = targetIdx;
  updateVideoScrubberReadout(targetIdx);

  if (state.seekInFlight) return;
  state.seekInFlight = true;
  try {
    while (state.queuedSeekFrame !== null && state.videoEl && !state.isBatchRunning) {
      const nextIdx = state.queuedSeekFrame;
      state.queuedSeekFrame = null;
      const targetSec = (nextIdx + 0.35) / state.videoFps;
      await seekVideoToTime(state.videoEl, targetSec);
      state.videoCurrentFrame = nextIdx;
      updateVideoScrubberReadout(nextIdx);
      captureCurrentVideoFrame({ runClean: true });
    }
  } catch (err) {
    els.engineStatus.textContent = `シークエラー: ${err.message}`;
  } finally {
    state.seekInFlight = false;
  }
}

function inferVideoMime(nameHint, existingMime) {
  if (existingMime && existingMime.startsWith('video/')) return existingMime;
  const ext = (nameHint.match(/\.([^.]+)$/)?.[1] || '').toLowerCase();
  if (ext === 'webm') return 'video/webm';
  if (ext === 'mov') return 'video/quicktime';
  if (ext === 'mkv') return 'video/x-matroska';
  if (ext === 'avi') return 'video/x-msvideo';
  return 'video/mp4';
}

async function tryNormalizeVideoForBrowser(fileOrBlob) {
  try {
    if (window.electronBridge?.normalizeVideo) {
      const buf = await fileOrBlob.arrayBuffer();
      const normBytes = await window.electronBridge.normalizeVideo(new Uint8Array(buf));
      if (normBytes && normBytes.byteLength > 0) {
        return new Blob([normBytes], { type: 'video/mp4' });
      }
      return null;
    }
    const resp = await fetch('/api/normalize-video', {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: fileOrBlob,
    });
    if (resp.status === 200) {
      const ab = await resp.arrayBuffer();
      if (ab.byteLength > 0) return new Blob([ab], { type: 'video/mp4' });
    }
  } catch {
    // Normalization unavailable
  }
  return null;
}

async function tryProbeNativeFps(fileOrBlob) {
  try {
    if (window.electronBridge?.probeVideoFps) {
      const buf = await fileOrBlob.arrayBuffer();
      const fps = await window.electronBridge.probeVideoFps(new Uint8Array(buf));
      if (fps && fps >= 1 && fps <= 120) return fps;
    } else {
      const resp = await fetch('/api/probe-fps', {
        method: 'POST',
        headers: { 'Content-Type': 'application/octet-stream' },
        body: fileOrBlob,
      });
      if (resp.ok) {
        const json = await resp.json();
        if (json.fps && json.fps >= 1 && json.fps <= 120) return json.fps;
      }
    }
  } catch {
    // Fallback to default 24 fps silently
  }
  return null;
}

function selectViewModeTab(modeValue) {
  state.viewMode = modeValue;
  const radio = document.querySelector(`input[name="view-mode"][value="${modeValue}"]`);
  if (radio) radio.checked = true;
}

async function loadVideoSource(blob, nameHint = 'video.mp4') {
  cleanupPreviousVideo();
  els.jpegWarning.hidden = true;
  els.viewportFrame.hidden = true;
  els.emptyPrompt.hidden = false;
  if (els.emptyTitle) els.emptyTitle.textContent = `動画を読み込み中: ${nameHint}`;
  if (els.emptyHint) els.emptyHint.textContent = '先頭フレームをデコードしてシークバーを準備しています…';
  els.engineStatus.textContent = '動画デコード中…';

  const mime = inferVideoMime(nameHint, blob.type);
  const typedBlob = blob.type === mime ? blob : new Blob([blob], { type: mime });
  let objectUrl = URL.createObjectURL(typedBlob);

  const vid = els.hiddenVideoDecoder || document.createElement('video');
  vid.muted = true;
  vid.playsInline = true;
  vid.preload = 'auto';
  vid.src = objectUrl;
  vid.load();

  try {
    await waitForVideoMetadata(vid);
  } catch (nativeErr) {
    if (els.emptyTitle) {
      els.emptyTitle.textContent = 'ブラウザ非対応コーデックのため互換MP4へ自動変換中…';
    }
    els.engineStatus.textContent = 'FFmpegでプレビュー用に変換中…';
    const normalizedBlob = await tryNormalizeVideoForBrowser(blob);
    if (!normalizedBlob) {
      URL.revokeObjectURL(objectUrl);
      throw nativeErr;
    }
    URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(normalizedBlob);
    vid.src = objectUrl;
    vid.load();
    await waitForVideoMetadata(vid);
  }

  state.mediaType = 'video';
  state.fileName = nameHint.replace(/\.[^.]+$/, '') || 'video';
  state.videoEl = vid;
  state.videoObjectUrl = objectUrl;
  state.videoSourceBlob = blob;
  state.videoFps = Number(els.inpVideoFps.value) || 24;

  // Default to 1:1 Cleaned Before/After Split view so user immediately sees the video frame & removal effect
  selectViewModeTab('cleaned');
  els.chkSplitCompare.checked = true;

  await seekVideoToTime(vid, 0.001);

  els.emptyPrompt.hidden = true;
  els.viewportFrame.hidden = false;
  els.videoBar.hidden = false;
  els.videoExportBlock.hidden = false;
  els.btnExportCleaned.textContent = '現在フレームのクリーン画像を保存 (PNG)';
  els.canvasMain.width = 0;

  updateVideoScrubberReadout(0);
  captureCurrentVideoFrame({ runClean: false });

  const skinPt = findTonePresetPoint('skin');
  if (skinPt) {
    setRefPoint(skinPt.x, skinPt.y, skinPt.label);
  } else {
    setRefPoint(state.width >> 1, state.height >> 1);
  }
  seedInitialSpots();
  triggerCompute();

  // Probe exact container FPS asynchronously without delaying preview
  const activeVideoRef = vid;
  tryProbeNativeFps(blob).then((detectedFps) => {
    if (detectedFps && state.videoEl === activeVideoRef) {
      state.videoFps = Number(detectedFps.toFixed(3));
      els.inpVideoFps.value = String(state.videoFps);
      updateVideoScrubberReadout();
    }
  });
}

async function loadImageSource(blobOrUrl, nameHint = 'image.png', mimeHint = '') {
  cleanupPreviousVideo();
  state.mediaType = 'image';
  els.videoBar.hidden = true;
  els.videoExportBlock.hidden = true;
  els.btnExportCleaned.textContent = 'クリーンアップ済み画像を保存 (PNG)';

  const isJpeg =
    /\.jpe?g$/i.test(nameHint) || mimeHint === 'image/jpeg' || mimeHint === 'image/webp';
  els.jpegWarning.hidden = !isJpeg;

  const img = new Image();
  let objectUrl = null;
  if (typeof blobOrUrl === 'string') {
    img.src = blobOrUrl;
  } else {
    objectUrl = URL.createObjectURL(blobOrUrl);
    img.src = objectUrl;
  }

  await img.decode();
  if (objectUrl) URL.revokeObjectURL(objectUrl);

  const w = img.naturalWidth;
  const h = img.naturalHeight;
  grabCanvas.width = w;
  grabCanvas.height = h;
  grabCtx.drawImage(img, 0, 0);
  const imgData = grabCtx.getImageData(0, 0, w, h);

  state.fileName = nameHint.replace(/\.[^.]+$/, '') || 'image';
  state.width = w;
  state.height = h;
  clearMolmoState(false);
  state.origRgba = new Uint8ClampedArray(imgData.data);
  state.baseGentleCleanedRgba = null;
  state.cleanedRgba = null;
  state.naturalBoostRgba = null;
  state.isolatedMapRgba = null;

  els.emptyPrompt.hidden = true;
  els.viewportFrame.hidden = false;
  els.canvasMain.width = 0;

  const skinPt = findTonePresetPoint('skin');
  if (skinPt) {
    setRefPoint(skinPt.x, skinPt.y, skinPt.label);
  } else {
    setRefPoint(w >> 1, h >> 1);
  }
  seedInitialSpots();
  renderActiveView();
  triggerCompute();
}

function handleIncomingFile(file, nameFallback = 'media') {
  if (!file) return;
  const name = file.name || nameFallback;
  const mime = file.type || '';
  const isVideo =
    mime.startsWith('video/') || /\.(mp4|webm|mov|m4v|mkv|avi)$/i.test(name);
  if (isVideo) {
    loadVideoSource(file, name).catch((err) => {
      els.viewportFrame.hidden = true;
      els.emptyPrompt.hidden = false;
      if (els.emptyTitle) els.emptyTitle.textContent = `動画読込エラー: ${err.message}`;
      if (els.emptyHint) els.emptyHint.textContent = 'MP4 (H.264) または WebM / MOV ファイルをお試しください。';
      els.engineStatus.textContent = `動画読込エラー: ${err.message}`;
    });
  } else {
    loadImageSource(file, name, mime).catch((err) => {
      els.engineStatus.textContent = `画像読込エラー: ${err.message}`;
    });
  }
}

async function tryRemuxOriginalAudio(cleanedVideoBlob, origVideoBlob) {
  if (!origVideoBlob) return cleanedVideoBlob;
  try {
    const cleanBuf = new Uint8Array(await cleanedVideoBlob.arrayBuffer());
    const origBuf = new Uint8Array(await origVideoBlob.arrayBuffer());

    if (window.electronBridge?.remuxVideoAudio) {
      const remuxedBytes = await window.electronBridge.remuxVideoAudio(cleanBuf, origBuf);
      if (remuxedBytes && remuxedBytes.byteLength > 0) {
        return new Blob([remuxedBytes], { type: 'video/mp4' });
      }
      return cleanedVideoBlob;
    }

    // Pack [4-byte uint32BE cleanLen][cleanBytes][origBytes] for local server.mjs
    const packed = new Uint8Array(4 + cleanBuf.byteLength + origBuf.byteLength);
    const dv = new DataView(packed.buffer);
    dv.setUint32(0, cleanBuf.byteLength, false);
    packed.set(cleanBuf, 4);
    packed.set(origBuf, 4 + cleanBuf.byteLength);

    const resp = await fetch('/api/remux-audio', {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: packed,
    });
    if (resp.status === 200) {
      const ab = await resp.arrayBuffer();
      if (ab.byteLength > 0) return new Blob([ab], { type: 'video/mp4' });
    }
  } catch {
    // Pure browser / no ffmpeg -> keep clean WebCodecs MP4 as-is
  }
  return cleanedVideoBlob;
}

async function runFullVideoExport() {
  if (!state.videoObjectUrl || state.isBatchRunning) return;
  stopVideoPlayback();

  const abortCtrl = new AbortController();
  state.videoBatchAbort = abortCtrl;
  state.isBatchRunning = true;

  els.btnExportVideo.disabled = true;
  els.btnCancelVideo.hidden = false;
  els.videoProgressBox.hidden = false;
  els.videoProgress.removeAttribute('value'); // Indeterminate while initializing encoder
  els.videoProgressLabel.textContent = 'エンコーダ初期化中…';
  els.videoProgressPct.textContent = '';
  els.videoProgressStatus.textContent = '';

  const options = getOptionsFromControls();
  const bitrate = Number(els.selVideoBitrate.value) || 35_000_000;
  const fps = Math.max(1, Math.min(120, Number(els.inpVideoFps.value) || state.videoFps || 24));
  state.videoFps = fps;

  let encodeMode = 'bitrate';
  let encodeRestarted = false;
  try {
    let mp4Blob = await processEntireVideo({
      videoUrl: state.videoObjectUrl,
      fps,
      bitrate,
      signal: abortCtrl.signal,
      onEncodeMode: ({ mode }) => {
        if (mode === 'quantizer' && encodeMode === 'bitrate' && els.videoProgress.value > 0) encodeRestarted = true;
        encodeMode = mode;
      },
      cleanFrameFn: (frameRgba, w, h) => cleanSingleFrameBatch(frameRgba, w, h, options),
      onProgress: ({ doneFrames, totalFrames, elapsedSec, etaSec, previewRgba, origRgba, width, height }) => {
        const pct = Math.round((doneFrames / totalFrames) * 100);
        els.videoProgress.max = totalFrames;
        els.videoProgress.value = doneFrames;
        els.videoProgressLabel.textContent = `フレーム除去中 (${doneFrames} / ${totalFrames})`;
        els.videoProgressPct.textContent = `${pct}%`;

        const speedFps = (doneFrames / Math.max(0.05, elapsedSec)).toFixed(1);
        const etaStr = etaSec !== null ? `残り約 ${Math.ceil(etaSec)}秒` : '計算中…';
        const modeNote = encodeRestarted
          ? 'ビットレート指定が効かない環境のため画質固定方式でやり直し中 • '
          : '';
        els.videoProgressStatus.textContent = `${modeNote}${speedFps} fps 処理中 • ${etaStr}`;
        els.engineStatus.textContent = `動画一括除去 ${doneFrames}/${totalFrames}`;

        // Live preview every 2nd frame so user can watch progress smoothly
        if (doneFrames === 1 || doneFrames === totalFrames || doneFrames % 2 === 0) {
          state.width = width;
          state.height = height;
          state.origRgba = new Uint8ClampedArray(origRgba);
          state.cleanedRgba = previewRgba;
          updateOrigOverlayCanvas();
          renderActiveView();
        }
      },
    });

    els.videoProgressLabel.textContent = '音声トラック確認・コンテナ仕上げ中…';
    mp4Blob = await tryRemuxOriginalAudio(mp4Blob, state.videoSourceBlob);

    downloadBlob(mp4Blob, `${state.fileName}_cleaned.mp4`);
    const estDurationSec = state.videoEl?.duration || (state.videoTotalFrames > 0 ? state.videoTotalFrames / fps : 0);
    const actualMbps = estDurationSec > 0 ? ((mp4Blob.size * 8) / estDurationSec / 1_000_000).toFixed(1) : null;
    els.videoProgressLabel.textContent = '書き出し完了';
    els.videoProgressPct.textContent = '100%';
    const notes = [];
    if (actualMbps) notes.push(`実測 約 ${actualMbps} Mbps`);
    if (encodeMode === 'quantizer') notes.push('画質固定方式');
    els.videoProgressStatus.textContent = notes.length
      ? `${state.fileName}_cleaned.mp4 を保存しました（${notes.join('・')}）`
      : `${state.fileName}_cleaned.mp4 を保存しました`;
    els.engineStatus.textContent = '動画MP4書き出し完了';
  } catch (err) {
    if (err?.name === 'AbortError') {
      els.videoProgressLabel.textContent = '中断しました';
      els.videoProgressStatus.textContent = 'ユーザーにより動画処理がキャンセルされました';
      els.engineStatus.textContent = '動画処理を中断';
    } else {
      els.videoProgressLabel.textContent = 'エラーが発生しました';
      els.videoProgressStatus.textContent = err?.message || String(err);
      els.engineStatus.textContent = '動画処理エラー';
    }
  } finally {
    state.isBatchRunning = false;
    state.videoBatchAbort = null;
    els.btnExportVideo.disabled = false;
    els.btnCancelVideo.hidden = true;
    captureCurrentVideoFrame({ runClean: true });
  }
}

// Build 4-Column Evidence Comparison Card PNG
function buildEvidencePanelCanvas() {
  if (!state.origRgba || !state.cleanedRgba) return null;
  const spots =
    state.spots.length > 0
      ? state.spots
      : [
          {
            label: 'Selected Region',
            x: state.probeCoord?.x ?? (state.width >> 1),
            y: state.probeCoord?.y ?? (state.height >> 1),
            rgb: state.refRgb,
            gain: Number(els.rngLevelsGain.value),
          },
        ];

  const tw = Math.min(340, state.width);
  const th = Math.min(210, state.height);
  const pad = 16;
  const hdr = 30;
  const topBanner = 54;
  const cardW = tw * 4 + pad * 5;
  const cardH = topBanner + (th + hdr + pad) * spots.length + pad;

  const outCanvas = document.createElement('canvas');
  outCanvas.width = cardW;
  outCanvas.height = cardH;
  const ctx = outCanvas.getContext('2d');

  ctx.fillStyle = '#161922';
  ctx.fillRect(0, 0, cardW, cardH);

  const frameSuffix =
    state.mediaType === 'video' ? ` [Frame ${state.videoCurrentFrame}]` : '';
  ctx.fillStyle = '#eef2f9';
  ctx.font = 'bold 16px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  ctx.fillText(
    `AI Generation-Burn & Chromatic Stripe Report — ${state.fileName}${frameSuffix} (${state.width}×${state.height})`,
    pad,
    26
  );
  ctx.fillStyle = '#9aa6bd';
  ctx.font = '12px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillText(
    `Zero-Filter Per-Channel RGB Stretch Proof  |  Horizontal Stripe Index: ${els.metricStripe.textContent}  |  Flat Chroma σ: ${els.metricChroma.textContent}`,
    pad,
    45
  );

  const origCanvas = document.createElement('canvas');
  origCanvas.width = state.width;
  origCanvas.height = state.height;
  origCanvas.getContext('2d').putImageData(new ImageData(state.origRgba, state.width, state.height), 0, 0);

  const cleanCanvas = document.createElement('canvas');
  cleanCanvas.width = state.width;
  cleanCanvas.height = state.height;
  cleanCanvas.getContext('2d').putImageData(new ImageData(state.cleanedRgba, state.width, state.height), 0, 0);

  spots.forEach((sp, rIdx) => {
    const x1 = Math.max(0, Math.min(state.width - tw, Math.round(sp.x - tw / 2)));
    const y1 = Math.max(0, Math.min(state.height - th, Math.round(sp.y - th / 2)));
    const y0 = topBanner + rIdx * (th + hdr + pad);

    const subOrig = new Uint8ClampedArray(tw * th * 4);
    const subClean = new Uint8ClampedArray(tw * th * 4);
    for (let dy = 0; dy < th; dy++) {
      const srcStart = ((y1 + dy) * state.width + x1) * 4;
      const dstStart = dy * tw * 4;
      subOrig.set(state.origRgba.subarray(srcStart, srcStart + tw * 4), dstStart);
      subClean.set(state.cleanedRgba.subarray(srcStart, srcStart + tw * 4), dstStart);
    }

    const zfOrig = renderZeroFilterLevels(subOrig, tw, th, sp.rgb, sp.gain);
    const zfClean = renderZeroFilterLevels(subClean, tw, th, sp.rgb, sp.gain);

    const tileTemp = document.createElement('canvas');
    tileTemp.width = tw;
    tileTemp.height = th;
    const tCtx = tileTemp.getContext('2d');

    const cols = [
      { title: `${rIdx + 1}. ${sp.label} — Original (1:1)`, draw: () => ctx.drawImage(origCanvas, x1, y1, tw, th, 0, 0, tw, th) },
      { title: `Original Levels (Zero-Filter x${sp.gain})`, data: zfOrig },
      { title: `Cleaned Output (1:1)`, draw: () => ctx.drawImage(cleanCanvas, x1, y1, tw, th, 0, 0, tw, th) },
      { title: `Cleaned Levels (Zero-Filter x${sp.gain})`, data: zfClean },
    ];

    cols.forEach((col, cIdx) => {
      const x0 = pad + cIdx * (tw + pad);
      ctx.fillStyle = '#dce3f0';
      ctx.font = '600 12px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillText(col.title, x0 + 2, y0 + 20);

      if (col.data) {
        tCtx.putImageData(new ImageData(col.data, tw, th), 0, 0);
        ctx.drawImage(tileTemp, x0, y0 + hdr);
      } else {
        ctx.save();
        ctx.translate(x0, y0 + hdr);
        col.draw();
        ctx.restore();
      }

      ctx.strokeStyle = '#3b4559';
      ctx.lineWidth = 1;
      ctx.strokeRect(x0 + 0.5, y0 + hdr + 0.5, tw - 1, th - 1);
    });
  });

  return outCanvas;
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 8000);
}

function downloadCanvasAsPng(canvas, filename) {
  canvas.toBlob((blob) => {
    if (blob) downloadBlob(blob, filename);
  }, 'image/png');
}

function syncLabels() {
  const g = Number(els.rngLevelsGain.value);
  const halfSpan = (128 / g).toFixed(1);
  els.outLevelsGain.textContent = `${g}x (±${halfSpan}階調)`;
  els.outRadius.textContent = `${els.rngRadius.value} px`;
  els.outChromaSigma.textContent = Number(els.rngChromaSigma.value).toFixed(1);
  els.outPasses.textContent = `${els.rngPasses.value}回`;
  els.outLumaSigma.textContent = Number(els.rngLumaSigma.value).toFixed(1);
  els.outChromaBoost.textContent = `${els.rngChromaBoost.value}x`;
  if (els.outMolmoSigma) {
    const sTxt = Number(els.rngMolmoSigma.value).toFixed(1);
    els.outMolmoSigma.textContent = sTxt;
    els.rngMolmoSigma.setAttribute('aria-valuetext', `Chroma σ ${sTxt}`);
  }
  if (els.outMolmoProtectRadius) {
    const rTxt = `${els.rngMolmoProtectRadius.value} px`;
    els.outMolmoProtectRadius.textContent = rTxt;
    els.rngMolmoProtectRadius.setAttribute('aria-valuetext', rTxt);
  }
}

function rgbaToPngBase64(rgba, width, height) {
  const c = document.createElement('canvas');
  c.width = width;
  c.height = height;
  c.getContext('2d').putImageData(new ImageData(rgba, width, height), 0, 0);
  const dataUrl = c.toDataURL('image/png');
  return dataUrl.slice(dataUrl.indexOf(',') + 1);
}

async function refreshOllamaStatus() {
  if (!els.ollamaStatusText) return;
  els.ollamaStatusText.textContent = 'Ollama 接続確認中…';
  els.ollamaDot?.classList.remove('ready', 'warn');

  const status = await checkOllamaMolmoStatus(els.inpOllamaUrl?.value);
  els.ollamaStatusText.textContent = status.message;

  if (status.online && status.versionSupported && status.molmoModels.length > 0) {
    els.ollamaDot?.classList.add('ready');
    if (els.inpOllamaModel && !status.molmoModels.includes(els.inpOllamaModel.value.trim())) {
      els.inpOllamaModel.value = status.recommendedModel;
    }
  } else if (status.online) {
    els.ollamaDot?.classList.add('warn');
  }
}

function clearMolmoState(restoreGentle = false) {
  if (state.molmoAbort) {
    state.molmoAbort.abort();
    state.molmoAbort = null;
  }
  state.molmoGrounding = null;
  state.molmoStrongRgba = null;
  state.molmoMaskRgba = null;

  if (els.pillMolmoMask) els.pillMolmoMask.hidden = true;
  if (els.btnResetMolmo) els.btnResetMolmo.hidden = true;
  if (els.btnCancelMolmo) els.btnCancelMolmo.hidden = true;
  if (els.molmoProgressBox) els.molmoProgressBox.hidden = true;

  if (state.viewMode === 'molmo-mask') {
    selectViewModeTab('cleaned');
  }

  if (restoreGentle && state.baseGentleCleanedRgba) {
    state.cleanedRgba = state.baseGentleCleanedRgba;
    updateMetricsReadout(state.beforeMetrics, state.baseAfterMetrics);
    els.engineStatus.textContent = '通常クレンジングへ復帰';
    renderActiveView();
  }
}

function reapplyMolmoSynthesis() {
  if (!state.origRgba || !state.baseGentleCleanedRgba || !state.molmoStrongRgba || !state.molmoGrounding) {
    return null;
  }
  const res = synthesizeMolmoHybridClean({
    origRgba: state.origRgba,
    gentleRgba: state.baseGentleCleanedRgba,
    strongRgba: state.molmoStrongRgba,
    width: state.width,
    height: state.height,
    segMasks: state.molmoGrounding.segMasks,
    fallbackBoostPoints: state.molmoGrounding.fallbackBoostPoints,
    protectPoints: state.molmoGrounding.protectPoints,
    includeOuterBg: els.chkMolmoBg ? els.chkMolmoBg.checked : true,
    protectRadius: Number(els.rngMolmoProtectRadius?.value || 68),
  });

  state.cleanedRgba = res.hybridCleanedRgba;
  state.molmoMaskRgba = res.maskOverlayRgba;

  const afterMetrics = computeBurnMetrics(res.hybridCleanedRgba, state.width, state.height);
  updateMetricsReadout(state.beforeMetrics, afterMetrics);
  return res;
}

async function rebuildMolmoStrongAndSynthesize() {
  if (!state.origRgba || !state.molmoGrounding) return null;
  const strongRgba = await cleanSingleFrameBatch(
    new Uint8ClampedArray(state.origRgba),
    state.width,
    state.height,
    {
      radius: 48,
      stride: 4,
      lumaSigma: 7.5,
      chromaSigma: Number(els.rngMolmoSigma?.value || 11.5),
      passes: 3,
      dither: els.chkDither.checked,
      flattenBg: els.chkMolmoBg ? els.chkMolmoBg.checked : true,
      bgTolerance: 16,
    }
  );
  state.molmoStrongRgba = strongRgba;
  const res = reapplyMolmoSynthesis();
  renderActiveView();
  return res;
}

async function runMolmoDeepClean() {
  if (!state.origRgba || !state.baseGentleCleanedRgba || state.isBatchRunning) return;
  if (state.molmoAbort) state.molmoAbort.abort();

  const abortCtrl = new AbortController();
  state.molmoAbort = abortCtrl;

  els.btnRunMolmo.disabled = true;
  els.btnCancelMolmo.hidden = false;
  els.molmoProgressBox.hidden = false;
  els.molmoProgress.removeAttribute('value');
  els.molmoProgressLabel.textContent = 'Molmo 3 解析準備中…';
  els.molmoProgressStatus.textContent = '';
  els.engineStatus.textContent = 'Ollama Molmo 3 推論中…';

  try {
    const origPngBase64 = rgbaToPngBase64(state.origRgba, state.width, state.height);
    const residualPngBase64 = state.isolatedMapRgba
      ? rgbaToPngBase64(state.isolatedMapRgba, state.width, state.height)
      : null;

    const grounding = await runMolmo3HybridGrounding({
      hostUrl: els.inpOllamaUrl?.value,
      model: els.inpOllamaModel?.value.trim() || 'molmo3:4b',
      origPngBase64,
      residualPngBase64,
      signal: abortCtrl.signal,
      onProgress: ({ step, totalSteps, label }) => {
        els.molmoProgress.max = totalSteps;
        els.molmoProgress.value = step - 0.5;
        els.molmoProgressLabel.textContent = label;
      },
    });

    state.molmoGrounding = grounding;
    els.molmoProgressLabel.textContent = '深層クレンジングと保護マスクを合成中…';

    const synth = await rebuildMolmoStrongAndSynthesize();
    els.molmoProgress.value = 2;
    els.pillMolmoMask.hidden = false;
    els.btnResetMolmo.hidden = false;

    if (state.viewMode === 'levels') {
      selectViewModeTab('cleaned');
      renderActiveView();
    }

    const sec = (grounding.elapsedMs / 1000).toFixed(1);
    els.molmoProgressLabel.textContent = `ディープ除去完了 (${sec}s)`;
    els.molmoProgressStatus.textContent = `塗りマスク ${synth.segMaskCount}件・保護点 ${synth.protectPointCount}箇所（強化面積 ${synth.boostedPct}%）`;
    els.engineStatus.textContent = `Molmo 3 局所ディープ除去 (${sec}s)`;
  } catch (err) {
    if (err?.name === 'AbortError') {
      els.molmoProgressLabel.textContent = '中断しました';
      els.molmoProgressStatus.textContent = 'Molmo 3 解析をキャンセルしました';
      els.engineStatus.textContent = 'Molmo 3 中断';
    } else {
      els.molmoProgressLabel.textContent = 'Molmo 3 実行エラー';
      els.molmoProgressStatus.textContent = err?.message || String(err);
      els.engineStatus.textContent = 'Molmo 3 エラー';
    }
  } finally {
    state.molmoAbort = null;
    els.btnRunMolmo.disabled = !state.origRgba;
    els.btnCancelMolmo.hidden = true;
  }
}

function scheduleLiveCompute(delayMs = 45) {
  if (state.liveComputeTimer) clearTimeout(state.liveComputeTimer);
  state.liveComputeTimer = setTimeout(() => {
    state.liveComputeTimer = 0;
    triggerCompute();
  }, delayMs);
}

function setHoldOriginal(holding) {
  if (state.holdingOriginal === holding) return;
  state.holdingOriginal = holding;
  els.btnHoldOrig?.classList.toggle('active-hold', holding);
  if (state.origRgba) renderActiveView();
}

// Event Listeners
els.fileUpload.addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  if (file) {
    handleIncomingFile(file);
    e.target.value = '';
  }
});

// Window-wide drag-and-drop so dropping anywhere on the window loads media cleanly
window.addEventListener('dragover', (e) => {
  e.preventDefault();
  els.dropzone.classList.add('drag-active');
});

window.addEventListener('dragleave', (e) => {
  if (!e.relatedTarget || e.relatedTarget === document.documentElement) {
    els.dropzone.classList.remove('drag-active');
  }
});

window.addEventListener('drop', (e) => {
  e.preventDefault();
  els.dropzone.classList.remove('drag-active');
  const file = e.dataTransfer?.files?.[0];
  if (file) handleIncomingFile(file);
});

window.addEventListener('paste', (e) => {
  const items = e.clipboardData?.items || [];
  for (const item of items) {
    if (item.type.startsWith('image/') || item.type.startsWith('video/')) {
      const file = item.getAsFile();
      if (file) handleIncomingFile(file, item.type.startsWith('video/') ? 'pasted.mp4' : 'pasted.png');
      break;
    }
  }
});

// Video transport & live scrubbing controls
els.btnPrev10f.addEventListener('click', () => seekToVideoFrame(state.videoCurrentFrame - 10));
els.btnPrev1f.addEventListener('click', () => seekToVideoFrame(state.videoCurrentFrame - 1));
els.btnNext1f.addEventListener('click', () => seekToVideoFrame(state.videoCurrentFrame + 1));
els.btnNext10f.addEventListener('click', () => seekToVideoFrame(state.videoCurrentFrame + 10));

els.rngVideoFrame.addEventListener('input', () => {
  seekToVideoFrame(Number(els.rngVideoFrame.value));
});

els.rngVideoFrame.addEventListener('change', () => {
  seekToVideoFrame(Number(els.rngVideoFrame.value));
});

els.inpVideoFps.addEventListener('change', () => {
  const v = Math.max(1, Math.min(120, Number(els.inpVideoFps.value) || 24));
  state.videoFps = v;
  els.inpVideoFps.value = String(v);
  updateVideoScrubberReadout();
});

function toggleVideoPlayback() {
  if (!state.videoEl || state.isBatchRunning) return;
  if (state.videoPlaying) {
    stopVideoPlayback();
    captureCurrentVideoFrame({ runClean: true });
    return;
  }

  if (state.videoEl.ended) {
    state.videoEl.currentTime = 0;
  }
  state.videoPlaying = true;
  els.btnPlayPause.textContent = '⏸ 一時停止';
  state.videoEl.play();

  let lastRenderedPlayFrame = -1;
  const tick = () => {
    if (!state.videoPlaying || !state.videoEl) return;
    if (state.videoEl.paused || state.videoEl.ended) {
      stopVideoPlayback();
      updateVideoScrubberReadout();
      captureCurrentVideoFrame({ runClean: true });
      return;
    }
    updateVideoScrubberReadout();
    if (state.videoCurrentFrame !== lastRenderedPlayFrame) {
      lastRenderedPlayFrame = state.videoCurrentFrame;
      captureCurrentVideoFrame({ runClean: true });
    }
    state.videoPlayRaf = requestAnimationFrame(tick);
  };
  state.videoPlayRaf = requestAnimationFrame(tick);
}

els.btnPlayPause.addEventListener('click', toggleVideoPlayback);

if (els.btnHoldOrig) {
  els.btnHoldOrig.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    setHoldOriginal(true);
  });
  ['pointerup', 'pointercancel', 'pointerleave', 'blur'].forEach((ev) => {
    els.btnHoldOrig.addEventListener(ev, () => setHoldOriginal(false));
  });
}

window.addEventListener('keydown', (e) => {
  const tag = e.target?.tagName;
  if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;

  if ((e.key === 'b' || e.key === 'B') && !e.metaKey && !e.ctrlKey && !e.altKey) {
    setHoldOriginal(true);
    return;
  }
  if (state.mediaType !== 'video' || !state.videoEl || state.isBatchRunning) return;

  if (e.key === 'ArrowLeft') {
    e.preventDefault();
    seekToVideoFrame(state.videoCurrentFrame - (e.shiftKey ? 10 : 1));
  } else if (e.key === 'ArrowRight') {
    e.preventDefault();
    seekToVideoFrame(state.videoCurrentFrame + (e.shiftKey ? 10 : 1));
  } else if (e.key === ' ') {
    e.preventDefault();
    toggleVideoPlayback();
  }
});

window.addEventListener('keyup', (e) => {
  if (e.key === 'b' || e.key === 'B') {
    setHoldOriginal(false);
  }
});

els.btnExportVideo.addEventListener('click', runFullVideoExport);
els.btnCancelVideo.addEventListener('click', () => {
  state.videoBatchAbort?.abort();
});

document.querySelectorAll('input[name="view-mode"]').forEach((radio) => {
  radio.addEventListener('change', () => {
    if (radio.checked) {
      state.viewMode = radio.value;
      renderActiveView();
    }
  });
});

els.chkInspectCleaned.addEventListener('change', renderActiveView);
els.chkSplitCompare.addEventListener('change', renderActiveView);

els.rngLevelsGain.addEventListener('input', () => {
  syncLabels();
  renderActiveView();
});

[els.rngRadius, els.rngChromaSigma, els.rngPasses, els.rngLumaSigma, els.rngChromaBoost].forEach((el) => {
  el.addEventListener('input', () => {
    syncLabels();
    scheduleLiveCompute(45);
  });
});

els.btnRerunClean.addEventListener('click', triggerCompute);
els.chkDither.addEventListener('change', triggerCompute);
els.chkFlattenBg.addEventListener('change', triggerCompute);

document.querySelectorAll('[data-preset]').forEach((btn) => {
  btn.addEventListener('click', () => {
    const pt = findTonePresetPoint(btn.dataset.preset);
    if (pt) setRefPoint(pt.x, pt.y, pt.label);
  });
});

els.btnAddSpot.addEventListener('click', () => {
  if (!state.origRgba || !state.probeCoord || state.spots.length >= 4) return;
  state.spots.push({
    label: `Spot ${state.spots.length + 1}`,
    x: state.probeCoord.x,
    y: state.probeCoord.y,
    rgb: [...state.refRgb],
    gain: Number(els.rngLevelsGain.value),
  });
  renderSpotList();
});

// Canvas Eyedropper & Split Slider Dragging
let draggingSplit = false;

function updateSplitFromClientX(clientX) {
  const rect = els.canvasStack.getBoundingClientRect();
  const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / Math.max(1, rect.width)) * 100));
  state.splitPct = pct;
  els.viewportFrame.style.setProperty('--split-pct', `${pct.toFixed(1)}%`);
  els.splitDivider.setAttribute('aria-valuenow', String(Math.round(pct)));
}

els.splitDivider.addEventListener('pointerdown', (e) => {
  draggingSplit = true;
  els.splitDivider.setPointerCapture(e.pointerId);
  e.stopPropagation();
});

els.splitDivider.addEventListener('pointermove', (e) => {
  if (draggingSplit) updateSplitFromClientX(e.clientX);
});

els.splitDivider.addEventListener('pointerup', () => {
  draggingSplit = false;
});

els.splitDivider.addEventListener('keydown', (e) => {
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    e.preventDefault();
    const delta = e.key === 'ArrowLeft' ? -5 : 5;
    state.splitPct = Math.max(0, Math.min(100, state.splitPct + delta));
    els.viewportFrame.style.setProperty('--split-pct', `${state.splitPct}%`);
    els.splitDivider.setAttribute('aria-valuenow', String(Math.round(state.splitPct)));
  }
});

els.canvasStack.addEventListener('click', (e) => {
  if (e.target.closest('.split-divider') || !state.origRgba) return;
  const rect = els.canvasMain.getBoundingClientRect();
  const ix = ((e.clientX - rect.left) / Math.max(1, rect.width)) * state.width;
  const iy = ((e.clientY - rect.top) / Math.max(1, rect.height)) * state.height;
  setRefPoint(ix, iy);
});

els.btnZoomFit.addEventListener('click', () => {
  state.zoomMode = 'fit';
  applyCanvasDisplaySize();
});

els.btnZoom100.addEventListener('click', () => {
  state.zoomMode = 1;
  applyCanvasDisplaySize();
});

els.btnZoom200.addEventListener('click', () => {
  state.zoomMode = 2;
  applyCanvasDisplaySize();
});

window.addEventListener('resize', () => {
  if (state.zoomMode === 'fit') applyCanvasDisplaySize();
});

// Still PNG Exports (also work on any video frame)
els.btnExportCleaned.addEventListener('click', () => {
  if (!state.cleanedRgba) return;
  const c = document.createElement('canvas');
  c.width = state.width;
  c.height = state.height;
  c.getContext('2d').putImageData(new ImageData(state.cleanedRgba, state.width, state.height), 0, 0);
  const suffix = state.mediaType === 'video' ? `_f${state.videoCurrentFrame}_cleaned.png` : '_cleaned.png';
  downloadCanvasAsPng(c, `${state.fileName}${suffix}`);
});

els.btnExportView.addEventListener('click', () => {
  if (!state.origRgba) return;
  const suffix = state.mediaType === 'video' ? `_f${state.videoCurrentFrame}_${state.viewMode}.png` : `_${state.viewMode}_view.png`;
  downloadCanvasAsPng(els.canvasMain, `${state.fileName}${suffix}`);
});

let latestPanelCanvas = null;
els.btnExportEvidence.addEventListener('click', () => {
  const panel = buildEvidencePanelCanvas();
  if (!panel) return;
  latestPanelCanvas = panel;
  panel.toBlob((blob) => {
    if (!blob) return;
    if (state.latestEvidenceBlobUrl) URL.revokeObjectURL(state.latestEvidenceBlobUrl);
    state.latestEvidenceBlobUrl = URL.createObjectURL(blob);
    els.evidencePreviewImg.width = panel.width;
    els.evidencePreviewImg.height = panel.height;
    els.evidencePreviewImg.src = state.latestEvidenceBlobUrl;
    els.evidenceDialog.showModal();
  }, 'image/png');
});

els.btnDownloadDialogPng.addEventListener('click', () => {
  if (latestPanelCanvas) {
    const suffix = state.mediaType === 'video' ? `_f${state.videoCurrentFrame}_evidence.png` : '_evidence_comparison.png';
    downloadCanvasAsPng(latestPanelCanvas, `${state.fileName}${suffix}`);
  }
});

if (window.electronBridge?.onOpenImage) {
  window.electronBridge.onOpenImage(({ name, mime, bytes }) => {
    const file = new File([bytes], name || 'opened', { type: mime || '' });
    handleIncomingFile(file, name);
  });
}

els.btnCheckOllama?.addEventListener('click', refreshOllamaStatus);
els.btnRunMolmo?.addEventListener('click', runMolmoDeepClean);
els.btnCancelMolmo?.addEventListener('click', () => state.molmoAbort?.abort());
els.btnResetMolmo?.addEventListener('click', () => clearMolmoState(true));

els.rngMolmoProtectRadius?.addEventListener('input', () => {
  syncLabels();
  if (state.molmoGrounding && state.molmoStrongRgba) {
    reapplyMolmoSynthesis();
    renderActiveView();
  }
});

els.chkMolmoBg?.addEventListener('change', () => {
  if (state.molmoGrounding) {
    rebuildMolmoStrongAndSynthesize();
  }
});

els.rngMolmoSigma?.addEventListener('input', () => {
  syncLabels();
  if (state.molmoGrounding) {
    if (state.molmoTuneTimer) clearTimeout(state.molmoTuneTimer);
    state.molmoTuneTimer = setTimeout(() => {
      state.molmoTuneTimer = 0;
      rebuildMolmoStrongAndSynthesize();
    }, 55);
  }
});

syncLabels();
refreshOllamaStatus();
