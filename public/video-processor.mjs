import { Mp4VideoMuxer } from './mp4-muxer.mjs';

const H264_CODEC_CANDIDATES = [
  'avc1.640033', // High L5.1 (up to 4K)
  'avc1.64002a', // High L4.2
  'avc1.640028', // High L4.0
  'avc1.4d002a', // Main L4.2
  'avc1.42001f', // Baseline L3.1
];

/**
 * UI で選択された目標ビットレートから、固定量子化 (quantizer) モード用の QP 値を決定する。
 */
export function resolveQuantizerForBitrate(bitrate) {
  const bps = Number(bitrate) || 35_000_000;
  if (bps >= 45_000_000) return 10; // マスター品質 (50 Mbps 相当)
  if (bps >= 30_000_000) return 13; // スタジオ高品質 (35 Mbps 相当)
  return 16; // 高画質 (20 Mbps 相当)
}

export async function selectSupportedH264Config(width, height, fps, bitrate) {
  if (typeof VideoEncoder === 'undefined') {
    throw new Error('このブラウザ環境は WebCodecs VideoEncoder に対応していません。');
  }
  const encW = width & ~1;
  const encH = height & ~1;
  if (encW < 16 || encH < 16) {
    throw new Error(`動画サイズ (${width}×${height}) が小さすぎます。`);
  }

  // Windows の Media Foundation H.264 エンコーダ等では VBR/CBR のビットレート指定が無視されて
  // 低ビットレート（約 5 Mbps / QP=40 前後）へクランプされ、平坦部にブロックノイズが戻ることがある。
  // 固定量子化（quantizer）モードが使える環境では低 QP を直接指定して高画質を確実に維持する。
  for (const codec of H264_CODEC_CANDIDATES) {
    const qCfg = {
      codec,
      width: encW,
      height: encH,
      framerate: fps,
      avc: { format: 'avc' },
      latencyMode: 'quality',
      bitrateMode: 'quantizer',
    };
    try {
      const res = await VideoEncoder.isConfigSupported(qCfg);
      if (res.supported) return res.config || qCfg;
    } catch {
      // 非対応プロファイルはスキップ
    }
  }

  // latencyMode: 'realtime' makes Chrome's hardware H.264 encoder (VideoToolbox on macOS) ignore the
  // requested bitrate and settle around 8 Mbps at 720p, which re-introduces macroblocks into the smooth
  // gradients we just cleaned. 'quality' honours the bitrate, so try it first and keep 'realtime' only
  // as a fallback for encoders that reject 'quality'. Frame order is still checked in processEntireVideo.
  for (const latencyMode of ['quality', 'realtime']) {
    for (const codec of H264_CODEC_CANDIDATES) {
      const cfg = {
        codec,
        width: encW,
        height: encH,
        bitrate,
        framerate: fps,
        avc: { format: 'avc' },
        latencyMode,
      };
      try {
        const res = await VideoEncoder.isConfigSupported(cfg);
        if (res.supported) return res.config || cfg;
      } catch {
        // Try next profile
      }
    }
  }
  throw new Error('利用可能な H.264 (avc1) エンコーダ設定が見つかりませんでした。');
}

export function waitForVideoMetadata(videoEl, timeoutMs = 8000) {
  if (videoEl.readyState >= 1 && videoEl.videoWidth > 0) {
    return Promise.resolve();
  }
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      cleanup();
      reject(new Error('動画メタデータの読み込みがタイムアウトしました'));
    }, timeoutMs);

    const onLoaded = () => {
      if (videoEl.videoWidth > 0) {
        cleanup();
        resolve();
      }
    };
    const onError = () => {
      cleanup();
      reject(new Error('この動画形式は標準デコーダで読み込めませんでした'));
    };
    const cleanup = () => {
      clearTimeout(timer);
      videoEl.removeEventListener('loadedmetadata', onLoaded);
      videoEl.removeEventListener('loadeddata', onLoaded);
      videoEl.removeEventListener('canplay', onLoaded);
      videoEl.removeEventListener('error', onError);
    };

    videoEl.addEventListener('loadedmetadata', onLoaded);
    videoEl.addEventListener('loadeddata', onLoaded);
    videoEl.addEventListener('canplay', onLoaded);
    videoEl.addEventListener('error', onError, { once: true });
  });
}

export function seekVideoToTime(videoEl, targetTimeSec, timeoutMs = 5000) {
  return new Promise((resolve, reject) => {
    const dur = Number.isFinite(videoEl.duration) && videoEl.duration > 0 ? videoEl.duration : 3600;
    const clamped = Math.max(0, Math.min(Math.max(0, dur - 0.001), targetTimeSec));
    if (Math.abs(videoEl.currentTime - clamped) < 1e-4 && videoEl.readyState >= 2) {
      resolve();
      return;
    }

    const timer = setTimeout(() => {
      cleanup();
      if (videoEl.readyState >= 2) {
        resolve();
      } else {
        reject(new Error('動画フレームのシークがタイムアウトしました'));
      }
    }, timeoutMs);

    const finishIfReady = () => {
      if (videoEl.readyState >= 2) {
        cleanup();
        resolve();
      } else {
        videoEl.addEventListener(
          'loadeddata',
          () => {
            cleanup();
            resolve();
          },
          { once: true }
        );
      }
    };
    const onError = () => {
      cleanup();
      reject(new Error('動画フレームのシーク中にエラーが発生しました'));
    };
    const cleanup = () => {
      clearTimeout(timer);
      videoEl.removeEventListener('seeked', finishIfReady);
      videoEl.removeEventListener('error', onError);
    };

    videoEl.addEventListener('seeked', finishIfReady, { once: true });
    videoEl.addEventListener('error', onError, { once: true });
    videoEl.currentTime = clamped;
  });
}

/**
 * Deterministically decodes every frame of `videoBlobUrl`, cleanses each frame via `cleanFrameFn`,
 * encodes with WebCodecs H.264, and muxes into an ISO-BMFF MP4 Blob.
 */
export async function processEntireVideo({
  videoUrl,
  fps,
  bitrate = 28_000_000,
  cleanFrameFn,
  onProgress,
  signal,
}) {
  const batchVideo = document.createElement('video');
  batchVideo.muted = true;
  batchVideo.playsInline = true;
  batchVideo.preload = 'auto';
  batchVideo.hidden = true;
  document.body.appendChild(batchVideo);
  batchVideo.src = videoUrl;
  batchVideo.load();

  try {
    await waitForVideoMetadata(batchVideo);
  } catch (err) {
    batchVideo.remove();
    throw err;
  }

  const srcW = batchVideo.videoWidth;
  const srcH = batchVideo.videoHeight;
  const encW = srcW & ~1;
  const encH = srcH & ~1;
  const duration = batchVideo.duration;
  const totalFrames = Math.max(1, Math.round(duration * fps));

  const encoderConfig = await selectSupportedH264Config(encW, encH, fps, bitrate);
  const quantizer = encoderConfig.bitrateMode === 'quantizer' ? resolveQuantizerForBitrate(bitrate) : null;
  const muxer = new Mp4VideoMuxer({ width: encW, height: encH, fps });

  let encoderError = null;
  let lastChunkTimestamp = -Infinity;
  const encoder = new VideoEncoder({
    output: (chunk, meta) => {
      // The muxer writes PTS === DTS, so it needs chunks in presentation order (no B-frame reordering).
      if (chunk.timestamp < lastChunkTimestamp) {
        encoderError ??= new Error('エンコーダがフレームを並べ替えて出力しました（Bフレーム）。この環境では MP4 を正しく書き出せません。');
        return;
      }
      lastChunkTimestamp = chunk.timestamp;
      muxer.addEncodedChunk(chunk, meta);
    },
    error: (err) => {
      encoderError = err;
    },
  });
  encoder.configure(encoderConfig);

  const captureCanvas = document.createElement('canvas');
  captureCanvas.width = encW;
  captureCanvas.height = encH;
  const captureCtx = captureCanvas.getContext('2d', { willReadFrequently: true });

  const outCanvas = document.createElement('canvas');
  outCanvas.width = encW;
  outCanvas.height = encH;
  const outCtx = outCanvas.getContext('2d');

  const keyInterval = Math.max(1, Math.round(fps));
  const frameDurationUs = Math.round(1_000_000 / fps);
  const tStart = performance.now();

  try {
    for (let f = 0; f < totalFrames; f++) {
      if (signal?.aborted) {
        throw new DOMException('Aborted', 'AbortError');
      }
      if (encoderError) throw encoderError;

      // Sample safely inside frame f's presentation interval [f/fps, (f+1)/fps)
      const sampleTime = (f + 0.35) / fps;
      await seekVideoToTime(batchVideo, sampleTime);

      captureCtx.drawImage(batchVideo, 0, 0, encW, encH);
      const frameData = captureCtx.getImageData(0, 0, encW, encH);
      const cleanedRgba = await cleanFrameFn(new Uint8ClampedArray(frameData.data), encW, encH);

      outCtx.putImageData(new ImageData(cleanedRgba, encW, encH), 0, 0);

      // Respect encoder backpressure so large videos never exhaust GPU memory
      while (encoder.encodeQueueSize > 6) {
        await new Promise((r) => setTimeout(r, 8));
      }

      const timestampUs = Math.round((f * 1_000_000) / fps);
      const vf = new VideoFrame(outCanvas, {
        timestamp: timestampUs,
        duration: frameDurationUs,
      });
      try {
        const encodeOpts = { keyFrame: f % keyInterval === 0 };
        if (quantizer !== null) {
          encodeOpts.avc = { quantizer };
        }
        encoder.encode(vf, encodeOpts);
      } finally {
        vf.close();
      }

      if (onProgress) {
        const elapsedSec = (performance.now() - tStart) / 1000;
        const done = f + 1;
        const etaSec = done > 1 ? ((totalFrames - done) * elapsedSec) / done : null;
        onProgress({
          frameIndex: f,
          doneFrames: done,
          totalFrames,
          elapsedSec,
          etaSec,
          previewRgba: cleanedRgba,
          origRgba: frameData.data,
          width: encW,
          height: encH,
        });
      }
    }

    await encoder.flush();
    if (encoderError) throw encoderError;
    encoder.close();

    const parts = muxer.finalize();
    return new Blob(parts, { type: 'video/mp4' });
  } catch (err) {
    try {
      if (encoder.state !== 'closed') encoder.close();
    } catch {
      // Ignore close error on abort
    }
    throw err;
  } finally {
    batchVideo.removeAttribute('src');
    batchVideo.load();
    batchVideo.remove();
  }
}
