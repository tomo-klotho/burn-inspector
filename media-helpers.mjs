import { execFile } from 'node:child_process';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);

const FFMPEG_CANDIDATES = ['/opt/homebrew/bin/ffmpeg', '/usr/local/bin/ffmpeg', 'ffmpeg'];
const FFPROBE_CANDIDATES = ['/opt/homebrew/bin/ffprobe', '/usr/local/bin/ffprobe', 'ffprobe'];

let cachedBins = undefined;

async function resolveMediaBins() {
  if (cachedBins !== undefined) return cachedBins;
  let ffmpegBin = null;
  let ffprobeBin = null;

  for (const cand of FFMPEG_CANDIDATES) {
    try {
      await execFileAsync(cand, ['-version']);
      ffmpegBin = cand;
      break;
    } catch {
      // Try next
    }
  }
  for (const cand of FFPROBE_CANDIDATES) {
    try {
      await execFileAsync(cand, ['-version']);
      ffprobeBin = cand;
      break;
    } catch {
      // Try next
    }
  }
  cachedBins = { ffmpegBin, ffprobeBin };
  return cachedBins;
}

function parseFrameRate(rateStr) {
  if (!rateStr || typeof rateStr !== 'string') return null;
  const parts = rateStr.split('/');
  if (parts.length === 2) {
    const num = Number(parts[0]);
    const den = Number(parts[1]);
    if (num > 0 && den > 0) return num / den;
  }
  const direct = Number(rateStr);
  return direct > 0 ? direct : null;
}

export async function probeVideoFpsBuffer(videoBytes) {
  const { ffprobeBin } = await resolveMediaBins();
  if (!ffprobeBin) return null;

  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'burn-probe-'));
  const inPath = path.join(tmpDir, 'input.vid');
  try {
    await fs.writeFile(inPath, videoBytes);
    const { stdout } = await execFileAsync(ffprobeBin, [
      '-v', 'quiet',
      '-select_streams', 'v:0',
      '-show_entries', 'stream=avg_frame_rate,r_frame_rate',
      '-of', 'json',
      inPath,
    ]);
    const info = JSON.parse(stdout);
    const stream = info?.streams?.[0];
    const fps = parseFrameRate(stream?.avg_frame_rate) || parseFrameRate(stream?.r_frame_rate);
    return fps && fps >= 1 && fps <= 120 ? fps : null;
  } catch {
    return null;
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
  }
}

/**
 * Converts videos that Chromium/WebKit cannot natively decode (e.g. ProRes .mov,
 * 10-bit HEVC, yuv444p H.264, MKV/AVI) into a near-lossless, fast-seeking H.264 MP4.
 */
export async function normalizeVideoBufferForBrowser(videoBytes) {
  const { ffmpegBin } = await resolveMediaBins();
  if (!ffmpegBin) return null;

  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'burn-norm-'));
  const inPath = path.join(tmpDir, 'input.vid');
  const outPath = path.join(tmpDir, 'normalized.mp4');

  try {
    await fs.writeFile(inPath, videoBytes);
    await execFileAsync(
      ffmpegBin,
      [
        '-y',
        '-i', inPath,
        '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
        '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p',
        '-crf', '8',
        '-preset', 'ultrafast',
        '-g', '12',
        '-c:a', 'aac',
        '-b:a', '192k',
        '-movflags', '+faststart',
        outPath,
      ],
      { maxBuffer: 32 * 1024 * 1024 }
    );
    return await fs.readFile(outPath);
  } catch {
    return null;
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
  }
}

const COLOR_NAME_TO_CICP = {
  bt709: 1,
  fcc: 4,
  bt470bg: 5,
  smpte170m: 6,
  linear: 8,
  'iec61966-2-1': 13,
  smpte2084: 16,
  'arib-std-b67': 18,
};

function escapeLavfiPath(filePath) {
  return filePath.replace(/\\/g, '/').replace(/:/g, '\\:').replace(/'/g, "\\'");
}

/**
 * 輝度統計（signalstats）で先頭フレームの YMIN/YMAX を計測し、フルレンジ映像かを推定する。
 */
async function probeFrameLumaExtrema(videoPath, ffprobeBin) {
  try {
    const lavfiInput = `movie='${escapeLavfiPath(videoPath)}',signalstats`;
    const { stdout } = await execFileAsync(ffprobeBin, [
      '-v', 'quiet',
      '-f', 'lavfi',
      '-i', lavfiInput,
      '-show_entries', 'frame_tags=lavfi.signalstats.YMIN,lavfi.signalstats.YMAX',
      '-read_intervals', '%+#1',
      '-of', 'json',
    ]);
    const info = JSON.parse(stdout);
    const tags = info?.frames?.[0]?.tags;
    const ymin = Number(tags?.['lavfi.signalstats.YMIN']);
    const ymax = Number(tags?.['lavfi.signalstats.YMAX']);
    if (Number.isFinite(ymin) && Number.isFinite(ymax)) {
      return { ymin, ymax };
    }
  } catch {
    // 統計取得失敗時はフォールバック判定に任せる
  }
  return null;
}

function normalizeColorTagName(rawName) {
  if (!rawName || rawName === 'unknown' || rawName === 'reserved') return null;
  return COLOR_NAME_TO_CICP[rawName] ? rawName : null;
}

/**
 * 出力MP4の映像ストリームからカラーメタデータと実レンジを解決する。
 */
async function resolveCleanVideoColorParams(cleanPath, origPath, ffprobeBin) {
  const probeStream = async (filePath) => {
    try {
      const { stdout } = await execFileAsync(ffprobeBin, [
        '-v', 'quiet',
        '-select_streams', 'v:0',
        '-show_entries', 'stream=codec_name,color_range,color_space,color_transfer,color_primaries',
        '-of', 'json',
        filePath,
      ]);
      return JSON.parse(stdout)?.streams?.[0] ?? null;
    } catch {
      return null;
    }
  };

  const cleanStream = await probeStream(cleanPath);
  if (!cleanStream) return null;

  const origStream = await probeStream(origPath);

  let isFullRange;
  if (cleanStream.color_range === 'pc') {
    isFullRange = true;
  } else if (cleanStream.color_range === 'tv') {
    isFullRange = false;
  } else {
    // color_range が unknown の場合、実ピクセル値（0–255 vs 16–235）から判定する
    const extrema = await probeFrameLumaExtrema(cleanPath, ffprobeBin);
    if (extrema && (extrema.ymin <= 4 || extrema.ymax >= 251)) {
      isFullRange = true;
    } else {
      isFullRange = origStream?.color_range === 'pc';
    }
  }

  const primariesName = normalizeColorTagName(cleanStream.color_primaries) ?? 'bt709';
  const transferName = normalizeColorTagName(cleanStream.color_transfer) ?? 'bt709';
  const matrixName = normalizeColorTagName(cleanStream.color_space) ?? 'bt709';

  const hasUntaggedField =
    !cleanStream.color_range ||
    cleanStream.color_range === 'unknown' ||
    !cleanStream.color_space ||
    cleanStream.color_space === 'unknown' ||
    !cleanStream.color_transfer ||
    cleanStream.color_transfer === 'unknown' ||
    !cleanStream.color_primaries ||
    cleanStream.color_primaries === 'unknown';

  return {
    codecName: cleanStream.codec_name,
    isFullRange,
    needsColorTag: hasUntaggedField,
    ffmpegNames: {
      primaries: primariesName,
      transfer: transferName,
      matrix: matrixName,
    },
    cicp: {
      primaries: COLOR_NAME_TO_CICP[primariesName] ?? 1,
      transfer: COLOR_NAME_TO_CICP[transferName] ?? 1,
      matrix: COLOR_NAME_TO_CICP[matrixName] ?? 1,
    },
  };
}

/**
 * フルレンジ（pc）出力を配信標準の TV レンジ（yuv420p / bt709）へ高品質正規化し、
 * タグ欠落動画には SPS VUI / MP4 カラー情報を付与したうえで、元音声を無劣化リマックスする。
 */
export async function remuxOriginalAudioBuffers(cleanedMp4Bytes, origVideoBytes) {
  const { ffmpegBin, ffprobeBin } = await resolveMediaBins();
  if (!ffmpegBin || !ffprobeBin) return null;

  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'burn-remux-'));
  const cleanPath = path.join(tmpDir, 'clean.mp4');
  const origPath = path.join(tmpDir, 'orig.vid');
  const outPath = path.join(tmpDir, 'out.mp4');

  const runMuxOrTranscode = async (videoArgs, audioCodec, audioArgs) => {
    const inputs = audioCodec
      ? ['-i', cleanPath, '-i', origPath, '-map', '0:v:0', '-map', '1:a:0']
      : ['-i', cleanPath, '-map', '0:v:0'];
    const tail = audioCodec ? [...audioArgs, '-shortest'] : [];
    await execFileAsync(
      ffmpegBin,
      ['-y', ...inputs, ...videoArgs, ...tail, '-movflags', '+faststart', outPath],
      { maxBuffer: 32 * 1024 * 1024 }
    );
  };

  try {
    await Promise.all([
      fs.writeFile(cleanPath, cleanedMp4Bytes),
      fs.writeFile(origPath, origVideoBytes),
    ]);

    const [{ stdout }, colorInfo] = await Promise.all([
      execFileAsync(ffprobeBin, [
        '-v', 'quiet',
        '-select_streams', 'a:0',
        '-show_entries', 'stream=codec_name',
        '-of', 'json',
        origPath,
      ]),
      resolveCleanVideoColorParams(cleanPath, origPath, ffprobeBin),
    ]);

    const audioInfo = JSON.parse(stdout);
    const audioCodec = audioInfo?.streams?.[0]?.codec_name;
    const isH264 = colorInfo?.codecName === 'h264';
    const isFullRange = Boolean(colorInfo?.isFullRange);
    const needsTvTagStamp = !isFullRange && isH264 && Boolean(colorInfo?.needsColorTag);

    // すでに正常な TV レンジで音声もない場合は無変更で返す（Electron / macOS の出力）
    if (!audioCodec && !isFullRange && !needsTvTagStamp) {
      return null;
    }

    const canCopyAudio = audioCodec === 'aac' || audioCodec === 'mp3';
    const audioArgs = canCopyAudio ? ['-c:a', 'copy'] : ['-c:a', 'aac', '-b:a', '192k'];

    const buildVuiCopyArgs = () =>
      isH264
        ? [
            '-c:v',
            'copy',
            '-bsf:v',
            `h264_metadata=video_full_range_flag=${isFullRange ? 1 : 0}:colour_primaries=${colorInfo.cicp.primaries}:transfer_characteristics=${colorInfo.cicp.transfer}:matrix_coefficients=${colorInfo.cicp.matrix}`,
            '-color_range',
            isFullRange ? 'pc' : 'tv',
            '-colorspace',
            colorInfo.ffmpegNames.matrix,
            '-color_trc',
            colorInfo.ffmpegNames.transfer,
            '-color_primaries',
            colorInfo.ffmpegNames.primaries,
          ]
        : ['-c:v', 'copy'];

    if (isFullRange) {
      // ブラウザ側の WebCodecs がフルレンジ（pc）で出力した場合、VLC や SNS での白飛びを防ぐため
      // Electron / macOS と同一の標準 TV レンジ（yuv420p / bt709）へ高品質変換する
      const inMat = colorInfo.ffmpegNames.matrix;
      const inPrim = colorInfo.ffmpegNames.primaries;
      const inTrc = colorInfo.ffmpegNames.transfer;
      const vf = `setparams=range=full:color_primaries=${inPrim}:color_trc=${inTrc}:colorspace=${inMat},scale=in_range=full:out_range=tv:in_color_matrix=${inMat}:out_color_matrix=bt709,setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709,format=yuv420p`;
      const tvEncodeArgs = [
        '-vf', vf,
        '-c:v', 'libx264',
        '-crf', '12',
        '-preset', 'veryfast',
        '-pix_fmt', 'yuv420p',
        '-color_range', 'tv',
        '-colorspace', 'bt709',
        '-color_trc', 'bt709',
        '-color_primaries', 'bt709',
      ];
      try {
        await runMuxOrTranscode(tvEncodeArgs, audioCodec, audioArgs);
      } catch {
        // libx264 非搭載環境等では従来の無劣化 pc タグ付与へフォールバック
        await runMuxOrTranscode(buildVuiCopyArgs(), audioCodec, audioArgs);
      }
      return await fs.readFile(outPath);
    }

    if (needsTvTagStamp) {
      try {
        await runMuxOrTranscode(buildVuiCopyArgs(), audioCodec, audioArgs);
      } catch {
        if (!audioCodec) throw new Error('Color tag stamp failed');
        await runMuxOrTranscode(['-c:v', 'copy'], audioCodec, audioArgs);
      }
      return await fs.readFile(outPath);
    }

    // 正常な TV レンジ動画への音声リマックスのみ（映像ストリーム無変更）
    await runMuxOrTranscode(['-c:v', 'copy'], audioCodec, audioArgs);
    return await fs.readFile(outPath);
  } catch {
    return null;
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
  }
}
