import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import {
  renderZeroFilterLevels,
  samplePatchMedianRgb,
  flattenConnectedBackground,
  computeBurnMetrics,
  runBilateralCpu,
} from '../public/compute-core.mjs';
import { Mp4VideoMuxer, concatBytes } from '../public/mp4-muxer.mjs';
import { resolveQuantizerForBitrate, shouldFallbackToQuantizer } from '../public/video-processor.mjs';
import { normalizeVideoBufferForBrowser, remuxOriginalAudioBuffers } from '../media-helpers.mjs';
import {
  compareSemver,
  checkOllamaMolmoStatus,
  decodeCocoRleMask,
  encodeCocoRleMask,
  parseMolmoGroundingJson,
  synthesizeMolmoHybridClean,
} from '../public/molmo3-client.mjs';

test('removes horizontal chromatic stripes while strictly preserving sharp black line art', () => {
  const width = 96;
  const height = 96;
  const src = new Uint8ClampedArray(width * height * 4);

  // Fill with skin tone [239, 189, 166] + subtle horizontal R/G anti-phase stripe (±2 levels, period 18px)
  // Plus a sharp 2px black anime line at x = 48..49
  for (let y = 0; y < height; y++) {
    const wave = Math.sin((2 * Math.PI * y) / 18) * 2.0;
    for (let x = 0; x < width; x++) {
      const o = (y * width + x) * 4;
      if (x === 48 || x === 49) {
        src[o] = 20;
        src[o + 1] = 18;
        src[o + 2] = 24;
      } else {
        src[o] = Math.round(239 + wave);
        src[o + 1] = Math.round(189 - wave);
        src[o + 2] = Math.round(166 - wave * 0.5);
      }
      src[o + 3] = 255;
    }
  }

  const res = runBilateralCpu(src, width, height, {
    radius: 28,
    stride: 3,
    lumaSigma: 5.5,
    chromaSigma: 5.5,
    dither: false,
  });

  // 1) Horizontal stripe metric must drop dramatically (>75% reduction)
  assert.ok(res.beforeMetrics.stripeScore > 1.5, `expected high before stripe score, got ${res.beforeMetrics.stripeScore}`);
  assert.ok(
    res.afterMetrics.stripeScore < res.beforeMetrics.stripeScore * 0.25,
    `expected >75% stripe reduction: ${res.beforeMetrics.stripeScore} -> ${res.afterMetrics.stripeScore}`
  );

  // 2) Sharp black line at x=48 must remain untouched
  const lineIdx = (48 * width + 48) * 4;
  assert.equal(res.cleanedRgba[lineIdx], 20);
  assert.equal(res.cleanedRgba[lineIdx + 1], 18);
  assert.equal(res.cleanedRgba[lineIdx + 2], 24);
});

test('flattenConnectedBackground eliminates border-connected background seam without altering interior subject', () => {
  const width = 40;
  const height = 40;
  const src = new Uint8ClampedArray(width * height * 4);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const o = (y * width + x) * 4;
      // Seam band at x = 10..15 shifted by +8 in Blue
      if (x >= 20 && x <= 30 && y >= 10 && y <= 30) {
        // Enclosed character region (dark skirt)
        src[o] = 35;
        src[o + 1] = 36;
        src[o + 2] = 48;
      } else if (x >= 10 && x <= 15) {
        src[o] = 189;
        src[o + 1] = 190;
        src[o + 2] = 199;
      } else {
        src[o] = 191;
        src[o + 1] = 186;
        src[o + 2] = 188;
      }
      src[o + 3] = 255;
    }
  }

  const flat = flattenConnectedBackground(src, width, height, 15);
  const seamIdx = (20 * width + 12) * 4;
  const bgIdx = (20 * width + 4) * 4;
  assert.equal(flat[seamIdx + 2], flat[bgIdx + 2]);

  // Subject pixel untouched
  const subjIdx = (20 * width + 25) * 4;
  assert.equal(flat[subjIdx], 35);
});

test('renderZeroFilterLevels amplifies subtle RGB deviations around reference color', () => {
  const src = new Uint8ClampedArray([240, 188, 166, 255, 238, 190, 166, 255]);
  const med = samplePatchMedianRgb(src, 2, 1, 0, 0, 1);
  assert.equal(med.length, 3);
  const out = renderZeroFilterLevels(src, 2, 1, [239, 189, 166], 15);
  assert.equal(out[0], 128 + 15); // +1 * 15
  assert.equal(out[1], 128 - 15); // -1 * 15
});

test('multi-pass cleanOnly mode cleans stubborn stripes further than a single pass', () => {
  const width = 64;
  const height = 64;
  const src = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    const wave = Math.sin((2 * Math.PI * y) / 16) * 4.5;
    for (let x = 0; x < width; x++) {
      const o = (y * width + x) * 4;
      src[o] = Math.round(220 + wave);
      src[o + 1] = Math.round(215 - wave);
      src[o + 2] = 218;
      src[o + 3] = 255;
    }
  }
  const pass1 = runBilateralCpu(src, width, height, {
    radius: 24,
    stride: 4,
    chromaSigma: 5.5,
    dither: false,
    passes: 1,
    cleanOnly: true,
  });
  const pass2 = runBilateralCpu(src, width, height, {
    radius: 24,
    stride: 4,
    chromaSigma: 5.5,
    dither: false,
    passes: 2,
    cleanOnly: true,
  });
  const m1 = computeBurnMetrics(pass1.cleanedRgba, width, height);
  const m2 = computeBurnMetrics(pass2.cleanedRgba, width, height);
  assert.ok(m2.stripeScore <= m1.stripeScore, `pass2 (${m2.stripeScore}) should improve on pass1 (${m1.stripeScore})`);
});

test('Mp4VideoMuxer produces a spec-compliant H.264 MP4 container readable by ffprobe', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'burn-mp4-test-'));
  const refMp4 = path.join(tmpDir, 'ref.mp4');
  const remuxMp4 = path.join(tmpDir, 'remux.mp4');

  // Create a tiny 12-frame 64x64 baseline H.264 MP4 with no B-frames via ffmpeg, extract its avcC + sample payloads, and re-mux via Mp4VideoMuxer
  execFileSync('ffmpeg', [
    '-y',
    '-f', 'lavfi',
    '-i', 'color=c=0xeeaa99:s=64x64:r=24:d=0.5',
    '-c:v', 'libx264',
    '-bf', '0',
    '-pix_fmt', 'yuv420p',
    refMp4,
  ], { stdio: 'ignore' });

  const refBuf = fs.readFileSync(refMp4);
  // Locate avcC box inside ref.mp4
  const avcCIdx = refBuf.indexOf(Buffer.from('avcC'));
  assert.ok(avcCIdx >= 4, 'avcC box found');
  const avcCLen = refBuf.readUInt32BE(avcCIdx - 4);
  const avcCPayload = refBuf.subarray(avcCIdx + 4, avcCIdx - 4 + avcCLen);

  // Locate mdat payload for single-sample check via ffprobe packet offsets/sizes
  const pktJson = JSON.parse(
    execFileSync('ffprobe', [
      '-v', 'quiet',
      '-select_streams', 'v:0',
      '-show_packets',
      '-print_format', 'json',
      refMp4,
    ], { encoding: 'utf8' })
  );

  const muxer = new Mp4VideoMuxer({ width: 64, height: 64, fps: 24 });
  for (const pkt of pktJson.packets) {
    const pos = Number(pkt.pos);
    const size = Number(pkt.size);
    const isKey = pkt.flags?.includes('K');
    muxer.addRawSample(refBuf.subarray(pos, pos + size), isKey, avcCPayload);
  }

  const outBytes = concatBytes(muxer.finalize());
  fs.writeFileSync(remuxMp4, outBytes);

  // Validate with ffmpeg decode (-v error) and ffprobe metadata check
  execFileSync('ffmpeg', ['-v', 'error', '-i', remuxMp4, '-f', 'null', '-']);
  const probe = JSON.parse(
    execFileSync('ffprobe', [
      '-v', 'quiet',
      '-show_streams',
      '-print_format', 'json',
      remuxMp4,
    ], { encoding: 'utf8' })
  );

  assert.equal(probe.streams[0].codec_name, 'h264');
  assert.equal(probe.streams[0].width, 64);
  assert.equal(probe.streams[0].height, 64);
  assert.equal(Number(probe.streams[0].nb_frames), 12);

  fs.rmSync(tmpDir, { recursive: true, force: true });
});

test('normalizeVideoBufferForBrowser transcodes 10-bit ProRes .mov into browser-compatible yuv420p H.264 MP4', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'burn-prores-test-'));
  const proresMov = path.join(tmpDir, 'sample.mov');
  const normMp4 = path.join(tmpDir, 'norm.mp4');

  execFileSync('ffmpeg', [
    '-y',
    '-f', 'lavfi',
    '-i', 'color=c=0xe6d6cf:s=66x50:r=24:d=0.25',
    '-c:v', 'prores_ks',
    '-profile:v', '2',
    proresMov,
  ], { stdio: 'ignore' });

  const movBytes = fs.readFileSync(proresMov);
  const mp4Bytes = await normalizeVideoBufferForBrowser(movBytes);
  assert.ok(mp4Bytes && mp4Bytes.byteLength > 0, 'normalized MP4 bytes returned');
  fs.writeFileSync(normMp4, mp4Bytes);

  const probe = JSON.parse(
    execFileSync('ffprobe', [
      '-v', 'quiet',
      '-show_streams',
      '-print_format', 'json',
      normMp4,
    ], { encoding: 'utf8' })
  );
  assert.equal(probe.streams[0].codec_name, 'h264');
  assert.equal(probe.streams[0].pix_fmt, 'yuv420p');
  assert.equal(probe.streams[0].width, 66);
  assert.equal(probe.streams[0].height, 50);

  fs.rmSync(tmpDir, { recursive: true, force: true });
});

test('COCO RLE encoder/decoder and Molmo 3 grounding parser preserve exact pixel masks and coordinates', () => {
  const w = 37;
  const h = 23;
  const origMask = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if ((x >= 4 && x <= 15 && y >= 3 && y <= 18) || (x - 28) * (x - 28) + (y - 11) * (y - 11) <= 25) {
        origMask[y * w + x] = 255;
      }
    }
  }
  const rle = encodeCocoRleMask(origMask, w, h);
  const decoded = decodeCocoRleMask(rle);
  assert.deepEqual(decoded, origMask);

  const docJson = JSON.stringify({
    text: '<seg id="1">shirt</seg><points id="2">eyes</points>',
    type: 'text',
    multi_modal: [
      { type: 'segmentation', label: 'shirt', masks: [rle] },
      { type: 'points', label: 'eyes', coordinates: [{ mm_ix: 0, x: 28.5, y: 11.2, x_norm: 0.77, y_norm: 0.48 }] },
    ],
  });
  const parsed = parseMolmoGroundingJson(docJson);
  assert.equal(parsed.masks.length, 1);
  assert.deepEqual(parsed.masks[0], origMask);
  assert.equal(parsed.points.length, 1);
  assert.equal(parsed.points[0].x, 28.5);
});

test('synthesizeMolmoHybridClean applies strong cleanup in segmented regions while shielding protected points', async () => {
  assert.equal(compareSemver('0.40.19', '0.40.20'), -1);
  assert.equal(compareSemver('0.40.20', '0.40.20'), 0);
  assert.equal(compareSemver('0.41.0', '0.40.20'), 1);

  const mockOldStatus = await checkOllamaMolmoStatus('http://127.0.0.1:11434', async (url) => ({
    ok: true,
    json: async () => (url.endsWith('/version') ? { version: '0.40.19' } : { models: [] }),
  }));
  assert.equal(mockOldStatus.online, true);
  assert.equal(mockOldStatus.versionSupported, false);

  const mockReadyStatus = await checkOllamaMolmoStatus('http://127.0.0.1:11434', async (url) => ({
    ok: true,
    json: async () => (url.endsWith('/version') ? { version: '0.40.20' } : { models: [{ name: 'molmo3:4b' }] }),
  }));
  assert.equal(mockReadyStatus.versionSupported, true);
  assert.equal(mockReadyStatus.recommendedModel, 'molmo3:4b');

  const w = 80;
  const h = 80;
  const n = w * h;
  const orig = new Uint8ClampedArray(n * 4);
  const gentle = new Uint8ClampedArray(n * 4);
  const strong = new Uint8ClampedArray(n * 4);
  const segMask = new Uint8Array(n);

  for (let i = 0; i < n; i++) {
    const o = i * 4;
    orig[o] = 220; orig[o + 1] = 210; orig[o + 2] = 205; orig[o + 3] = 255;
    gentle[o] = 220; gentle[o + 1] = 200; gentle[o + 2] = 200; gentle[o + 3] = 255;
    strong[o] = 180; strong[o + 1] = 180; strong[o + 2] = 180; strong[o + 3] = 255;
    segMask[i] = 255;
  }

  const out = synthesizeMolmoHybridClean({
    origRgba: orig,
    gentleRgba: gentle,
    strongRgba: strong,
    width: w,
    height: h,
    segMasks: [segMask],
    protectPoints: [{ x: 20, y: 20 }],
    includeOuterBg: false,
    protectRadius: 16,
  });

  // Protected center (20, 20) keeps gentle pixel value (220), far away segmented pixel (65, 65) gets strong (180)
  const protIdx = (20 * w + 20) * 4;
  const boostIdx = (65 * w + 65) * 4;
  assert.equal(out.hybridCleanedRgba[protIdx], 220);
  assert.equal(out.hybridCleanedRgba[boostIdx], 180);
});

test('Mp4VideoMuxer writes nclx colr box when colorSpace metadata is provided', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'burn-mp4-colr-test-'));
  const refMp4 = path.join(tmpDir, 'ref.mp4');
  const outMp4 = path.join(tmpDir, 'colr.mp4');

  try {
    execFileSync('ffmpeg', [
      '-y',
      '-f', 'lavfi',
      '-i', 'color=c=0xeeaa99:s=64x64:r=24:d=0.25',
      '-c:v', 'libx264',
      '-bf', '0',
      '-pix_fmt', 'yuv420p',
      refMp4,
    ], { stdio: 'ignore' });

    const refBuf = fs.readFileSync(refMp4);
    const avcCIdx = refBuf.indexOf(Buffer.from('avcC'));
    assert.ok(avcCIdx >= 4, 'avcC box found');
    const avcCLen = refBuf.readUInt32BE(avcCIdx - 4);
    const avcCPayload = refBuf.subarray(avcCIdx + 4, avcCIdx - 4 + avcCLen);

    const pktJson = JSON.parse(
      execFileSync('ffprobe', [
        '-v', 'quiet',
        '-select_streams', 'v:0',
        '-show_packets',
        '-print_format', 'json',
        refMp4,
      ], { encoding: 'utf8' })
    );

    const muxer = new Mp4VideoMuxer({
      width: 64,
      height: 64,
      fps: 24,
      colorSpace: {
        primaries: 'bt709',
        transfer: 'iec61966-2-1',
        matrix: 'bt709',
        fullRange: true,
      },
    });
    for (const pkt of pktJson.packets) {
      const pos = Number(pkt.pos);
      const size = Number(pkt.size);
      const isKey = pkt.flags?.includes('K');
      muxer.addRawSample(refBuf.subarray(pos, pos + size), isKey, avcCPayload);
    }

    fs.writeFileSync(outMp4, concatBytes(muxer.finalize()));

    const probe = JSON.parse(
      execFileSync('ffprobe', [
        '-v', 'quiet',
        '-select_streams', 'v:0',
        '-show_entries', 'stream=color_range,color_space,color_transfer,color_primaries',
        '-print_format', 'json',
        outMp4,
      ], { encoding: 'utf8' })
    );
    const s = probe.streams[0];
    assert.equal(s.color_range, 'pc');
    assert.equal(s.color_space, 'bt709');
    assert.equal(s.color_transfer, 'iec61966-2-1');
    assert.equal(s.color_primaries, 'bt709');

    // fullRange が未確定（null）の場合は colr ボックスを出力しない
    const muxerNoRange = new Mp4VideoMuxer({
      width: 64,
      height: 64,
      fps: 24,
      colorSpace: {
        primaries: 'bt709',
        transfer: 'bt709',
        matrix: 'bt709',
        fullRange: null,
      },
    });
    for (const pkt of pktJson.packets) {
      const pos = Number(pkt.pos);
      const size = Number(pkt.size);
      const isKey = pkt.flags?.includes('K');
      muxerNoRange.addRawSample(refBuf.subarray(pos, pos + size), isKey, avcCPayload);
    }
    const noRangeBytes = concatBytes(muxerNoRange.finalize());
    assert.equal(Buffer.from(noRangeBytes).indexOf(Buffer.from('colr')), -1);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('remuxOriginalAudioBuffers normalizes full-range video to standard TV-range bt709', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'burn-tv-norm-test-'));
  const untaggedMp4 = path.join(tmpDir, 'untagged.mp4');
  const origMp4 = path.join(tmpDir, 'orig_tv.mp4');
  const fixedMp4 = path.join(tmpDir, 'fixed.mp4');

  try {
    // 輝度 0 と 255 を含むフルレンジ画素値のままカラータグ未設定（unknown）の H.264 MP4 を生成
    execFileSync('ffmpeg', [
      '-y',
      '-f', 'lavfi',
      '-i', "color=c=black:s=64x64:r=24:d=0.25,geq=lum='if(lt(Y,32),0,255)':cb=128:cr=128",
      '-c:v', 'libx264',
      '-bf', '0',
      '-pix_fmt', 'yuv420p',
      untaggedMp4,
    ], { stdio: 'ignore' });

    // 元動画は音声なし・TVレンジ bt709 として用意
    execFileSync('ffmpeg', [
      '-y',
      '-f', 'lavfi',
      '-i', 'color=c=0x808080:s=64x64:r=24:d=0.25',
      '-c:v', 'libx264',
      '-pix_fmt', 'yuv420p',
      '-color_range', 'tv',
      '-colorspace', 'bt709',
      '-color_trc', 'bt709',
      '-color_primaries', 'bt709',
      origMp4,
    ], { stdio: 'ignore' });

    const fixedBuf = await remuxOriginalAudioBuffers(
      fs.readFileSync(untaggedMp4),
      fs.readFileSync(origMp4)
    );
    assert.ok(fixedBuf && fixedBuf.byteLength > 0, 'TV-normalized MP4 returned');
    fs.writeFileSync(fixedMp4, fixedBuf);

    execFileSync('ffmpeg', ['-v', 'error', '-i', fixedMp4, '-f', 'null', '-']);
    const probe = JSON.parse(
      execFileSync('ffprobe', [
        '-v', 'quiet',
        '-select_streams', 'v:0',
        '-show_entries', 'stream=pix_fmt,color_range,color_space,color_transfer,color_primaries',
        '-print_format', 'json',
        fixedMp4,
      ], { encoding: 'utf8' })
    );
    const s = probe.streams[0];
    assert.equal(s.pix_fmt, 'yuv420p');
    assert.equal(s.color_range, 'tv');
    assert.equal(s.color_space, 'bt709');
    assert.equal(s.color_transfer, 'bt709');
    assert.equal(s.color_primaries, 'bt709');

    // 実輝度が 0–255 から 16–235（TVレンジ）へ正しく変換されていることを確認
    const escapedFixed = fixedMp4.replace(/\\/g, '/').replace(/:/g, '\\:').replace(/'/g, "\\'");
    const stats = JSON.parse(
      execFileSync('ffprobe', [
        '-v', 'quiet',
        '-f', 'lavfi',
        '-i', `movie='${escapedFixed}',signalstats`,
        '-show_entries', 'frame_tags=lavfi.signalstats.YMIN,lavfi.signalstats.YMAX',
        '-read_intervals', '%+#1',
        '-print_format', 'json',
      ], { encoding: 'utf8' })
    );
    const tags = stats.frames[0].tags;
    const ymin = Number(tags['lavfi.signalstats.YMIN']);
    const ymax = Number(tags['lavfi.signalstats.YMAX']);
    assert.ok(ymin >= 14 && ymin <= 18, `expected TV YMIN ~16, got ${ymin}`);
    assert.ok(ymax >= 233 && ymax <= 238, `expected TV YMAX ~235, got ${ymax}`);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('remuxOriginalAudioBuffers leaves already-tagged TV-range audio-less video untouched', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'burn-tv-untouched-test-'));
  const tvMp4 = path.join(tmpDir, 'tv.mp4');

  try {
    execFileSync('ffmpeg', [
      '-y',
      '-f', 'lavfi',
      '-i', 'color=c=0x808080:s=64x64:r=24:d=0.25',
      '-c:v', 'libx264',
      '-pix_fmt', 'yuv420p',
      '-bsf:v', 'h264_metadata=video_full_range_flag=0:colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1',
      '-color_range', 'tv',
      '-colorspace', 'bt709',
      '-color_trc', 'bt709',
      '-color_primaries', 'bt709',
      tvMp4,
    ], { stdio: 'ignore' });

    const buf = fs.readFileSync(tvMp4);
    const res = await remuxOriginalAudioBuffers(buf, buf);
    assert.equal(res, null);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('resolveQuantizerForBitrate maps target bitrates to low-QP quantizer presets', () => {
  assert.equal(resolveQuantizerForBitrate(50_000_000), 10);
  assert.equal(resolveQuantizerForBitrate(35_000_000), 13);
  assert.equal(resolveQuantizerForBitrate(20_000_000), 16);
});

test('shouldFallbackToQuantizer switches only when the encoder ignores the requested bitrate', () => {
  const bytesFor = (mbps, seconds) => (mbps * 1_000_000 * seconds) / 8;
  // Windows Media Foundation: 50M requested, ~5 Mbps measured over the 2 s probe
  assert.equal(shouldFallbackToQuantizer({ encodedBytes: bytesFor(5, 2), frames: 48, fps: 24, targetBitrate: 50_000_000 }), true);
  assert.equal(shouldFallbackToQuantizer({ encodedBytes: bytesFor(5, 2), frames: 48, fps: 24, targetBitrate: 20_000_000 }), true);
  // macOS VideoToolbox: 720p measured 40.9 / 33.7 / 18.7 Mbps for 50 / 35 / 20M
  assert.equal(shouldFallbackToQuantizer({ encodedBytes: bytesFor(40.9, 2), frames: 48, fps: 24, targetBitrate: 50_000_000 }), false);
  assert.equal(shouldFallbackToQuantizer({ encodedBytes: bytesFor(33.7, 2), frames: 48, fps: 24, targetBitrate: 35_000_000 }), false);
  assert.equal(shouldFallbackToQuantizer({ encodedBytes: bytesFor(18.7, 2), frames: 48, fps: 24, targetBitrate: 20_000_000 }), false);
  // degenerate input never triggers a restart
  assert.equal(shouldFallbackToQuantizer({ encodedBytes: 0, frames: 0, fps: 24, targetBitrate: 50_000_000 }), false);
  assert.equal(shouldFallbackToQuantizer({ encodedBytes: 0, frames: 48, fps: 0, targetBitrate: 50_000_000 }), false);
});
