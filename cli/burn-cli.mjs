#!/usr/bin/env node
// Burn Inspector CLI — headless batch cleanup of chromatic stripes / generation burn
// for images and videos, using the same CPU algorithm as the web app
// (public/compute-core.mjs). Frames are processed in parallel worker threads;
// ffmpeg/ffprobe handle decoding and encoding.

import { Worker, isMainThread, parentPort } from 'node:worker_threads';
import { spawn, execFile } from 'node:child_process';
import { promisify, parseArgs } from 'node:util';
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import { runBilateralCpu, computeBurnMetrics } from '../public/compute-core.mjs';

// ---------------------------------------------------------------------------
// Worker thread: clean one RGBA frame.
// ---------------------------------------------------------------------------
if (!isMainThread) {
  parentPort.on('message', ({ id, buf, width, height, opts, metrics }) => {
    try {
      const src = new Uint8ClampedArray(buf);
      let { cleanedRgba } = runBilateralCpu(src, width, height, { ...opts, cleanOnly: true });
      if (cleanedRgba.byteOffset !== 0 || cleanedRgba.byteLength !== cleanedRgba.buffer.byteLength) {
        cleanedRgba = new Uint8ClampedArray(cleanedRgba);
      }
      const before = metrics ? computeBurnMetrics(src, width, height) : null;
      const after = metrics ? computeBurnMetrics(cleanedRgba, width, height) : null;
      parentPort.postMessage({ id, buf: cleanedRgba.buffer, before, after }, [cleanedRgba.buffer]);
    } catch (err) {
      parentPort.postMessage({ id, error: String(err && err.stack || err) });
    }
  });
}

// ---------------------------------------------------------------------------
// Main thread
// ---------------------------------------------------------------------------
const execFileP = promisify(execFile);
const FFMPEG = process.env.FFMPEG_PATH || 'ffmpeg';
const FFPROBE = process.env.FFPROBE_PATH || 'ffprobe';
const IMAGE_EXT = new Set(['.png', '.webp', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']);
const VIDEO_EXT = new Set(['.mp4', '.webm', '.mov', '.m4v', '.mkv', '.avi']);
const AUDIO_COPY_OK = new Set(['aac', 'mp3', 'alac', 'ac3', 'eac3']);
// ffprobe color_space -> swscale matrix name
const MATRIX = { bt709: 'bt709', smpte170m: 'bt601', bt470bg: 'bt601', bt2020nc: 'bt2020', smpte240m: 'smpte240m', fcc: 'fcc' };
const SWS_FLAGS = 'bicubic+accurate_rnd+full_chroma_int';

const HELP = `Burn Inspector CLI — remove chromatic stripes / generation burn from images and videos

Usage:
  node cli/burn-cli.mjs [options] <file|dir> [...]

Images (png/webp/jpg/bmp/tif) are written as PNG, videos (mp4/webm/mov/m4v/mkv/avi)
as H.264 MP4 (audio is copied, or re-encoded to AAC when MP4 can't hold it).
Output: <name><suffix>.png|.mp4 next to the input, or in --out-dir.

Options:
  -o, --out-dir <dir>      Output directory (default: next to each input)
      --suffix <s>         Output name suffix (default: _clean)
  -p, --passes <1-3>       Cleanup passes; 2-3 for stubborn stripes (default: 1)
      --radius <px>        Smoothing radius, 48 for 2K+ images (default: 32)
      --chroma-sigma <v>   Chroma sigma, 8-11 for remaining colour blotches (default: 5.5)
      --luma-sigma <v>     Luma sigma (default: 5.5)
      --no-dither          Disable the anti-banding micro dither
      --flatten-bg         Flatten the border-connected background
      --bg-tolerance <v>   Tolerance for --flatten-bg (default: 16)
      --crf <n>            x264 CRF for video output (default: 14)
      --preset <name>      x264 preset (default: slow)
  -j, --jobs <n>           Worker threads (default: CPU threads - 1)
  -r, --recursive          Recurse into directories
      --overwrite          Overwrite existing outputs (default: skip)
      --metrics-only       Only measure stripe/chroma metrics, write nothing
      --json               Print one JSON result per file on stdout
  -h, --help               Show this help

Metrics: stripeScore = horizontal stripe energy, chromaStd = flat-area colour noise
(both measured on flat 24x24 tiles; lower is cleaner).

Environment: FFMPEG_PATH / FFPROBE_PATH override the ffmpeg / ffprobe binaries.`;

class WorkerPool {
  constructor(size) {
    this.idle = [];
    this.queue = [];
    this.pending = new Map();
    this.workers = [];
    this.seq = 0;
    for (let i = 0; i < size; i++) {
      const w = new Worker(new URL(import.meta.url));
      w.on('message', (m) => {
        const job = this.pending.get(m.id);
        this.pending.delete(m.id);
        this.idle.push(w);
        this.pump();
        if (m.error) job.reject(new Error(m.error));
        else job.resolve(m);
      });
      w.on('error', (err) => {
        for (const job of this.pending.values()) job.reject(err);
        this.pending.clear();
      });
      this.workers.push(w);
      this.idle.push(w);
    }
  }

  run(task, transfer) {
    return new Promise((resolve, reject) => {
      this.queue.push({ id: ++this.seq, task, transfer, resolve, reject });
      this.pump();
    });
  }

  pump() {
    while (this.idle.length && this.queue.length) {
      const w = this.idle.pop();
      const job = this.queue.shift();
      this.pending.set(job.id, job);
      w.postMessage({ id: job.id, ...job.task }, job.transfer);
    }
  }

  close() {
    return Promise.all(this.workers.map((w) => w.terminate()));
  }
}

function fail(msg) {
  console.error(`burn-cli: ${msg}`);
  process.exit(2);
}

function num(v, name, { min = -Infinity, max = Infinity, int = false } = {}) {
  const n = Number(v);
  if (!Number.isFinite(n) || n < min || n > max || (int && !Number.isInteger(n))) {
    fail(`invalid --${name}: ${v}`);
  }
  return n;
}

function parseCli() {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      'out-dir': { type: 'string', short: 'o' },
      suffix: { type: 'string', default: '_clean' },
      passes: { type: 'string', short: 'p', default: '1' },
      radius: { type: 'string', default: '32' },
      'chroma-sigma': { type: 'string', default: '5.5' },
      'luma-sigma': { type: 'string', default: '5.5' },
      'no-dither': { type: 'boolean', default: false },
      'flatten-bg': { type: 'boolean', default: false },
      'bg-tolerance': { type: 'string', default: '16' },
      crf: { type: 'string', default: '14' },
      preset: { type: 'string', default: 'slow' },
      jobs: { type: 'string', short: 'j' },
      recursive: { type: 'boolean', short: 'r', default: false },
      overwrite: { type: 'boolean', default: false },
      'metrics-only': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
      help: { type: 'boolean', short: 'h', default: false },
    },
  });
  if (values.help || positionals.length === 0) {
    console.log(HELP);
    process.exit(values.help ? 0 : 1);
  }
  const cpus = os.availableParallelism ? os.availableParallelism() : os.cpus().length;
  return {
    inputs: positionals,
    outDir: values['out-dir'] ? path.resolve(values['out-dir']) : null,
    suffix: values.suffix,
    algo: {
      passes: num(values.passes, 'passes', { min: 1, max: 3, int: true }),
      radius: num(values.radius, 'radius', { min: 4, max: 128, int: true }),
      chromaSigma: num(values['chroma-sigma'], 'chroma-sigma', { min: 0.1 }),
      lumaSigma: num(values['luma-sigma'], 'luma-sigma', { min: 0.1 }),
      dither: !values['no-dither'],
      flattenBg: values['flatten-bg'],
      bgTolerance: num(values['bg-tolerance'], 'bg-tolerance', { min: 0 }),
    },
    crf: num(values.crf, 'crf', { min: 0, max: 51 }),
    preset: values.preset,
    jobs: values.jobs ? num(values.jobs, 'jobs', { min: 1, int: true }) : Math.max(1, cpus - 1),
    recursive: values.recursive,
    overwrite: values.overwrite,
    metricsOnly: values['metrics-only'],
    json: values.json,
  };
}

async function collectInputs(inputs, recursive, suffix) {
  const files = [];
  const isMedia = (f) => {
    const ext = path.extname(f).toLowerCase();
    return IMAGE_EXT.has(ext) || VIDEO_EXT.has(ext);
  };
  async function walk(dir) {
    const entries = await fs.readdir(dir, { withFileTypes: true });
    entries.sort((a, b) => a.name.localeCompare(b.name));
    for (const e of entries) {
      const full = path.join(dir, e.name);
      if (e.isDirectory()) {
        if (recursive) await walk(full);
      } else if (isMedia(e.name) && !path.parse(e.name).name.endsWith(suffix)) {
        files.push(full);
      }
    }
  }
  for (const input of inputs) {
    const abs = path.resolve(input);
    let st;
    try {
      st = await fs.stat(abs);
    } catch {
      fail(`not found: ${input}`);
    }
    if (st.isDirectory()) await walk(abs);
    else if (isMedia(abs)) files.push(abs);
    else fail(`unsupported file type: ${input}`);
  }
  return [...new Set(files)];
}

async function exists(p) {
  try {
    await fs.access(p);
    return true;
  } catch {
    return false;
  }
}

async function probe(file) {
  const { stdout } = await execFileP(FFPROBE, [
    '-v', 'error',
    '-show_entries',
    'stream=index,codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,pix_fmt,color_space,color_range,color_primaries,color_transfer:format=duration',
    '-of', 'json', file,
  ], { maxBuffer: 16 * 1024 * 1024 });
  const info = JSON.parse(stdout);
  const video = (info.streams || []).find((s) => s.codec_type === 'video');
  if (!video || !video.width || !video.height) throw new Error('no video/image stream found');
  const audio = (info.streams || []).find((s) => s.codec_type === 'audio') || null;
  return { video, audio, duration: Number(info.format && info.format.duration) || 0 };
}

function runFfmpeg(args, input) {
  return new Promise((resolve, reject) => {
    const p = spawn(FFMPEG, args, { stdio: ['pipe', 'pipe', 'pipe'] });
    const out = [];
    let err = '';
    p.stdout.on('data', (c) => out.push(c));
    p.stderr.on('data', (c) => { err += c; });
    p.on('error', reject);
    p.on('close', (code) => {
      if (code === 0) resolve(Buffer.concat(out));
      else reject(new Error(`ffmpeg exited with ${code}: ${err.trim()}`));
    });
    p.stdin.on('error', () => {});
    p.stdin.end(input);
  });
}

function meanMetrics(list) {
  if (!list.length) return null;
  const avg = (k) => Number((list.reduce((s, m) => s + m[k], 0) / list.length).toFixed(3));
  return { chromaStd: avg('chromaStd'), stripeScore: avg('stripeScore') };
}

function outPathFor(file, cfg, ext) {
  const { dir, name } = path.parse(file);
  return path.join(cfg.outDir || dir, `${name}${cfg.suffix}${ext}`);
}

function hasAlpha(rgba) {
  for (let i = 3; i < rgba.length; i += 4) if (rgba[i] !== 255) return true;
  return false;
}

// --------------------------------- images ---------------------------------
async function processImage(file, cfg, pool) {
  const { video } = await probe(file);
  const { width, height } = video;
  const raw = await runFfmpeg(['-v', 'error', '-i', file, '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-']);
  if (raw.length !== width * height * 4) throw new Error(`unexpected decoded size ${raw.length} for ${width}x${height}`);
  const src = new Uint8ClampedArray(raw.buffer, raw.byteOffset, raw.length);

  if (cfg.metricsOnly) {
    return { type: 'image', width, height, metrics: computeBurnMetrics(src, width, height) };
  }

  const out = outPathFor(file, cfg, '.png');
  if (!cfg.overwrite && (await exists(out))) return { type: 'image', skipped: 'output exists', output: out };

  const buf = src.slice().buffer;
  const t0 = performance.now();
  const r = await pool.run({ buf, width, height, opts: cfg.algo, metrics: true }, [buf]);
  const cleaned = new Uint8Array(r.buf);
  await fs.mkdir(path.dirname(out), { recursive: true });
  await runFfmpeg([
    '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${width}x${height}`, '-i', '-',
    '-frames:v', '1', '-pix_fmt', hasAlpha(cleaned) ? 'rgba' : 'rgb24', out,
  ], Buffer.from(cleaned.buffer));
  return {
    type: 'image', width, height, output: out,
    seconds: Number(((performance.now() - t0) / 1000).toFixed(2)),
    before: r.before, after: r.after,
  };
}

// --------------------------------- videos ---------------------------------
function colorPlan(video) {
  const matrix = MATRIX[video.color_space] || null;
  const inRange = video.color_range === 'pc' ? 'full' : 'tv';
  // Untagged sources use ffmpeg's default matrix on both decode and encode and stay
  // untagged, so players interpret the output exactly like the source.
  const decodeVf = matrix
    ? `scale=in_color_matrix=${matrix}:in_range=${inRange}:flags=${SWS_FLAGS},format=rgba`
    : `scale=flags=${SWS_FLAGS},format=rgba`;
  const evenCrop = 'crop=trunc(iw/2)*2:trunc(ih/2)*2';
  const encodeVf = matrix
    ? `${evenCrop},scale=out_color_matrix=${matrix}:out_range=tv:flags=${SWS_FLAGS},format=yuv420p`
    : `${evenCrop},scale=out_range=tv:flags=${SWS_FLAGS},format=yuv420p`;
  const tags = ['-color_range', 'tv'];
  if (matrix) tags.push('-colorspace', video.color_space);
  if (video.color_primaries && video.color_primaries !== 'unknown') tags.push('-color_primaries', video.color_primaries);
  if (video.color_transfer && video.color_transfer !== 'unknown') tags.push('-color_trc', video.color_transfer);
  return { decodeVf, encodeVf, tags };
}

function frameRate(video) {
  for (const r of [video.r_frame_rate, video.avg_frame_rate]) {
    if (!r) continue;
    const [n, d] = r.split('/').map(Number);
    if (n > 0 && d > 0) return { str: `${n}/${d}`, fps: n / d };
  }
  return { str: '30', fps: 30 };
}

function progress(cfg, file, done, total, t0) {
  if (cfg.json || !process.stderr.isTTY) return;
  const el = (performance.now() - t0) / 1000;
  const fps = done / Math.max(el, 1e-3);
  const eta = total ? Math.max(0, (total - done) / Math.max(fps, 1e-3)) : 0;
  const tot = total ? `/${total}` : '';
  const etaStr = total ? ` eta ${Math.round(eta)}s` : '';
  process.stderr.write(`\r  ${path.basename(file)}: frame ${done}${tot} (${fps.toFixed(2)} fps${etaStr})   `);
}

async function processVideo(file, cfg, pool) {
  const { video, audio, duration } = await probe(file);
  const width = video.width;
  const height = video.height;
  const frameBytes = width * height * 4;
  const rate = frameRate(video);
  const total = Number(video.nb_frames) || (duration ? Math.round(duration * rate.fps) : 0);
  const plan = colorPlan(video);

  const out = outPathFor(file, cfg, '.mp4');
  if (!cfg.metricsOnly) {
    if (!cfg.overwrite && (await exists(out))) return { type: 'video', skipped: 'output exists', output: out };
    await fs.mkdir(path.dirname(out), { recursive: true });
  }

  const dec = spawn(FFMPEG, ['-v', 'error', '-i', file, '-map', '0:v:0', '-vf', plan.decodeVf, '-f', 'rawvideo', '-pix_fmt', 'rgba', '-'],
    { stdio: ['ignore', 'pipe', 'pipe'] });
  let decErr = '';
  dec.stderr.on('data', (c) => { decErr += c; });
  const decClosed = new Promise((resolve, reject) => {
    dec.on('error', reject);
    dec.on('close', (code) => (code === 0 ? resolve() : reject(new Error(`ffmpeg decode exited with ${code}: ${decErr.trim()}`))));
  });

  let enc = null;
  let encClosed = Promise.resolve();
  if (!cfg.metricsOnly) {
    const audioArgs = [];
    if (audio) {
      audioArgs.push('-map', '1:a:0');
      if (AUDIO_COPY_OK.has(audio.codec_name)) audioArgs.push('-c:a', 'copy');
      else audioArgs.push('-c:a', 'aac', '-b:a', '192k');
    }
    enc = spawn(FFMPEG, [
      '-v', 'error', '-y',
      '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${width}x${height}`, '-framerate', rate.str, '-i', '-',
      '-i', file,
      '-map', '0:v:0', ...audioArgs,
      '-vf', plan.encodeVf,
      '-c:v', 'libx264', '-preset', cfg.preset, '-crf', String(cfg.crf),
      ...plan.tags,
      // No -shortest: with copied audio, ffmpeg 4.4 can drop the whole video stream.
      '-movflags', '+faststart',
      out,
    ], { stdio: ['pipe', 'ignore', 'pipe'] });
    let encErr = '';
    enc.stderr.on('data', (c) => { encErr += c; });
    enc.stdin.on('error', () => {});
    encClosed = new Promise((resolve, reject) => {
      enc.on('error', reject);
      enc.on('close', (code) => (code === 0 ? resolve() : reject(new Error(`ffmpeg encode exited with ${code}: ${encErr.trim()}`))));
    });
  }

  const t0 = performance.now();
  const beforeList = [];
  const afterList = [];
  const results = new Map();
  const tasks = [];
  const maxInflight = cfg.jobs * 2;
  let submitted = 0;
  let written = 0;
  let cur = new ArrayBuffer(frameBytes);
  let off = 0;
  let failure = null;
  let writeChain = Promise.resolve();

  const writeFrame = (buf) => new Promise((resolve) => {
    if (enc.stdin.write(Buffer.from(buf))) resolve();
    else enc.stdin.once('drain', resolve);
  });

  const flush = () => {
    while (results.has(written)) {
      const r = results.get(written);
      results.delete(written);
      written++;
      if (r.before) beforeList.push(r.before);
      if (r.after) afterList.push(r.after);
      if (enc) writeChain = writeChain.then(() => writeFrame(r.buf));
      progress(cfg, file, written, total, t0);
    }
    if (dec.stdout.isPaused() && submitted - written < maxInflight) dec.stdout.resume();
  };

  const submit = (index, buf) => {
    submitted++;
    if (cfg.metricsOnly) {
      results.set(index, { before: computeBurnMetrics(new Uint8ClampedArray(buf), width, height) });
      flush();
      return;
    }
    tasks.push(pool.run({ buf, width, height, opts: cfg.algo, metrics: true }, [buf]).then((r) => {
      results.set(index, r);
      flush();
    }, (err) => {
      failure = failure || err;
      dec.kill();
    }));
  };

  dec.stdout.on('data', (chunk) => {
    let p = 0;
    while (p < chunk.length) {
      const n = Math.min(frameBytes - off, chunk.length - p);
      new Uint8Array(cur, off, n).set(chunk.subarray(p, p + n));
      off += n;
      p += n;
      if (off === frameBytes) {
        submit(submitted, cur);
        cur = new ArrayBuffer(frameBytes);
        off = 0;
      }
    }
    if (submitted - written >= maxInflight) dec.stdout.pause();
  });

  try {
    await decClosed;
  } catch (err) {
    if (!failure) failure = err;
  }
  await Promise.all(tasks);
  if (failure) {
    if (enc) enc.kill();
    throw failure;
  }
  if (enc) {
    await writeChain;
    enc.stdin.end();
    await encClosed;
  }
  if (!cfg.json && process.stderr.isTTY) process.stderr.write('\n');

  const seconds = (performance.now() - t0) / 1000;
  const base = { type: 'video', width, height, fps: Number(rate.fps.toFixed(3)), frames: written };
  if (off !== 0) base.warning = `discarded ${off} trailing bytes (partial frame)`;
  if (cfg.metricsOnly) return { ...base, metrics: meanMetrics(beforeList) };
  return {
    ...base,
    output: out,
    audio: audio ? audio.codec_name : null,
    seconds: Number(seconds.toFixed(1)),
    before: meanMetrics(beforeList),
    after: meanMetrics(afterList),
  };
}

function report(cfg, file, result) {
  if (cfg.json) {
    console.log(JSON.stringify({ input: file, ...result }));
    return;
  }
  const name = path.basename(file);
  if (result.error) return console.log(`✗ ${name}: ${result.error}`);
  if (result.skipped) return console.log(`- ${name}: skipped (${result.skipped}) ${result.output}`);
  const fmt = (m) => (m ? `stripe ${m.stripeScore} / chroma ${m.chromaStd}` : 'n/a');
  if (cfg.metricsOnly) return console.log(`• ${name}: ${fmt(result.metrics)}`);
  const extra = result.type === 'video' ? `, ${result.frames} frames` : '';
  console.log(`✓ ${name} → ${result.output} (${result.seconds}s${extra})`);
  console.log(`    before: ${fmt(result.before)}`);
  console.log(`    after:  ${fmt(result.after)}`);
  if (result.warning) console.log(`    warning: ${result.warning}`);
}

async function main() {
  const cfg = parseCli();
  try {
    await execFileP(FFMPEG, ['-version']);
    await execFileP(FFPROBE, ['-version']);
  } catch {
    fail('ffmpeg/ffprobe not found (put them on PATH or set FFMPEG_PATH / FFPROBE_PATH)');
  }
  const files = await collectInputs(cfg.inputs, cfg.recursive, cfg.suffix);
  if (!files.length) fail('no image or video files found');

  const pool = cfg.metricsOnly ? null : new WorkerPool(cfg.jobs);
  const images = files.filter((f) => IMAGE_EXT.has(path.extname(f).toLowerCase()));
  const videos = files.filter((f) => VIDEO_EXT.has(path.extname(f).toLowerCase()));
  let failed = 0;

  const handle = async (file, fn) => {
    let result;
    try {
      result = await fn(file, cfg, pool);
    } catch (err) {
      failed++;
      result = { error: String(err && err.message || err) };
    }
    report(cfg, file, result);
  };

  // Images: several at once (each is one worker task). Videos: one at a time, all workers.
  let next = 0;
  await Promise.all(Array.from({ length: Math.min(cfg.jobs, images.length) }, async () => {
    while (next < images.length) await handle(images[next++], processImage);
  }));
  for (const v of videos) await handle(v, processVideo);

  if (pool) await pool.close();
  process.exit(failed ? 1 : 0);
}

if (isMainThread) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
