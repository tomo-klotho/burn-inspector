// WGSL compute shader shared by the browser worker (compute-worker.mjs) and the CLI (cli/burn-cli.mjs).
export const WORKGROUP_SIZE = 64;

export const SHADER_CODE = /* wgsl */ `
struct Params {
  width: u32,
  height: u32,
  count: u32,
  radius: i32,
  stride: i32,
  dither: u32,
  inv2L2: f32,
  inv2C2: f32,
  inv2S2: f32,
  lumaBoost: f32,
  chromaBoost: f32,
  pad0: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> srcPacked: array<u32>;
@group(0) @binding(2) var<storage, read_write> cleanPacked: array<u32>;
@group(0) @binding(3) var<storage, read_write> boostPacked: array<u32>;
@group(0) @binding(4) var<storage, read_write> mapPacked: array<u32>;

fn unpackRgb(p: u32) -> vec3f {
  return vec3f(
    f32(p & 0xffu),
    f32((p >> 8u) & 0xffu),
    f32((p >> 16u) & 0xffu)
  );
}

fn packRgba(rgb: vec3f, a: u32) -> u32 {
  let c = vec3u(clamp(round(rgb), vec3f(0.0), vec3f(255.0)));
  return c.x | (c.y << 8u) | (c.z << 16u) | (a << 24u);
}

fn rgbToYCbCr(rgb: vec3f) -> vec3f {
  let y  =  0.299 * rgb.x + 0.587 * rgb.y + 0.114 * rgb.z;
  let cb = -0.168736 * rgb.x - 0.331264 * rgb.y + 0.5 * rgb.z + 128.0;
  let cr =  0.5 * rgb.x - 0.418688 * rgb.y - 0.081312 * rgb.z + 128.0;
  return vec3f(y, cb, cr);
}

fn yCbCrToRgb(ycc: vec3f) -> vec3f {
  let cb = ycc.y - 128.0;
  let cr = ycc.z - 128.0;
  return vec3f(
    ycc.x + 1.402 * cr,
    ycc.x - 0.344136 * cb - 0.714136 * cr,
    ycc.x + 1.772 * cb
  );
}

fn reflectCoord(c: i32, limit: i32) -> u32 {
  var v = c;
  if (v < 0) { v = -v; }
  else if (v >= limit) { v = 2 * limit - 2 - v; }
  return u32(clamp(v, 0, limit - 1));
}

fn hash01(x: u32, y: u32, ch: u32) -> f32 {
  var h = x * 374761393u + y * 668265263u + ch * 1442695041u;
  h = (h ^ (h >> 13u)) * 1274126177u;
  h = h ^ (h >> 16u);
  return f32(h) / 4294967296.0;
}

fn sampleSmooth3x3(cx: i32, cy: i32, w: i32, h: i32) -> vec3f {
  var sum = vec3f(0.0);
  for (var dy = -1; dy <= 1; dy++) {
    let yy = u32(clamp(cy + dy, 0, h - 1));
    let wy = select(1.0, 2.0, dy == 0);
    for (var dx = -1; dx <= 1; dx++) {
      let xx = u32(clamp(cx + dx, 0, w - 1));
      let wx = select(1.0, 2.0, dx == 0);
      sum += rgbToYCbCr(unpackRgb(srcPacked[yy * u32(w) + xx])) * (wx * wy);
    }
  }
  return sum * 0.0625;
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let idx = id.x + id.y * groups.x * ${WORKGROUP_SIZE}u;
  if (idx >= params.count) { return; }

  let w = i32(params.width);
  let h = i32(params.height);
  let x = i32(idx % params.width);
  let y = i32(idx / params.width);

  let rawPacked = srcPacked[idx];
  let alpha = (rawPacked >> 24u) & 0xffu;
  let cYcc = rgbToYCbCr(unpackRgb(rawPacked));

  var yMin = 255.0;
  var yMax = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    let yy = u32(clamp(y + dy, 0, h - 1));
    for (var dx = -1; dx <= 1; dx++) {
      let xx = u32(clamp(x + dx, 0, w - 1));
      let lum = rgbToYCbCr(unpackRgb(srcPacked[yy * params.width + xx])).x;
      yMin = min(yMin, lum);
      yMax = max(yMax, lum);
    }
  }
  let edgeProtect = clamp((yMax - yMin - 8.0) / 10.0, 0.0, 1.0);

  var acc = vec3f(0.0);
  var wSum = 0.0;
  let rad = params.radius;
  let st = max(1, params.stride);

  for (var dy = -rad; dy <= rad; dy += st) {
    let ny = reflectCoord(y + dy, h);
    let rowBase = ny * params.width;
    for (var dx = -rad; dx <= rad; dx += st) {
      let nx = reflectCoord(x + dx, w);
      let nYcc = rgbToYCbCr(unpackRgb(srcPacked[rowBase + nx]));
      let dY = nYcc.x - cYcc.x;
      let dCb = nYcc.y - cYcc.y;
      let dCr = nYcc.z - cYcc.z;
      let expo = -(dY * dY) * params.inv2L2 - (dCb * dCb + dCr * dCr) * params.inv2C2;
      if (expo > -14.0) {
        let sw = exp(-f32(dx * dx + dy * dy) * params.inv2S2);
        let wt = sw * exp(expo);
        acc += nYcc * wt;
        wSum += wt;
      }
    }
  }

  let baseYcc = select(cYcc, acc / max(wSum, 1e-8), wSum > 1e-8);
  let finYcc = mix(baseYcc, cYcc, edgeProtect);
  var cleanRgb = yCbCrToRgb(finYcc);

  if (params.dither == 1u && edgeProtect < 0.5) {
    let ux = u32(x);
    let uy = u32(y);
    cleanRgb.x += (hash01(ux, uy, 0u) - hash01(ux, uy, 3u)) * 0.45;
    cleanRgb.y += (hash01(ux, uy, 1u) - hash01(ux, uy, 4u)) * 0.45;
    cleanRgb.z += (hash01(ux, uy, 2u) - hash01(ux, uy, 5u)) * 0.45;
  }
  cleanPacked[idx] = packRgba(cleanRgb, alpha);

  let sYcc = sampleSmooth3x3(x, y, w, h);
  let res = sYcc - baseYcc;

  let bstYcc = vec3f(
    baseYcc.x + res.x * params.lumaBoost,
    baseYcc.y + res.y * params.chromaBoost,
    baseYcc.z + res.z * params.chromaBoost
  );
  boostPacked[idx] = packRgba(yCbCrToRgb(bstYcc), alpha);

  let mapYcc = vec3f(
    128.0 + (cYcc.x - 128.0) * 0.18 + res.x * (params.lumaBoost * 1.15),
    128.0 + res.y * (params.chromaBoost * 1.15),
    128.0 + res.z * (params.chromaBoost * 1.15)
  );
  mapPacked[idx] = packRgba(yCbCrToRgb(mapYcc), alpha);
}
`;
