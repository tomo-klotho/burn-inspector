import {
  runBilateralCpu,
  flattenConnectedBackground,
  computeBurnMetrics,
} from './compute-core.mjs';
import { SHADER_CODE, WORKGROUP_SIZE } from './gpu-shader.mjs';

const DEFAULT_MAX_BINDING_BYTES = 128 * 1024 * 1024;

let gpu = undefined; // undefined until first run, null when fallen back to CPU
let queue = Promise.resolve();

self.addEventListener('message', ({ data }) => {
  const { jobId, rgbaBuffer, width, height, options } = data;
  queue = queue
    .then(() => processJob(jobId, new Uint8ClampedArray(rgbaBuffer), width, height, options))
    .catch((err) => {
      self.postMessage({ jobId, error: err?.message || String(err) });
    });
});

async function createGpuDevice({ largeBuffers = false, neededBytes = 0 } = {}) {
  if (!('gpu' in navigator)) return null;
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return null;

    const requiredLimits = {};
    if (largeBuffers) {
      requiredLimits.maxBufferSize = Math.min(neededBytes, adapter.limits.maxBufferSize);
      requiredLimits.maxStorageBufferBindingSize = Math.min(
        neededBytes,
        adapter.limits.maxStorageBufferBindingSize
      );
    }
    const device = await adapter.requestDevice({
      requiredFeatures: [],
      requiredLimits,
    });
    return device;
  } catch {
    return null;
  }
}

async function setUpGpu(pixelCount) {
  const bytes = pixelCount * 4;
  const device = await createGpuDevice({
    largeBuffers: bytes > DEFAULT_MAX_BINDING_BYTES,
    neededBytes: bytes,
  });
  if (!device) return null;

  let fallbackActive = false;
  const useFallback = () => {
    if (fallbackActive) return null;
    fallbackActive = true;
    try {
      device.destroy();
    } catch {
      // Ignore destroy errors
    }
    if (gpu?.device === device) gpu = null;
    return null;
  };

  device.addEventListener('uncapturederror', () => {
    if (gpu?.device === device) useFallback();
  });
  device.lost.then((info) => {
    if (info.reason !== 'destroyed' && gpu?.device === device) useFallback();
  });

  let pipeline;
  try {
    const module = device.createShaderModule({ code: SHADER_CODE });
    pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
  } catch {
    return useFallback();
  }

  const state = {
    device,
    pipeline,
    count: 0,
    buffers: null,
    bindGroup: null,
    useFallback,
    async allocate(newCount) {
      const bSize = newCount * 4;
      const maxBytes = Math.min(
        device.limits.maxBufferSize,
        device.limits.maxStorageBufferBindingSize
      );
      if (bSize > maxBytes) return false;

      if (state.buffers) {
        Object.values(state.buffers).forEach((b) => b.destroy());
        state.buffers = null;
      }

      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('validation');

      const paramsBuf = device.createBuffer({
        size: 48,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      const srcBuf = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      const cleanBuf = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const boostBuf = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const mapBuf = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const stageClean = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      const stageBoost = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      const stageMap = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });

      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramsBuf } },
          { binding: 1, resource: { buffer: srcBuf } },
          { binding: 2, resource: { buffer: cleanBuf } },
          { binding: 3, resource: { buffer: boostBuf } },
          { binding: 4, resource: { buffer: mapBuf } },
        ],
      });

      const valErr = await device.popErrorScope();
      const oomErr = await device.popErrorScope();
      if (valErr || oomErr) {
        [paramsBuf, srcBuf, cleanBuf, boostBuf, mapBuf, stageClean, stageBoost, stageMap].forEach(
          (b) => b.destroy()
        );
        return false;
      }

      state.count = newCount;
      state.buffers = {
        paramsBuf,
        srcBuf,
        cleanBuf,
        boostBuf,
        mapBuf,
        stageClean,
        stageBoost,
        stageMap,
      };
      state.bindGroup = bindGroup;
      return true;
    },
    workgroupCounts(count) {
      const groups = Math.ceil(count / WORKGROUP_SIZE);
      const groupsX = Math.min(groups, device.limits.maxComputeWorkgroupsPerDimension);
      return [groupsX, Math.ceil(groups / groupsX)];
    },
    async run(srcRgba, width, height, options) {
      const {
        radius = 32,
        stride = 4,
        lumaSigma = 5.5,
        chromaSigma = 5.5,
        lumaBoost = 14.0,
        chromaBoost = 24.0,
        dither = true,
        passes = 1,
        cleanOnly = false,
      } = options;

      const totalPasses = Math.max(1, Math.min(3, Math.round(passes)));
      const count = width * height;
      const bSize = count * 4;
      const spatialSigma = radius * 0.7;

      const paramBufData = new ArrayBuffer(48);
      const u32 = new Uint32Array(paramBufData);
      const i32 = new Int32Array(paramBufData);
      const f32 = new Float32Array(paramBufData);
      u32[0] = width;
      u32[1] = height;
      u32[2] = count;
      i32[3] = radius;
      i32[4] = stride;
      u32[5] = dither ? 1 : 0;
      f32[6] = 1.0 / (2.0 * lumaSigma * lumaSigma);
      f32[7] = 1.0 / (2.0 * chromaSigma * chromaSigma);
      f32[8] = 1.0 / (2.0 * spatialSigma * spatialSigma);
      f32[9] = lumaBoost;
      f32[10] = chromaBoost;
      f32[11] = 0.0;

      const { paramsBuf, srcBuf, cleanBuf, boostBuf, mapBuf, stageClean, stageBoost, stageMap } =
        state.buffers;

      device.queue.writeBuffer(paramsBuf, 0, paramBufData);
      device.queue.writeBuffer(
        srcBuf,
        0,
        new Uint32Array(srcRgba.buffer, srcRgba.byteOffset, count)
      );

      const wgCounts = state.workgroupCounts(count);
      device.pushErrorScope('validation');
      const encoder = device.createCommandEncoder();

      // Pass 1 (also captures original-source boost & map views)
      {
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, state.bindGroup);
        pass.dispatchWorkgroups(...wgCounts);
        pass.end();
      }

      if (!cleanOnly) {
        encoder.copyBufferToBuffer(boostBuf, 0, stageBoost, 0, bSize);
        encoder.copyBufferToBuffer(mapBuf, 0, stageMap, 0, bSize);
      }

      // Optional iterative passes directly in GPU VRAM (zero CPU round-trip)
      for (let p = 2; p <= totalPasses; p++) {
        encoder.copyBufferToBuffer(cleanBuf, 0, srcBuf, 0, bSize);
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, state.bindGroup);
        pass.dispatchWorkgroups(...wgCounts);
        pass.end();
      }

      encoder.copyBufferToBuffer(cleanBuf, 0, stageClean, 0, bSize);
      device.queue.submit([encoder.finish()]);

      const submitErr = await device.popErrorScope();
      if (submitErr) throw new Error('WebGPU validation failed');

      if (cleanOnly) {
        await stageClean.mapAsync(GPUMapMode.READ);
        const cleanedRgba = new Uint8ClampedArray(stageClean.getMappedRange().slice(0));
        stageClean.unmap();
        return { cleanedRgba };
      }

      await Promise.all([
        stageClean.mapAsync(GPUMapMode.READ),
        stageBoost.mapAsync(GPUMapMode.READ),
        stageMap.mapAsync(GPUMapMode.READ),
      ]);

      const cleanedRgba = new Uint8ClampedArray(stageClean.getMappedRange().slice(0));
      const naturalBoostRgba = new Uint8ClampedArray(stageBoost.getMappedRange().slice(0));
      const isolatedMapRgba = new Uint8ClampedArray(stageMap.getMappedRange().slice(0));
      stageClean.unmap();
      stageBoost.unmap();
      stageMap.unmap();

      return { cleanedRgba, naturalBoostRgba, isolatedMapRgba };
    },
  };

  if (!(await state.allocate(pixelCount))) {
    return useFallback();
  }
  return state;
}

async function processJob(jobId, srcRgba, width, height, options = {}) {
  const t0 = performance.now();
  const pixelCount = width * height;
  const cleanOnly = Boolean(options.cleanOnly);

  if (gpu === undefined) {
    gpu = await setUpGpu(pixelCount);
  } else if (gpu && gpu.count !== pixelCount) {
    const ok = await gpu.allocate(pixelCount);
    if (!ok) {
      gpu.useFallback();
      gpu = null;
    }
  }

  let out = null;
  let backend = 'CPU Worker';

  if (gpu) {
    try {
      const gpuRes = await gpu.run(srcRgba, width, height, options);
      let cleanedRgba = gpuRes.cleanedRgba;
      if (options.flattenBg) {
        cleanedRgba = flattenConnectedBackground(
          cleanedRgba,
          width,
          height,
          options.bgTolerance ?? 16
        );
      }
      if (cleanOnly) {
        out = { cleanedRgba };
      } else {
        out = {
          cleanedRgba,
          naturalBoostRgba: gpuRes.naturalBoostRgba,
          isolatedMapRgba: gpuRes.isolatedMapRgba,
          beforeMetrics: computeBurnMetrics(srcRgba, width, height),
          afterMetrics: computeBurnMetrics(cleanedRgba, width, height),
        };
      }
      backend = 'WebGPU Compute';
    } catch {
      gpu?.useFallback();
      gpu = null;
    }
  }

  if (!out) {
    out = runBilateralCpu(srcRgba, width, height, options);
    backend = 'CPU Worker';
  }

  const elapsedMs = Math.round(performance.now() - t0);
  if (cleanOnly) {
    self.postMessage(
      {
        jobId,
        backend,
        elapsedMs,
        cleanedBuffer: out.cleanedRgba.buffer,
      },
      [out.cleanedRgba.buffer]
    );
    return;
  }

  self.postMessage(
    {
      jobId,
      backend,
      elapsedMs,
      cleanedBuffer: out.cleanedRgba.buffer,
      naturalBoostBuffer: out.naturalBoostRgba.buffer,
      isolatedMapBuffer: out.isolatedMapRgba.buffer,
      beforeMetrics: out.beforeMetrics,
      afterMetrics: out.afterMetrics,
    },
    [
      out.cleanedRgba.buffer,
      out.naturalBoostRgba.buffer,
      out.isolatedMapRgba.buffer,
    ]
  );
}
