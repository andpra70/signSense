/**
 * Native pure WebGPU WGSL Compute Shader runner for the converted
 * SignSence Residual Landmark MLP (197 -> 384 -> 256 -> res 256 -> 45).
 * Runs directly on navigator.gpu with zero ONNX/WASM overhead.
 */

interface TensorMeta {
  offsetFloats: number;
  length: number;
  shape: number[];
}

interface WGSLManifest {
  architecture: string;
  totalFloats: number;
  tensors: Record<string, TensorMeta>;
}

const WGSL_GEMM_GELU_SHADER = /* wgsl */ `
struct Params {
  inDim: u32,
  outDim: u32,
  useGelu: u32,
  useResidual: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> inputVec: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> residual: array<f32>;
@group(0) @binding(5) var<storage, read_write> outputVec: array<f32>;

// Exact tanh-free Abramowitz & Stegun erf approximation for GELU
fn erfApprox(x: f32) -> f32 {
  let s = select(-1.0, 1.0, x >= 0.0);
  let ax = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * ax);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
  return s * y;
}

fn gelu(x: f32) -> f32 {
  return 0.5 * x * (1.0 + erfApprox(x * 0.7071067811865475));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let o = gid.x;
  if (o >= params.outDim) {
    return;
  }
  let rowOff = o * params.inDim;
  var acc = bias[o];
  for (var i: u32 = 0u; i < params.inDim; i = i + 1u) {
    acc = acc + inputVec[i] * weights[rowOff + i];
  }
  if (params.useGelu == 1u) {
    acc = gelu(acc);
  }
  if (params.useResidual == 1u) {
    acc = acc + residual[o];
  }
  outputVec[o] = acc;
}
`;

export class WgslLandmarkMlp {
  private device: GPUDevice | null = null;
  private pipeline: GPUComputePipeline | null = null;
  private ready = false;
  private isGpu = false;
  private adapterName = '';

  // GPU buffers
  private wBufs: Record<string, GPUBuffer> = {};
  private bBufs: Record<string, GPUBuffer> = {};
  private inputBuf: GPUBuffer | null = null;
  private a0Buf: GPUBuffer | null = null;
  private h1Buf: GPUBuffer | null = null;
  private resBuf: GPUBuffer | null = null;
  private logitsBuf: GPUBuffer | null = null;
  private readBuf: GPUBuffer | null = null;
  private paramBufs: GPUBuffer[] = [];
  private bindGroups: GPUBindGroup[] = [];

  // CPU fallback weights
  private cpuWeights: Float32Array | null = null;
  private manifest: WGSLManifest | null = null;

  get isReady(): boolean {
    return this.ready;
  }

  get usingWebGpu(): boolean {
    return this.isGpu;
  }

  get gpuLabel(): string {
    return this.adapterName || (this.isGpu ? 'WebGPU WGSL' : 'CPU Float32');
  }

  async init(): Promise<boolean> {
    const [manifestResp, binResp] = await Promise.all([
      fetch('/models/signsence_landmarks_wgsl.json'),
      fetch('/models/signsence_landmarks_wgsl.bin'),
    ]);
    if (!manifestResp.ok || !binResp.ok) {
      throw new Error('Impossibile caricare i pesi WGSL del modello Landmark MLP');
    }
    const manifest: WGSLManifest = await manifestResp.json();
    const binBuf = await binResp.arrayBuffer();
    const allWeights = new Float32Array(binBuf);
    this.manifest = manifest;
    this.cpuWeights = allWeights;

    if (typeof navigator !== 'undefined' && 'gpu' in navigator && navigator.gpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (adapter) {
          const info = (adapter as unknown as { info?: { vendor?: string; architecture?: string; description?: string } }).info;
          this.adapterName =
            info?.description ||
            [info?.vendor, info?.architecture].filter(Boolean).join(' ') ||
            'WebGPU Adapter';
          const device = await adapter.requestDevice();
          this.device = device;
          await this.setupGpuPipelines(device, manifest, allWeights);
          this.isGpu = true;
        }
      } catch {
        this.isGpu = false;
      }
    }

    this.ready = true;
    return this.isGpu;
  }

  private async setupGpuPipelines(device: GPUDevice, manifest: WGSLManifest, allWeights: Float32Array) {
    const shader = device.createShaderModule({ code: WGSL_GEMM_GELU_SHADER });
    this.pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: shader, entryPoint: 'main' },
    });

    const createStorage = (arr: Float32Array, usage: GPUBufferUsageFlags) => {
      const buf = device.createBuffer({
        size: Math.max(16, arr.byteLength),
        usage: usage | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(buf, 0, arr.buffer, arr.byteOffset, arr.byteLength);
      return buf;
    };

    const getSlice = (name: string) => {
      const m = manifest.tensors[name];
      return allWeights.subarray(m.offsetFloats, m.offsetFloats + m.length);
    };

    for (const k of ['W0', 'W1', 'W2', 'W3']) {
      this.wBufs[k] = createStorage(getSlice(k), GPUBufferUsage.STORAGE);
    }
    for (const k of ['B0', 'B1', 'B2', 'B3']) {
      this.bBufs[k] = createStorage(getSlice(k), GPUBufferUsage.STORAGE);
    }

    this.inputBuf = device.createBuffer({
      size: 197 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.a0Buf = device.createBuffer({ size: 384 * 4, usage: GPUBufferUsage.STORAGE });
    this.h1Buf = device.createBuffer({ size: 256 * 4, usage: GPUBufferUsage.STORAGE });
    this.resBuf = device.createBuffer({ size: 256 * 4, usage: GPUBufferUsage.STORAGE });
    this.logitsBuf = device.createBuffer({
      size: 45 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.readBuf = device.createBuffer({
      size: 45 * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    const layout = this.pipeline.getBindGroupLayout(0);
    const makeLayer = (
      inDim: number,
      outDim: number,
      useGelu: number,
      useResidual: number,
      inBuf: GPUBuffer,
      wKey: string,
      bKey: string,
      resIn: GPUBuffer,
      outBuf: GPUBuffer,
    ) => {
      const pArr = new Uint32Array([inDim, outDim, useGelu, useResidual]);
      const pBuf = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(pBuf, 0, pArr);
      this.paramBufs.push(pBuf);

      const bg = device.createBindGroup({
        layout,
        entries: [
          { binding: 0, resource: { buffer: pBuf } },
          { binding: 1, resource: { buffer: inBuf } },
          { binding: 2, resource: { buffer: this.wBufs[wKey] } },
          { binding: 3, resource: { buffer: this.bBufs[bKey] } },
          { binding: 4, resource: { buffer: resIn } },
          { binding: 5, resource: { buffer: outBuf } },
        ],
      });
      this.bindGroups.push(bg);
    };

    // Layer 0: 197 -> 384 (GELU)
    makeLayer(197, 384, 1, 0, this.inputBuf, 'W0', 'B0', this.a0Buf, this.a0Buf);
    // Layer 1: 384 -> 256 (GELU) => h1
    makeLayer(384, 256, 1, 0, this.a0Buf, 'W1', 'B1', this.h1Buf, this.h1Buf);
    // Layer 2: 256 -> 256 (GELU + Residual h1) => res
    makeLayer(256, 256, 1, 1, this.h1Buf, 'W2', 'B2', this.h1Buf, this.resBuf);
    // Layer 3: 256 -> 45 (Linear head logits)
    makeLayer(256, 45, 0, 0, this.resBuf, 'W3', 'B3', this.logitsBuf, this.logitsBuf);
  }

  async run(features: Float32Array): Promise<Float32Array> {
    if (!this.ready) throw new Error('WgslLandmarkMlp non inizializzato');
    if (this.isGpu && this.device && this.pipeline && this.inputBuf && this.logitsBuf && this.readBuf) {
      return this.runGpu(features);
    }
    return this.runCpu(features);
  }

  private async runGpu(features: Float32Array): Promise<Float32Array> {
    const device = this.device!;
    device.queue.writeBuffer(this.inputBuf!, 0, features.buffer, features.byteOffset, 197 * 4);

    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipeline!);

    // Dispatch workgroups matching outDim / 64 ceil
    const groups = [Math.ceil(384 / 64), Math.ceil(256 / 64), Math.ceil(256 / 64), Math.ceil(45 / 64)];
    for (let i = 0; i < 4; i++) {
      pass.setBindGroup(0, this.bindGroups[i]);
      pass.dispatchWorkgroups(groups[i]);
    }
    pass.end();
    enc.copyBufferToBuffer(this.logitsBuf!, 0, this.readBuf!, 0, 45 * 4);
    device.queue.submit([enc.finish()]);

    await this.readBuf!.mapAsync(GPUMapMode.READ);
    const mapped = new Float32Array(this.readBuf!.getMappedRange());
    const logits = mapped.slice();
    this.readBuf!.unmap();

    return softmax(logits);
  }

  runCpu(features: Float32Array): Float32Array {
    const wAll = this.cpuWeights!;
    const man = this.manifest!;
    const slice = (name: string) => {
      const m = man.tensors[name];
      return wAll.subarray(m.offsetFloats, m.offsetFloats + m.length);
    };

    const gemm = (x: Float32Array, w: Float32Array, b: Float32Array, inD: number, outD: number, useGelu: boolean, res?: Float32Array) => {
      const out = new Float32Array(outD);
      for (let o = 0; o < outD; o++) {
        let acc = b[o];
        const off = o * inD;
        for (let i = 0; i < inD; i++) acc += x[i] * w[off + i];
        if (useGelu) acc = geluCpu(acc);
        if (res) acc += res[o];
        out[o] = acc;
      }
      return out;
    };

    const a0 = gemm(features, slice('W0'), slice('B0'), 197, 384, true);
    const h1 = gemm(a0, slice('W1'), slice('B1'), 384, 256, true);
    const res = gemm(h1, slice('W2'), slice('B2'), 256, 256, true, h1);
    const logits = gemm(res, slice('W3'), slice('B3'), 256, 45, false);
    return softmax(logits);
  }

  dispose() {
    for (const b of Object.values(this.wBufs)) b.destroy();
    for (const b of Object.values(this.bBufs)) b.destroy();
    for (const b of this.paramBufs) b.destroy();
    this.inputBuf?.destroy();
    this.a0Buf?.destroy();
    this.h1Buf?.destroy();
    this.resBuf?.destroy();
    this.logitsBuf?.destroy();
    this.readBuf?.destroy();
    this.device = null;
    this.ready = false;
  }
}

function geluCpu(x: number): number {
  const s = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
  return 0.5 * x * (1 + s * y);
}

function softmax(logits: Float32Array): Float32Array {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  const out = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - max);
    out[i] = e;
    sum += e;
  }
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}
