import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import { CLASS_NAMES } from './gestures';
import {
  CropBox,
  HandednessCategory,
  Landmark3D,
  applyHandCountMask,
  computeHandCropBox,
  extractLandmarkFeatures,
  filterValidHands,
  fuseProbabilities,
} from './landmarkFeatures';
import { WgslLandmarkMlp } from './wgslLandmarkMlp';

export type InferenceMode = 'hybrid' | 'landmarks' | 'cnn';
export type ComputeBackendChoice = 'webgpu' | 'wgsl' | 'wasm';

export interface PredictionCandidate {
  index: number;
  label: string;
  confidence: number;
}

export interface InferenceTimings {
  landmarkerMs: number;
  landmarkMlpMs: number;
  mobilenetMs: number;
  totalMs: number;
}

export interface FramePrediction {
  label: string | null;
  confidence: number;
  uncertain: boolean;
  handsDetected: number;
  top3: PredictionCandidate[];
  rawProbs: Float32Array | null;
  lmTop1: PredictionCandidate | null;
  cnnTop1: PredictionCandidate | null;
  hands: Landmark3D[][];
  handedness: HandednessCategory[][];
  cropBox: CropBox | null;
  timings: InferenceTimings;
  activeBackendLabel: string;
}

export interface EngineCapabilities {
  hasWebGpu: boolean;
  adapterDescription: string;
  ortLandmarksEP: string;
  ortCnnEP: string;
  mediapipeDelegate: string;
  wgslAvailable: boolean;
}

export interface BenchmarkResult {
  landmarkWgslMs: number | null;
  landmarkOrtMs: number | null;
  landmarkCpuMs: number;
  cnnOrtMs: number | null;
  activeOrtEp: string;
  runs: number;
  timestamp: string;
}

type OrtModule = typeof import('onnxruntime-web');
type OrtSession = import('onnxruntime-web').InferenceSession;

export class SignSenceEngine {
  private ort: OrtModule | null = null;
  private landmarker: HandLandmarker | null = null;
  private landmarkerMode: 'IMAGE' | 'VIDEO' = 'VIDEO';
  private lmSession: OrtSession | null = null;
  private cnnSession: OrtSession | null = null;
  private wgslMlp = new WgslLandmarkMlp();

  private offscreenCanvas: HTMLCanvasElement;
  private offscreenCtx: CanvasRenderingContext2D;
  private cnnInputBuffer = new Float32Array(1 * 3 * 224 * 224);

  private initialized = false;
  private caps: EngineCapabilities = {
    hasWebGpu: false,
    adapterDescription: 'Rilevamento…',
    ortLandmarksEP: 'non caricato',
    ortCnnEP: 'non caricato',
    mediapipeDelegate: 'non caricato',
    wgslAvailable: false,
  };

  constructor() {
    this.offscreenCanvas = document.createElement('canvas');
    this.offscreenCanvas.width = 224;
    this.offscreenCanvas.height = 224;
    const ctx = this.offscreenCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Canvas 2D non disponibile');
    this.offscreenCtx = ctx;
  }

  get isReady(): boolean {
    return this.initialized;
  }

  get capabilities(): EngineCapabilities {
    return this.caps;
  }

  async init(onProgress?: (msg: string) => void): Promise<EngineCapabilities> {
    if (this.initialized) return this.caps;

    onProgress?.('Controllo supporto WebGPU hardware…');
    let hasWebGpu = false;
    let adapterDescription = 'Non disponibile nel browser';
    if (typeof navigator !== 'undefined' && 'gpu' in navigator && navigator.gpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (adapter) {
          hasWebGpu = true;
          const info = (adapter as unknown as { info?: { vendor?: string; architecture?: string; description?: string } }).info;
          adapterDescription =
            info?.description ||
            [info?.vendor, info?.architecture].filter(Boolean).join(' ') ||
            'GPU compatibile WebGPU';
        }
      } catch {
        hasWebGpu = false;
      }
    }

    onProgress?.('Caricamento runtime ONNX WebGPU locale…');
    const ort = await import('onnxruntime-web');
    ort.env.wasm.wasmPaths = `${window.location.origin}/ort/`;
    // Multi-threading requires COOP/COEP headers; keep single-threaded fallback safe for iframes
    ort.env.wasm.numThreads = 1;
    this.ort = ort;

    onProgress?.('Caricamento shader WGSL nativi (Landmark MLP)…');
    let wgslAvailable = false;
    try {
      wgslAvailable = await this.wgslMlp.init();
    } catch {
      wgslAvailable = false;
    }

    onProgress?.('Caricamento modello Landmark MLP ONNX…');
    const { session: lmSess, ep: lmEp } = await this.createOrtSession(
      '/models/signsence_landmarks.onnx',
      hasWebGpu,
    );
    this.lmSession = lmSess;

    onProgress?.('Caricamento modello MobileNetV2 ONNX (8,65 MB)…');
    const { session: cnnSess, ep: cnnEp } = await this.createOrtSession(
      '/models/signsence_mobilenetv2.onnx',
      hasWebGpu,
    );
    this.cnnSession = cnnSess;

    onProgress?.('Avvio MediaPipe HandLandmarker (21 punti)…');
    const vision = await FilesetResolver.forVisionTasks('/mediapipe/wasm');
    let delegate: 'GPU' | 'CPU' = 'GPU';
    try {
      this.landmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: '/models/hand_landmarker.task',
          delegate: 'GPU',
        },
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: 0.45,
        minHandPresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
      });
    } catch {
      delegate = 'CPU';
      this.landmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: '/models/hand_landmarker.task',
          delegate: 'CPU',
        },
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: 0.45,
        minHandPresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
      });
    }
    this.landmarkerMode = 'VIDEO';

    this.caps = {
      hasWebGpu,
      adapterDescription,
      ortLandmarksEP: lmEp,
      ortCnnEP: cnnEp,
      mediapipeDelegate: delegate,
      wgslAvailable,
    };
    this.initialized = true;
    onProgress?.('Motori WebGPU pronti.');
    return this.caps;
  }

  private async createOrtSession(
    url: string,
    tryWebGpu: boolean,
  ): Promise<{ session: OrtSession; ep: string }> {
    const ort = this.ort!;
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`Download fallito: ${url}`);
    const modelBytes = new Uint8Array(await resp.arrayBuffer());

    if (tryWebGpu) {
      try {
        const session = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ['webgpu'],
          graphOptimizationLevel: 'all',
        });
        return { session, ep: 'webgpu' };
      } catch {
        // Graceful fallback to WASM
      }
    }

    const session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    return { session, ep: 'wasm' };
  }

  private async ensureLandmarkerMode(mode: 'IMAGE' | 'VIDEO') {
    if (!this.landmarker || this.landmarkerMode === mode) return;
    await this.landmarker.setOptions({ runningMode: mode });
    this.landmarkerMode = mode;
  }

  /**
   * Preprocess cropped hand image into NCHW [1, 3, 224, 224] Float32 in [0, 1].
   */
  private extractCropTensor(
    source: HTMLVideoElement | HTMLCanvasElement | HTMLImageElement,
    srcW: number,
    srcH: number,
    cropBox: CropBox | null,
    mirror: boolean,
  ): Float32Array {
    let sx = 0;
    let sy = 0;
    let sw = srcW;
    let sh = srcH;
    if (cropBox) {
      sx = cropBox.x1;
      sy = cropBox.y1;
      sw = Math.max(1, cropBox.x2 - cropBox.x1);
      sh = Math.max(1, cropBox.y2 - cropBox.y1);
    } else {
      const side = Math.min(srcW, srcH);
      sx = Math.floor((srcW - side) / 2);
      sy = Math.floor((srcH - side) / 2);
      sw = side;
      sh = side;
    }

    const ctx = this.offscreenCtx;
    ctx.save();
    ctx.clearRect(0, 0, 224, 224);
    if (mirror) {
      // Crop is computed in display (mirrored) coords; flip source draw properly
      ctx.translate(224, 0);
      ctx.scale(-1, 1);
      const unmirroredSx = srcW - (sx + sw);
      ctx.drawImage(source, unmirroredSx, sy, sw, sh, 0, 0, 224, 224);
    } else {
      ctx.drawImage(source, sx, sy, sw, sh, 0, 0, 224, 224);
    }
    ctx.restore();

    const imgData = ctx.getImageData(0, 0, 224, 224).data;
    const planeSize = 224 * 224;
    const buf = this.cnnInputBuffer;
    const inv255 = 1 / 255;
    for (let i = 0; i < planeSize; i++) {
      const p = i * 4;
      buf[i] = imgData[p] * inv255;
      buf[planeSize + i] = imgData[p + 1] * inv255;
      buf[planeSize * 2 + i] = imgData[p + 2] * inv255;
    }
    return buf;
  }

  private async inferLandmarkMlp(
    features: Float32Array,
    backend: ComputeBackendChoice,
  ): Promise<{ probs: Float32Array; backendUsed: string }> {
    if (backend === 'wgsl' && this.wgslMlp.isReady) {
      const probs = await this.wgslMlp.run(features);
      return { probs, backendUsed: this.wgslMlp.usingWebGpu ? 'WGSL Compute' : 'CPU Float32' };
    }
    if (backend === 'wasm') {
      return { probs: this.wgslMlp.runCpu(features), backendUsed: 'WASM/CPU' };
    }
    // Default 'webgpu' -> prefer ONNX WebGPU session
    if (this.lmSession && this.ort) {
      const t = new this.ort.Tensor('float32', features, [1, 197]);
      const out = await this.lmSession.run({ features: t });
      return {
        probs: new Float32Array(out.probabilities.data as Float32Array),
        backendUsed: this.caps.ortLandmarksEP === 'webgpu' ? 'ONNX WebGPU' : 'ONNX WASM',
      };
    }
    return { probs: await this.wgslMlp.run(features), backendUsed: 'WGSL Compute' };
  }

  private async inferCnn(tensorData: Float32Array): Promise<{ probs: Float32Array; backendUsed: string }> {
    if (!this.cnnSession || !this.ort) {
      throw new Error('MobileNetV2 non inizializzato');
    }
    const t = new this.ort.Tensor('float32', tensorData, [1, 3, 224, 224]);
    const out = await this.cnnSession.run({ image: t });
    return {
      probs: new Float32Array(out.probabilities.data as Float32Array),
      backendUsed: this.caps.ortCnnEP === 'webgpu' ? 'ONNX WebGPU' : 'ONNX WASM',
    };
  }

  async predictVideoFrame(
    video: HTMLVideoElement,
    timestampMs: number,
    options: {
      mode: InferenceMode;
      backend: ComputeBackendChoice;
      threshold: number;
      landmarkWeight: number;
      mirror: boolean;
    },
  ): Promise<FramePrediction> {
    if (!this.initialized || !this.landmarker) {
      throw new Error('Motore non inizializzato');
    }
    await this.ensureLandmarkerMode('VIDEO');
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (vw === 0 || vh === 0) {
      return emptyPrediction('In attesa video');
    }

    const tStart = performance.now();
    const mpRes = this.landmarker.detectForVideo(video, timestampMs);
    const landmarkerMs = performance.now() - tStart;

    return this.processDetection(mpRes, video, vw, vh, landmarkerMs, options);
  }

  async predictStaticImage(
    img: HTMLCanvasElement | HTMLImageElement,
    options: {
      mode: InferenceMode;
      backend: ComputeBackendChoice;
      threshold: number;
      landmarkWeight: number;
    },
  ): Promise<FramePrediction> {
    if (!this.initialized || !this.landmarker) {
      throw new Error('Motore non inizializzato');
    }
    await this.ensureLandmarkerMode('IMAGE');
    const iw = img instanceof HTMLCanvasElement ? img.width : img.naturalWidth;
    const ih = img instanceof HTMLCanvasElement ? img.height : img.naturalHeight;

    const tStart = performance.now();
    const mpRes = this.landmarker.detect(img);
    const landmarkerMs = performance.now() - tStart;

    return this.processDetection(mpRes, img, iw, ih, landmarkerMs, {
      ...options,
      mirror: false,
    });
  }

  private async processDetection(
    mpRes: ReturnType<HandLandmarker['detect']>,
    source: HTMLVideoElement | HTMLCanvasElement | HTMLImageElement,
    srcW: number,
    srcH: number,
    landmarkerMs: number,
    options: {
      mode: InferenceMode;
      backend: ComputeBackendChoice;
      threshold: number;
      landmarkWeight: number;
      mirror: boolean;
    },
  ): Promise<FramePrediction> {
    const tTotalStart = performance.now();
    const rawHands = mpRes.landmarks?.map((hand) =>
      hand.map((p) => ({
        x: options.mirror ? 1 - p.x : p.x,
        y: p.y,
        z: p.z,
      })),
    );
    const rawHanded = mpRes.handedness?.map((arr) =>
      arr.map((c) => ({
        score: c.score ?? 1,
        categoryName: c.categoryName ?? '',
      })),
    );

    const { hands, handedness } = filterValidHands(rawHands, rawHanded);
    const nHands = hands.length;
    const cropBox = computeHandCropBox(hands, srcW, srcH);

    // If no hand is detected and we aren't running CNN-only, return early
    if (nHands === 0 && options.mode !== 'cnn') {
      return {
        ...emptyPrediction(this.resolveBackendLabel(options.backend)),
        timings: {
          landmarkerMs,
          landmarkMlpMs: 0,
          mobilenetMs: 0,
          totalMs: landmarkerMs + (performance.now() - tTotalStart),
        },
      };
    }

    let lmProbs: Float32Array | null = null;
    let cnnProbs: Float32Array | null = null;
    let landmarkMlpMs = 0;
    let mobilenetMs = 0;
    let activeBackendLabel = this.resolveBackendLabel(options.backend);

    if ((options.mode === 'hybrid' || options.mode === 'landmarks') && nHands > 0) {
      const t0 = performance.now();
      const feat = extractLandmarkFeatures(hands, handedness, srcW, srcH);
      const res = await this.inferLandmarkMlp(feat, options.backend);
      lmProbs = res.probs;
      activeBackendLabel = res.backendUsed;
      landmarkMlpMs = performance.now() - t0;
    }

    if (options.mode === 'hybrid' || options.mode === 'cnn') {
      const t0 = performance.now();
      const tensor = this.extractCropTensor(source, srcW, srcH, cropBox, options.mirror);
      const res = await this.inferCnn(tensor);
      cnnProbs = res.probs;
      if (options.mode === 'cnn') activeBackendLabel = res.backendUsed;
      mobilenetMs = performance.now() - t0;
    }

    let finalProbs: Float32Array;
    if (options.mode === 'landmarks' && lmProbs) {
      finalProbs = applyHandCountMask(lmProbs, nHands);
    } else if (options.mode === 'cnn' && cnnProbs) {
      finalProbs = applyHandCountMask(cnnProbs, nHands);
    } else if (lmProbs && cnnProbs) {
      finalProbs = fuseProbabilities(lmProbs, cnnProbs, nHands, options.landmarkWeight);
    } else if (cnnProbs) {
      finalProbs = applyHandCountMask(cnnProbs, nHands);
    } else {
      return emptyPrediction(activeBackendLabel);
    }

    const top3 = getTopK(finalProbs, 3);
    const lmTop1 = lmProbs ? getTopK(applyHandCountMask(lmProbs, nHands), 1)[0] : null;
    const cnnTop1 = cnnProbs ? getTopK(applyHandCountMask(cnnProbs, nHands), 1)[0] : null;
    const best = top3[0];
    const totalMs = landmarkerMs + (performance.now() - tTotalStart);

    return {
      label: best.label,
      confidence: best.confidence,
      uncertain: best.confidence < options.threshold,
      handsDetected: nHands,
      top3,
      rawProbs: finalProbs,
      lmTop1,
      cnnTop1,
      hands,
      handedness,
      cropBox,
      timings: {
        landmarkerMs,
        landmarkMlpMs,
        mobilenetMs,
        totalMs,
      },
      activeBackendLabel,
    };
  }

  private resolveBackendLabel(choice: ComputeBackendChoice): string {
    if (choice === 'wgsl') return this.wgslMlp.usingWebGpu ? 'WGSL Compute' : 'CPU Float32';
    if (choice === 'wasm') return 'WASM/CPU';
    return this.caps.ortCnnEP === 'webgpu' ? 'ONNX WebGPU' : 'ONNX WASM';
  }

  async runBenchmark(runs = 10): Promise<BenchmarkResult> {
    if (!this.initialized) throw new Error('Motore non inizializzato');
    const feat = new Float32Array(197);
    for (let i = 0; i < 197; i++) feat[i] = Math.sin(i * 0.37) * 0.6;
    const img = new Float32Array(1 * 3 * 224 * 224);
    for (let i = 0; i < img.length; i += 4) img[i] = 0.45;

    // 1. CPU Float32 baseline
    this.wgslMlp.runCpu(feat);
    const tCpu = performance.now();
    for (let i = 0; i < runs; i++) this.wgslMlp.runCpu(feat);
    const landmarkCpuMs = (performance.now() - tCpu) / runs;

    // 2. Native WGSL Compute Shader (if GPU available)
    let landmarkWgslMs: number | null = null;
    if (this.wgslMlp.usingWebGpu) {
      await this.wgslMlp.run(feat);
      const tWgsl = performance.now();
      for (let i = 0; i < runs; i++) await this.wgslMlp.run(feat);
      landmarkWgslMs = (performance.now() - tWgsl) / runs;
    }

    // 3. ONNX Landmark MLP
    let landmarkOrtMs: number | null = null;
    if (this.lmSession && this.ort) {
      const t = new this.ort.Tensor('float32', feat, [1, 197]);
      await this.lmSession.run({ features: t });
      const tOrt = performance.now();
      for (let i = 0; i < runs; i++) await this.lmSession.run({ features: t });
      landmarkOrtMs = (performance.now() - tOrt) / runs;
    }

    // 4. ONNX MobileNetV2 CNN
    let cnnOrtMs: number | null = null;
    if (this.cnnSession && this.ort) {
      const cnnRuns = Math.min(runs, 5);
      const t = new this.ort.Tensor('float32', img, [1, 3, 224, 224]);
      await this.cnnSession.run({ image: t });
      const tCnn = performance.now();
      for (let i = 0; i < cnnRuns; i++) await this.cnnSession.run({ image: t });
      cnnOrtMs = (performance.now() - tCnn) / cnnRuns;
    }

    return {
      landmarkWgslMs,
      landmarkOrtMs,
      landmarkCpuMs,
      cnnOrtMs,
      activeOrtEp: this.caps.ortCnnEP,
      runs,
      timestamp: new Date().toLocaleTimeString('it-IT'),
    };
  }

  dispose() {
    this.landmarker?.close();
    this.wgslMlp.dispose();
    this.lmSession?.release().catch(() => {});
    this.cnnSession?.release().catch(() => {});
    this.initialized = false;
  }
}

export function getTopK(probs: Float32Array, k: number): PredictionCandidate[] {
  const arr = Array.from({ length: probs.length }, (_, i) => ({
    index: i,
    label: CLASS_NAMES[i],
    confidence: probs[i],
  }));
  arr.sort((a, b) => b.confidence - a.confidence);
  return arr.slice(0, k);
}

function emptyPrediction(backendLabel: string): FramePrediction {
  return {
    label: null,
    confidence: 0,
    uncertain: true,
    handsDetected: 0,
    top3: [],
    rawProbs: null,
    lmTop1: null,
    cnnTop1: null,
    hands: [],
    handedness: [],
    cropBox: null,
    timings: { landmarkerMs: 0, landmarkMlpMs: 0, mobilenetMs: 0, totalMs: 0 },
    activeBackendLabel: backendLabel,
  };
}
