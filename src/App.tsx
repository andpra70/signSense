import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  CameraOff,
  Copy,
  FlipHorizontal,
  Grid3X3,
  RotateCcw,
  Trash2,
  Upload,
  Volume2,
} from 'lucide-react';
import { GestureLibrary } from './components/GestureLibrary';
import { HistoryEntry, HistoryPanel } from './components/HistoryPanel';
import { ModelsPanel } from './components/ModelsPanel';
import { drawHandOverlay } from './lib/drawOverlay';
import {
  CLASS_NAMES,
  COLLAGE_HEIGHT,
  COLLAGE_WIDTH,
  getCollageTileRect,
  getGestureItalian,
  getGestureShortPhrase,
} from './lib/gestures';
import {
  ComputeBackendChoice,
  EngineCapabilities,
  FramePrediction,
  InferenceMode,
  SignSenceEngine,
  getTopK,
} from './lib/inferenceEngine';

type AppTab = 'live' | 'library' | 'models' | 'history';

const STORAGE_KEY = 'signsence-webgpu-history-v1';

const DEFAULT_CAPS: EngineCapabilities = {
  hasWebGpu: false,
  adapterDescription: 'Inizializzazione…',
  ortLandmarksEP: '—',
  ortCnnEP: '—',
  mediapipeDelegate: '—',
  wgslAvailable: false,
};

function loadSavedHistory(): HistoryEntry[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState<AppTab>('live');

  // Engine state
  const engineRef = useRef<SignSenceEngine | null>(null);
  const [engineReady, setEngineReady] = useState(false);
  const [initMessage, setInitMessage] = useState('Avvio motori WebGPU…');
  const [initError, setInitError] = useState<string | null>(null);
  const [caps, setCaps] = useState<EngineCapabilities>(DEFAULT_CAPS);

  // Camera & static test image
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [staticPreviewUrl, setStaticPreviewUrl] = useState<string | null>(null);
  const [staticSourceLabel, setStaticSourceLabel] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  // Settings
  const [mode, setMode] = useState<InferenceMode>('hybrid');
  const [backend, setBackend] = useState<ComputeBackendChoice>('webgpu');
  const [threshold, setThreshold] = useState(0.45);
  const [landmarkWeight, setLandmarkWeight] = useState(0.72);
  const [mirror, setMirror] = useState(true);
  const [showSkeleton, setShowSkeleton] = useState(true);
  const [showCropBox, setShowCropBox] = useState(true);
  const [useSmoothing, setUseSmoothing] = useState(true);

  // Latest prediction & FPS
  const [prediction, setPrediction] = useState<FramePrediction | null>(null);
  const [fps, setFps] = useState(0);

  // Phrase builder & history
  const [phraseTokens, setPhraseTokens] = useState<string[]>([]);
  const [copiedPhrase, setCopiedPhrase] = useState(false);
  const [history, setHistory] = useState<HistoryEntry[]>(loadSavedHistory);

  // DOM refs
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const staticImgRef = useRef<HTMLImageElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const busyRef = useRef(false);
  const lastVideoTimeRef = useRef(-1);
  const emaProbsRef = useRef<Float32Array | null>(null);
  const lastLogRef = useRef<{ label: string; time: number }>({ label: '', time: 0 });
  const stableRef = useRef<{ label: string; count: number }>({ label: '', count: 0 });
  const fpsTimestampsRef = useRef<number[]>([]);

  // Live refs for animation loop
  const settingsRef = useRef({
    mode,
    backend,
    threshold,
    landmarkWeight,
    mirror,
    showSkeleton,
    showCropBox,
    useSmoothing,
  });
  settingsRef.current = {
    mode,
    backend,
    threshold,
    landmarkWeight,
    mirror,
    showSkeleton,
    showCropBox,
    useSmoothing,
  };

  // Persist history
  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(history.slice(0, 150)));
    } catch {
      // ignore storage quota errors
    }
  }, [history]);

  const appendHistory = useCallback(
    (entry: Omit<HistoryEntry, 'id' | 'timestamp'>) => {
      const item: HistoryEntry = {
        ...entry,
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        timestamp: new Date().toLocaleTimeString('it-IT'),
      };
      setHistory((prev) => [item, ...prev].slice(0, 150));
    },
    [],
  );

  // Initialize WebGPU engine once
  useEffect(() => {
    let cancelled = false;
    const engine = new SignSenceEngine();
    engineRef.current = engine;

    engine
      .init((msg) => {
        if (!cancelled) setInitMessage(msg);
      })
      .then((detectedCaps) => {
        if (cancelled) return;
        setCaps(detectedCaps);
        setBackend(detectedCaps.hasWebGpu ? 'webgpu' : 'wasm');
        setEngineReady(true);
      })
      .catch((err) => {
        if (cancelled) return;
        setInitError(err instanceof Error ? err.message : 'Errore inizializzazione modelli');
      });

    return () => {
      cancelled = true;
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      streamRef.current?.getTracks().forEach((t) => t.stop());
      engine.dispose();
    };
  }, []);

  const clearOverlay = useCallback(() => {
    const canvas = overlayCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    ctx?.clearRect(0, 0, canvas.width, canvas.height);
  }, []);

  const stopCamera = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    emaProbsRef.current = null;
    setCameraActive(false);
    setFps(0);
    clearOverlay();
  }, [clearOverlay]);

  // Video inference loop
  const runLoop = useCallback(async () => {
    const video = videoRef.current;
    const engine = engineRef.current;
    const canvas = overlayCanvasRef.current;

    if (!video || !engine || !engine.isReady || !streamRef.current) return;

    if (video.readyState >= 2 && !busyRef.current && video.currentTime !== lastVideoTimeRef.current) {
      busyRef.current = true;
      lastVideoTimeRef.current = video.currentTime;
      const cfg = settingsRef.current;

      try {
        const res = await engine.predictVideoFrame(video, performance.now(), {
          mode: cfg.mode,
          backend: cfg.backend,
          threshold: cfg.threshold,
          landmarkWeight: cfg.landmarkWeight,
          mirror: cfg.mirror,
        });

        // EMA temporal smoothing matching app.py feel
        let finalRes = res;
        if (cfg.useSmoothing && res.rawProbs) {
          const prev = emaProbsRef.current;
          const alpha = 0.42;
          if (!prev || prev.length !== res.rawProbs.length) {
            emaProbsRef.current = res.rawProbs.slice();
          } else {
            for (let i = 0; i < prev.length; i++) {
              prev[i] = alpha * res.rawProbs[i] + (1 - alpha) * prev[i];
            }
          }
          const smoothed = emaProbsRef.current!;
          const top3 = getTopK(smoothed, 3);
          const best = top3[0];
          finalRes = {
            ...res,
            label: best.label,
            confidence: best.confidence,
            uncertain: best.confidence < cfg.threshold,
            top3,
          };
        } else if (res.handsDetected === 0) {
          emaProbsRef.current = null;
        }

        // Draw skeleton & crop box overlay
        if (canvas) {
          if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
          }
          const ctx = canvas.getContext('2d');
          if (ctx) {
            drawHandOverlay(
              ctx,
              canvas.width,
              canvas.height,
              finalRes.hands,
              finalRes.handedness,
              finalRes.cropBox,
              video.videoWidth,
              video.videoHeight,
              cfg.showSkeleton,
              cfg.showCropBox,
            );
          }
        }

        setPrediction(finalRes);

        // Compute real FPS over rolling 1s window
        const now = performance.now();
        const times = fpsTimestampsRef.current;
        times.push(now);
        while (times.length > 0 && now - times[0] > 1000) times.shift();
        setFps(times.length);

        // Debounced phrase & history logging for confirmed stable gestures
        if (finalRes.label && !finalRes.uncertain && finalRes.handsDetected > 0) {
          if (stableRef.current.label === finalRes.label) {
            stableRef.current.count += 1;
          } else {
            stableRef.current = { label: finalRes.label, count: 1 };
          }
          if (
            stableRef.current.count >= 8 &&
            (lastLogRef.current.label !== finalRes.label || now - lastLogRef.current.time > 3500)
          ) {
            lastLogRef.current = { label: finalRes.label, time: now };
            appendHistory({
              source: 'Webcam',
              label: finalRes.label,
              confidence: finalRes.confidence,
              mode: cfg.mode === 'hybrid' ? 'Ibrido' : cfg.mode === 'landmarks' ? 'Landmark' : 'MobileNetV2',
              backend: finalRes.activeBackendLabel,
              hands: finalRes.handsDetected,
              latencyMs: finalRes.timings.totalMs,
            });
            setPhraseTokens((prev) => {
              const word = getGestureShortPhrase(finalRes.label!);
              if (prev[prev.length - 1] === word) return prev;
              return [...prev, word].slice(-24);
            });
          }
        }
      } catch {
        // Keep streaming smoothly on transient frame error
      } finally {
        busyRef.current = false;
      }
    }

    rafRef.current = requestAnimationFrame(runLoop);
  }, [appendHistory]);

  const startCamera = useCallback(async () => {
    setCameraError(null);
    setStaticPreviewUrl(null);
    setStaticSourceLabel(null);
    setActiveTab('live');

    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError('La webcam non è disponibile in questo browser o contesto.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          facingMode: 'user',
        },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      emaProbsRef.current = null;
      lastVideoTimeRef.current = -1;
      fpsTimestampsRef.current = [];
      setCameraActive(true);
      rafRef.current = requestAnimationFrame(runLoop);
    } catch (err) {
      setCameraError(
        err instanceof Error
          ? `Accesso alla camera negato: ${err.message}`
          : 'Impossibile accedere alla webcam.',
      );
    }
  }, [runLoop]);

  // Run inference on a static HTMLCanvasElement or HTMLImageElement
  const evaluateStaticElement = useCallback(
    async (
      el: HTMLCanvasElement | HTMLImageElement,
      previewDataUrl: string,
      source: 'Upload' | 'Collage',
      sourceLabel: string,
    ) => {
      const engine = engineRef.current;
      if (!engine || !engine.isReady) return;
      stopCamera();
      setActiveTab('live');
      setCameraError(null);
      setStaticPreviewUrl(previewDataUrl);
      setStaticSourceLabel(sourceLabel);

      const res = await engine.predictStaticImage(el, {
        mode: settingsRef.current.mode,
        backend: settingsRef.current.backend,
        threshold: settingsRef.current.threshold,
        landmarkWeight: settingsRef.current.landmarkWeight,
      });

      setPrediction(res);

      // Draw overlay after image frame renders
      const w = el instanceof HTMLCanvasElement ? el.width : el.naturalWidth;
      const h = el instanceof HTMLCanvasElement ? el.height : el.naturalHeight;
      requestAnimationFrame(() => {
        const canvas = overlayCanvasRef.current;
        if (!canvas) return;
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext('2d');
        if (ctx) {
          drawHandOverlay(
            ctx,
            w,
            h,
            res.hands,
            res.handedness,
            res.cropBox,
            w,
            h,
            settingsRef.current.showSkeleton,
            settingsRef.current.showCropBox,
          );
        }
      });

      if (res.label) {
        appendHistory({
          source,
          label: res.label,
          confidence: res.confidence,
          mode:
            settingsRef.current.mode === 'hybrid'
              ? 'Ibrido'
              : settingsRef.current.mode === 'landmarks'
              ? 'Landmark'
              : 'MobileNetV2',
          backend: res.activeBackendLabel,
          hands: res.handsDetected,
          latencyMs: res.timings.totalMs,
        });
      }
    },
    [appendHistory, stopCamera],
  );

  const handleFileUpload = useCallback(
    (file: File | undefined) => {
      if (!file || !file.type.startsWith('image/')) return;
      const reader = new FileReader();
      reader.onload = () => {
        const url = String(reader.result);
        const img = new Image();
        img.onload = () => {
          void evaluateStaticElement(img, url, 'Upload', file.name);
        };
        img.src = url;
      };
      reader.readAsDataURL(file);
    },
    [evaluateStaticElement],
  );

  // Crop a real gesture tile from /assets/all_45_gestures_collage.jpg and run WebGPU inference!
  const handleTestCollageGesture = useCallback(
    (classIndex: number, className: string) => {
      const collage = new Image();
      collage.onload = () => {
        const tile = getCollageTileRect(classIndex);
        const scaleX = collage.naturalWidth / COLLAGE_WIDTH;
        const scaleY = collage.naturalHeight / COLLAGE_HEIGHT;
        const cropCanvas = document.createElement('canvas');
        cropCanvas.width = 384;
        cropCanvas.height = 384;
        const ctx = cropCanvas.getContext('2d');
        if (!ctx) return;
        ctx.drawImage(
          collage,
          tile.sx * scaleX,
          tile.sy * scaleY,
          tile.sw * scaleX,
          tile.sh * scaleY,
          0,
          0,
          384,
          384,
        );
        const dataUrl = cropCanvas.toDataURL('image/jpeg', 0.92);
        void evaluateStaticElement(
          cropCanvas,
          dataUrl,
          'Collage',
          `Riferimento: ${getGestureItalian(className)}`,
        );
      };
      collage.src = '/assets/all_45_gestures_collage.jpg';
    },
    [evaluateStaticElement],
  );

  // Re-run overlay toggle updates immediately on static preview images
  useEffect(() => {
    if (!staticPreviewUrl || cameraActive || !prediction) return;
    const canvas = overlayCanvasRef.current;
    const img = staticImgRef.current;
    if (!canvas || !img || !img.naturalWidth) return;
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      drawHandOverlay(
        ctx,
        canvas.width,
        canvas.height,
        prediction.hands,
        prediction.handedness,
        prediction.cropBox,
        img.naturalWidth,
        img.naturalHeight,
        showSkeleton,
        showCropBox,
      );
    }
  }, [showSkeleton, showCropBox, staticPreviewUrl, cameraActive, prediction]);

  const handleCopyPhrase = () => {
    const text = phraseTokens.join(' ');
    if (!text) return;
    navigator.clipboard?.writeText(text).catch(() => {});
    setCopiedPhrase(true);
    setTimeout(() => setCopiedPhrase(false), 1600);
  };

  const handleSpeakPhrase = () => {
    const text = phraseTokens.join(' ');
    if (!text || !('speechSynthesis' in window)) return;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = 'it-IT';
    window.speechSynthesis.speak(utter);
  };

  const handleAddCurrentToPhrase = () => {
    if (!prediction?.label) return;
    setPhraseTokens((prev) => [...prev, getGestureShortPhrase(prediction.label!)].slice(-24));
  };

  const handleRunBenchmark = useCallback(async () => {
    if (!engineRef.current) throw new Error('Motore non disponibile');
    return engineRef.current.runBenchmark(10);
  }, []);

  const top1 = prediction?.top3[0] ?? null;

  return (
    <div className="min-h-screen bg-[#080B10] text-slate-100">
      {/* Top Navigation Bar: strict 3-zone contract */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#080B10]/95 backdrop-blur-sm">
        <div className="mx-auto flex h-16 max-w-[1440px] items-center justify-between gap-8 px-6">
          {/* Zone 1: Single wordmark */}
          <button
            type="button"
            onClick={() => setActiveTab('live')}
            className="whitespace-nowrap shrink-0 text-lg font-semibold tracking-tight text-slate-100 transition-colors hover:text-cyan-300"
          >
            SignSence WebGPU
          </button>

          {/* Zone 2: 4 concise single-line nav links */}
          <nav className="hidden items-center gap-7 md:flex" aria-label="Navigazione principale">
            {(
              [
                { id: 'live', label: 'Riconoscimento' },
                { id: 'library', label: 'Libreria 45' },
                { id: 'models', label: 'Modelli' },
                { id: 'history', label: 'Cronologia' },
              ] as const
            ).map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`whitespace-nowrap shrink-0 border-b-2 py-1 text-sm font-medium transition-colors ${
                  activeTab === item.id
                    ? 'border-cyan-400 text-slate-100'
                    : 'border-transparent text-slate-400 hover:text-slate-200'
                }`}
              >
                {item.label}
              </button>
            ))}
          </nav>

          {/* Zone 3: 1 primary action */}
          <div className="shrink-0">
            <button
              type="button"
              disabled={!engineReady && !cameraActive}
              onClick={cameraActive ? stopCamera : startCamera}
              className={`inline-flex items-center gap-2 whitespace-nowrap shrink-0 rounded-md px-4 py-2 text-sm font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-45 ${
                cameraActive
                  ? 'border border-rose-500/60 bg-rose-500/15 text-rose-200 hover:bg-rose-500/25'
                  : 'bg-cyan-500 text-slate-950 hover:bg-cyan-400'
              }`}
            >
              {cameraActive ? <CameraOff className="h-4 w-4" /> : <Camera className="h-4 w-4" />}
              {cameraActive ? 'Ferma Camera' : 'Avvia Camera'}
            </button>
          </div>
        </div>

        {/* Mobile navigation row */}
        <nav className="flex items-center gap-5 overflow-x-auto border-t border-slate-800/70 px-6 py-2 md:hidden">
          {(
            [
              { id: 'live', label: 'Riconoscimento' },
              { id: 'library', label: 'Libreria 45' },
              { id: 'models', label: 'Modelli' },
              { id: 'history', label: 'Cronologia' },
            ] as const
          ).map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setActiveTab(item.id)}
              className={`whitespace-nowrap shrink-0 text-xs font-medium transition-colors ${
                activeTab === item.id ? 'text-cyan-300' : 'text-slate-400'
              }`}
            >
              {item.label}
            </button>
          ))}
        </nav>
      </header>

      {/* Main Content */}
      <main>
        {activeTab === 'live' && (
          <div className="mx-auto max-w-[1440px] px-6 py-6">
            {/* Compact unboxed hardware metadata ribbon */}
            <div className="mb-5 flex flex-wrap items-center justify-between gap-x-6 gap-y-2 border-b border-slate-800/70 pb-3 text-xs text-slate-400">
              <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
                <span className={engineReady ? 'text-cyan-300' : initError ? 'text-rose-400' : 'text-amber-300'}>
                  {initError
                    ? `▲ ${initError}`
                    : engineReady
                    ? `● Motori pronti`
                    : `◌ ${initMessage}`}
                </span>
                <span aria-hidden="true">·</span>
                <span className="font-mono">{caps.hasWebGpu ? 'WebGPU attivo' : 'Modalità WASM'}</span>
                <span aria-hidden="true">·</span>
                <span className="font-mono">{CLASS_NAMES.length} classi</span>
                {staticSourceLabel && !cameraActive && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span className="text-slate-200">{staticSourceLabel}</span>
                  </>
                )}
              </div>

              <div className="flex items-center gap-x-3 font-mono tabular-nums text-slate-400">
                <span>{cameraActive ? `${fps} FPS` : 'Standby'}</span>
                <span aria-hidden="true">/</span>
                <span>{prediction ? `${prediction.timings.totalMs.toFixed(1)} ms` : '— ms'}</span>
                <span aria-hidden="true">/</span>
                <span>{prediction ? `${prediction.handsDetected} ${prediction.handsDetected === 1 ? 'mano' : 'mani'}` : '0 mani'}</span>
              </div>
            </div>

            {/* Asymmetric Split Console */}
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1fr_360px]">
              {/* Left: Main Camera / Image Inference Stage */}
              <div className="flex flex-col gap-5">
                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setIsDragging(true);
                  }}
                  onDragLeave={() => setIsDragging(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setIsDragging(false);
                    handleFileUpload(e.dataTransfer.files?.[0]);
                  }}
                  className={`relative aspect-[16/10] w-full overflow-hidden rounded-lg border bg-[#0C1017] transition-colors ${
                    isDragging ? 'border-cyan-400' : 'border-slate-800'
                  }`}
                >
                  {/* Live Video Element */}
                  <video
                    ref={videoRef}
                    playsInline
                    muted
                    className={`h-full w-full object-contain ${
                      cameraActive ? 'block' : 'hidden'
                    } ${mirror ? '-scale-x-100' : ''}`}
                  />

                  {/* Static Image Preview */}
                  {!cameraActive && staticPreviewUrl && (
                    <img
                      ref={staticImgRef}
                      src={staticPreviewUrl}
                      alt={staticSourceLabel ?? 'Immagine di test'}
                      referrerPolicy="no-referrer"
                      className="h-full w-full object-contain"
                    />
                  )}

                  {/* Hand Skeleton & Crop Overlay Canvas */}
                  <canvas
                    ref={overlayCanvasRef}
                    className={`pointer-events-none absolute inset-0 h-full w-full object-contain ${
                      cameraActive || staticPreviewUrl ? 'block' : 'hidden'
                    }`}
                  />

                  {/* Scrim readout when active */}
                  {(cameraActive || staticPreviewUrl) && prediction && (
                    <div className="pointer-events-none absolute inset-x-0 bottom-0 bg-gradient-to-t from-[#080B10]/90 via-[#080B10]/55 to-transparent px-5 pb-4 pt-12">
                      <div className="flex flex-wrap items-end justify-between gap-4">
                        <div className="min-w-0">
                          <div className="font-mono text-[11px] text-slate-300">
                            {prediction.handsDetected === 0
                              ? 'Nessuna mano rilevata'
                              : prediction.uncertain
                              ? '▲ Confidenza sotto soglia'
                              : `● ${prediction.activeBackendLabel}`}
                          </div>
                          <div className="mt-0.5 truncate text-xl font-semibold tracking-tight text-white sm:text-2xl">
                            {top1 ? getGestureItalian(top1.label) : 'In attesa di una mano…'}
                          </div>
                          {top1 && (
                            <div className="truncate font-mono text-xs text-slate-300">
                              {top1.label}
                            </div>
                          )}
                        </div>

                        {top1 && (
                          <div className="text-right font-mono tabular-nums">
                            <span className="text-2xl font-semibold text-cyan-300 sm:text-3xl">
                              {(top1.confidence * 100).toFixed(1)}
                            </span>
                            <span className="ml-1 text-xs text-slate-300">%</span>
                          </div>
                        )}
                      </div>
                    </div>
                  )}

                  {/* Empty Idle State */}
                  {!cameraActive && !staticPreviewUrl && (
                    <div className="flex h-full flex-col items-center justify-center px-6 text-center">
                      <h1 className="max-w-lg text-balance text-2xl font-semibold tracking-tight text-slate-100 sm:text-3xl">
                        Riconoscimento gesti in tempo reale su WebGPU
                      </h1>
                      <p className="mt-3 max-w-md text-sm leading-relaxed text-slate-400">
                        Modelli SignSence convertiti in locale: MediaPipe HandLandmarker, Residual Landmark MLP e MobileNetV2 CNN.
                      </p>

                      {cameraError && (
                        <p className="mt-4 max-w-md text-xs text-rose-400">{cameraError}</p>
                      )}

                      <div className="mt-7 flex flex-wrap items-center justify-center gap-3">
                        <button
                          type="button"
                          disabled={!engineReady}
                          onClick={startCamera}
                          className="inline-flex items-center gap-2 whitespace-nowrap rounded-md bg-cyan-500 px-5 py-2.5 text-sm font-semibold text-slate-950 transition-colors hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-45"
                        >
                          <Camera className="h-4 w-4" />
                          Avvia Camera
                        </button>
                        <button
                          type="button"
                          disabled={!engineReady}
                          onClick={() => fileInputRef.current?.click()}
                          className="inline-flex items-center gap-2 whitespace-nowrap rounded-md border border-slate-700 bg-[#10151E] px-4 py-2.5 text-sm font-medium text-slate-200 transition-colors hover:border-slate-500 disabled:cursor-not-allowed disabled:opacity-45"
                        >
                          <Upload className="h-4 w-4" />
                          Carica Immagine
                        </button>
                        <button
                          type="button"
                          onClick={() => setActiveTab('library')}
                          className="inline-flex items-center gap-2 whitespace-nowrap rounded-md border border-slate-800 bg-transparent px-4 py-2.5 text-sm font-medium text-slate-300 transition-colors hover:border-slate-600 hover:text-white"
                        >
                          <Grid3X3 className="h-4 w-4" />
                          Prova da Libreria 45
                        </button>
                      </div>
                    </div>
                  )}
                </div>

                {/* Quick Actions & Phrase Composer Bar */}
                <div className="flex flex-col gap-3 rounded-lg border border-slate-800 bg-[#10151E] p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-medium text-slate-400">
                      Compositore frase (accumula gesti confermati)
                    </span>
                    <div className="flex flex-wrap items-center gap-2">
                      <input
                        ref={fileInputRef}
                        type="file"
                        accept="image/*"
                        className="hidden"
                        onChange={(e) => {
                          handleFileUpload(e.target.files?.[0]);
                          e.target.value = '';
                        }}
                      />
                      <button
                        type="button"
                        disabled={!engineReady}
                        onClick={() => fileInputRef.current?.click()}
                        className="inline-flex items-center gap-1.5 whitespace-nowrap rounded border border-slate-800 bg-[#080B10] px-2.5 py-1.5 text-xs font-medium text-slate-300 transition-colors hover:border-slate-600 hover:text-white disabled:opacity-40"
                      >
                        <Upload className="h-3.5 w-3.5" />
                        Carica
                      </button>
                      <button
                        type="button"
                        disabled={!prediction?.label}
                        onClick={handleAddCurrentToPhrase}
                        className="whitespace-nowrap rounded border border-slate-800 bg-[#080B10] px-2.5 py-1.5 text-xs font-medium text-cyan-300 transition-colors hover:border-cyan-500/60 disabled:opacity-40"
                      >
                        Aggiungi gesto
                      </button>
                      <button
                        type="button"
                        disabled={phraseTokens.length === 0}
                        onClick={() => setPhraseTokens((prev) => prev.slice(0, -1))}
                        className="inline-flex items-center gap-1 whitespace-nowrap rounded border border-slate-800 bg-[#080B10] px-2.5 py-1.5 text-xs text-slate-300 transition-colors hover:border-slate-600 disabled:opacity-40"
                        title="Rimuovi ultimo"
                      >
                        <RotateCcw className="h-3 w-3" />
                      </button>
                      <button
                        type="button"
                        disabled={phraseTokens.length === 0}
                        onClick={handleSpeakPhrase}
                        className="inline-flex items-center gap-1 whitespace-nowrap rounded border border-slate-800 bg-[#080B10] px-2.5 py-1.5 text-xs text-slate-300 transition-colors hover:border-slate-600 disabled:opacity-40"
                        title="Leggi ad alta voce"
                      >
                        <Volume2 className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        disabled={phraseTokens.length === 0}
                        onClick={handleCopyPhrase}
                        className="inline-flex items-center gap-1.5 whitespace-nowrap rounded border border-slate-800 bg-[#080B10] px-2.5 py-1.5 text-xs text-slate-300 transition-colors hover:border-slate-600 disabled:opacity-40"
                      >
                        <Copy className="h-3.5 w-3.5" />
                        {copiedPhrase ? 'Copiato' : 'Copia'}
                      </button>
                      <button
                        type="button"
                        disabled={phraseTokens.length === 0}
                        onClick={() => setPhraseTokens([])}
                        className="inline-flex items-center gap-1 whitespace-nowrap rounded border border-slate-800 bg-[#080B10] px-2.5 py-1.5 text-xs text-rose-300 transition-colors hover:border-rose-500/50 disabled:opacity-40"
                        title="Svuota frase"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>

                  <div className="min-h-[42px] rounded border border-slate-800/80 bg-[#080B10] px-3.5 py-2.5 text-sm leading-relaxed text-slate-100">
                    {phraseTokens.length > 0 ? (
                      phraseTokens.join(' · ')
                    ) : (
                      <span className="text-slate-500">
                        I gesti confermati durante la sessione appariranno qui…
                      </span>
                    )}
                  </div>
                </div>
              </div>

              {/* Right: Precision Control & Telemetry Column */}
              <aside className="flex flex-col gap-5">
                {/* Top-3 Predictions */}
                <div className="rounded-lg border border-slate-800 bg-[#10151E] p-4">
                  <div className="flex items-baseline justify-between border-b border-slate-800/80 pb-2.5">
                    <h2 className="text-sm font-semibold text-slate-100">Top-3 predizioni</h2>
                    <span className="font-mono text-[11px] text-slate-500">
                      {mode === 'hybrid' ? 'Ibrido' : mode === 'landmarks' ? 'Landmark' : 'CNN'}
                    </span>
                  </div>

                  {prediction && prediction.top3.length > 0 ? (
                    <div className="mt-3.5 space-y-3.5">
                      {prediction.top3.map((cand, idx) => (
                        <div key={cand.label}>
                          <div className="flex items-baseline justify-between gap-2 text-xs">
                            <span
                              className={`truncate font-medium ${
                                idx === 0 ? 'text-slate-100' : 'text-slate-400'
                              }`}
                              title={cand.label}
                            >
                              {getGestureItalian(cand.label)}
                            </span>
                            <span
                              className={`shrink-0 font-mono tabular-nums ${
                                idx === 0 ? 'text-cyan-300' : 'text-slate-400'
                              }`}
                            >
                              {(cand.confidence * 100).toFixed(1)}%
                            </span>
                          </div>
                          <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-sm bg-slate-900">
                            <div
                              className="h-full transition-all duration-150 ease-out"
                              style={{
                                width: `${Math.max(1, cand.confidence * 100)}%`,
                                backgroundColor: idx === 0 ? '#22d3ee' : '#334155',
                              }}
                            />
                          </div>
                        </div>
                      ))}

                      {mode === 'hybrid' && (prediction.lmTop1 || prediction.cnnTop1) && (
                        <div className="mt-3 grid grid-cols-2 gap-2 border-t border-slate-800/80 pt-3 text-[11px]">
                          <div className="min-w-0">
                            <div className="text-slate-500">Landmark MLP</div>
                            <div className="truncate font-mono text-slate-300">
                              {prediction.lmTop1
                                ? `${(prediction.lmTop1.confidence * 100).toFixed(0)}% ${getGestureShortPhrase(prediction.lmTop1.label)}`
                                : '—'}
                            </div>
                          </div>
                          <div className="min-w-0">
                            <div className="text-slate-500">MobileNetV2</div>
                            <div className="truncate font-mono text-slate-300">
                              {prediction.cnnTop1
                                ? `${(prediction.cnnTop1.confidence * 100).toFixed(0)}% ${getGestureShortPhrase(prediction.cnnTop1.label)}`
                                : '—'}
                            </div>
                          </div>
                        </div>
                      )}
                    </div>
                  ) : (
                    <p className="mt-3 text-xs text-slate-500">
                      Nessuna predizione attiva. Avvia la camera o carica un’immagine con una mano visibile.
                    </p>
                  )}
                </div>

                {/* Inference Controls */}
                <div className="space-y-4 rounded-lg border border-slate-800 bg-[#10151E] p-4">
                  <div>
                    <div className="mb-2 text-xs font-medium text-slate-400">Modalità modelli</div>
                    <div className="grid grid-cols-3 gap-1 rounded border border-slate-800 bg-[#080B10] p-1">
                      {(
                        [
                          { id: 'hybrid', label: 'Ibrido' },
                          { id: 'landmarks', label: 'Landmark' },
                          { id: 'cnn', label: 'CNN' },
                        ] as const
                      ).map((m) => (
                        <button
                          key={m.id}
                          type="button"
                          onClick={() => setMode(m.id)}
                          className={`whitespace-nowrap rounded py-1.5 text-xs font-medium transition-colors ${
                            mode === m.id
                              ? 'bg-slate-800 text-cyan-300'
                              : 'text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          {m.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div>
                    <div className="mb-2 text-xs font-medium text-slate-400">
                      Motore Landmark MLP
                    </div>
                    <div className="grid grid-cols-3 gap-1 rounded border border-slate-800 bg-[#080B10] p-1">
                      {(
                        [
                          { id: 'webgpu', label: 'WebGPU' },
                          { id: 'wgsl', label: 'WGSL' },
                          { id: 'wasm', label: 'CPU' },
                        ] as const
                      ).map((b) => (
                        <button
                          key={b.id}
                          type="button"
                          onClick={() => setBackend(b.id)}
                          className={`whitespace-nowrap rounded py-1.5 text-xs font-medium transition-colors ${
                            backend === b.id
                              ? 'bg-slate-800 text-cyan-300'
                              : 'text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          {b.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-slate-400">Soglia confidenza</span>
                      <span className="font-mono tabular-nums text-slate-200">
                        {Math.round(threshold * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.2}
                      max={0.85}
                      step={0.01}
                      value={threshold}
                      onChange={(e) => setThreshold(Number(e.target.value))}
                      className="studio-slider w-full"
                    />
                  </div>

                  {mode === 'hybrid' && (
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between text-xs">
                        <span className="text-slate-400">Peso Landmark MLP</span>
                        <span className="font-mono tabular-nums text-slate-200">
                          {landmarkWeight.toFixed(2)}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={0.1}
                        max={0.95}
                        step={0.01}
                        value={landmarkWeight}
                        onChange={(e) => setLandmarkWeight(Number(e.target.value))}
                        className="studio-slider w-full"
                      />
                    </div>
                  )}

                  <div className="grid grid-cols-2 gap-2 border-t border-slate-800/80 pt-3">
                    <button
                      type="button"
                      onClick={() => setMirror((v) => !v)}
                      className={`inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded border px-2.5 py-2 text-xs font-medium transition-colors ${
                        mirror
                          ? 'border-cyan-500/40 bg-cyan-500/10 text-cyan-300'
                          : 'border-slate-800 bg-[#080B10] text-slate-400'
                      }`}
                    >
                      <FlipHorizontal className="h-3.5 w-3.5" />
                      Specchio
                    </button>
                    <button
                      type="button"
                      onClick={() => setShowSkeleton((v) => !v)}
                      className={`whitespace-nowrap rounded border px-2.5 py-2 text-xs font-medium transition-colors ${
                        showSkeleton
                          ? 'border-cyan-500/40 bg-cyan-500/10 text-cyan-300'
                          : 'border-slate-800 bg-[#080B10] text-slate-400'
                      }`}
                    >
                      Scheletro
                    </button>
                    <button
                      type="button"
                      onClick={() => setShowCropBox((v) => !v)}
                      className={`whitespace-nowrap rounded border px-2.5 py-2 text-xs font-medium transition-colors ${
                        showCropBox
                          ? 'border-cyan-500/40 bg-cyan-500/10 text-cyan-300'
                          : 'border-slate-800 bg-[#080B10] text-slate-400'
                      }`}
                    >
                      Box Crop
                    </button>
                    <button
                      type="button"
                      onClick={() => setUseSmoothing((v) => !v)}
                      className={`whitespace-nowrap rounded border px-2.5 py-2 text-xs font-medium transition-colors ${
                        useSmoothing
                          ? 'border-cyan-500/40 bg-cyan-500/10 text-cyan-300'
                          : 'border-slate-800 bg-[#080B10] text-slate-400'
                      }`}
                    >
                      Smoother
                    </button>
                  </div>
                </div>

                {/* Real Timing Breakdown */}
                <div className="rounded-lg border border-slate-800 bg-[#10151E] p-4">
                  <h2 className="border-b border-slate-800/80 pb-2 text-xs font-medium text-slate-400">
                    Latenza reale per frame
                  </h2>
                  <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-2.5 font-mono text-xs tabular-nums">
                    <div>
                      <dt className="font-sans text-[11px] text-slate-500">HandLandmarker</dt>
                      <dd className="mt-0.5 text-slate-200">
                        {prediction ? `${prediction.timings.landmarkerMs.toFixed(1)} ms` : '—'}
                      </dd>
                    </div>
                    <div>
                      <dt className="font-sans text-[11px] text-slate-500">Landmark MLP</dt>
                      <dd className="mt-0.5 text-slate-200">
                        {prediction ? `${prediction.timings.landmarkMlpMs.toFixed(2)} ms` : '—'}
                      </dd>
                    </div>
                    <div>
                      <dt className="font-sans text-[11px] text-slate-500">MobileNetV2 CNN</dt>
                      <dd className="mt-0.5 text-slate-200">
                        {prediction ? `${prediction.timings.mobilenetMs.toFixed(1)} ms` : '—'}
                      </dd>
                    </div>
                    <div>
                      <dt className="font-sans text-[11px] text-slate-500">Totale</dt>
                      <dd className="mt-0.5 text-cyan-300">
                        {prediction ? `${prediction.timings.totalMs.toFixed(1)} ms` : '—'}
                      </dd>
                    </div>
                  </dl>
                </div>
              </aside>
            </div>
          </div>
        )}

        {activeTab === 'library' && (
          <GestureLibrary
            engineReady={engineReady}
            onTestGesture={handleTestCollageGesture}
          />
        )}

        {activeTab === 'models' && (
          <ModelsPanel
            caps={caps}
            engineReady={engineReady}
            onRunBenchmark={handleRunBenchmark}
          />
        )}

        {activeTab === 'history' && (
          <HistoryPanel
            entries={history}
            onClear={() => setHistory([])}
          />
        )}
      </main>
    </div>
  );
}
