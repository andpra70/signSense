import { useState } from 'react';
import { Gauge } from 'lucide-react';
import type { BenchmarkResult, EngineCapabilities } from '../lib/inferenceEngine';

interface ModelsPanelProps {
  caps: EngineCapabilities;
  engineReady: boolean;
  onRunBenchmark: () => Promise<BenchmarkResult>;
}

const ARTIFACTS = [
  {
    file: 'signsence_landmarks.onnx',
    source: 'signsence_landmarks.keras (3,13 MB)',
    size: '985 KB',
    format: 'ONNX Opset 17 · FP32',
    detail: 'Residual MLP 197 → 384 → 256 (+skip) → 45 · 4 BatchNorm fusi · max err 7,93e-9',
  },
  {
    file: 'signsence_landmarks_wgsl.bin',
    source: 'signsence_landmarks.keras (3,13 MB)',
    size: '984 KB',
    format: 'WebGPU WGSL Nativo · FP32',
    detail: '251.949 pesi fusi eseguiti direttamente via compute shader WGSL (@workgroup_size 64)',
  },
  {
    file: 'signsence_mobilenetv2.onnx',
    source: 'signsence_mobilenetv2.keras (10,32 MB)',
    size: '8,65 MB',
    format: 'ONNX Opset 17 · FP32',
    detail: 'MobileNetV2 α=1.0 (224×224×3) · 103 nodi · 52 BatchNorm fusi · Rescaling [-1, 1]',
  },
  {
    file: 'hand_landmarker.task',
    source: 'MediaPipe HandLandmarker Float16',
    size: '7,64 MB',
    format: 'Tasks Vision WASM/GPU',
    detail: 'Rilevamento fino a 2 mani · 21 landmark 3D per mano + handedness Left/Right',
  },
];

export function ModelsPanel({ caps, engineReady, onRunBenchmark }: ModelsPanelProps) {
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<BenchmarkResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleBenchmark = async () => {
    setRunning(true);
    setError(null);
    try {
      const res = await onRunBenchmark();
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Errore durante il benchmark');
    } finally {
      setRunning(false);
    }
  };

  const bars = result
    ? [
        result.landmarkWgslMs !== null
          ? { label: 'Landmark MLP · WGSL nativo', ms: result.landmarkWgslMs, accent: '#22d3ee' }
          : null,
        result.landmarkOrtMs !== null
          ? { label: `Landmark MLP · ONNX (${result.activeOrtEp})`, ms: result.landmarkOrtMs, accent: '#38bdf8' }
          : null,
        { label: 'Landmark MLP · CPU Float32', ms: result.landmarkCpuMs, accent: '#64748b' },
        result.cnnOrtMs !== null
          ? { label: `MobileNetV2 CNN · ONNX (${result.activeOrtEp})`, ms: result.cnnOrtMs, accent: '#f59e0b' }
          : null,
      ].filter((b): b is { label: string; ms: number; accent: string } => b !== null)
    : [];

  const maxMs = bars.length > 0 ? Math.max(...bars.map((b) => b.ms), 0.1) : 1;

  return (
    <section className="mx-auto max-w-[1360px] px-6 py-8">
      <div className="flex flex-col gap-4 border-b border-slate-800/80 pb-6 md:flex-row md:items-end md:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">
            Modelli convertiti e runtime WebGPU
          </h1>
          <p className="mt-1.5 text-sm text-slate-400">
            Artefatti estratti da SignSence e convertiti in FP32 con fusione matematica dei livelli BatchNormalization, senza stati di ottimizzatore.
          </p>
        </div>

        <button
          type="button"
          disabled={!engineReady || running}
          onClick={handleBenchmark}
          className="inline-flex shrink-0 items-center justify-center gap-2 whitespace-nowrap rounded-md bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 transition-colors hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-45"
        >
          <Gauge className="h-4 w-4" />
          {running ? 'Esecuzione in corso…' : 'Esegui Benchmark'}
        </button>
      </div>

      {/* Hardware & Runtime summary strip */}
      <div className="mt-6 grid grid-cols-1 gap-px overflow-hidden rounded-lg border border-slate-800 bg-slate-800 sm:grid-cols-2 lg:grid-cols-4">
        <div className="bg-[#10151E] p-4">
          <div className="text-xs text-slate-400">Adattatore WebGPU</div>
          <div className="mt-1.5 truncate font-mono text-sm font-medium text-slate-100" title={caps.adapterDescription}>
            {caps.hasWebGpu ? caps.adapterDescription : 'Fallback CPU/WASM'}
          </div>
        </div>
        <div className="bg-[#10151E] p-4">
          <div className="text-xs text-slate-400">ONNX Execution Provider</div>
          <div className="mt-1.5 font-mono text-sm font-medium text-cyan-300">
            {caps.ortCnnEP.toUpperCase()} · {caps.ortLandmarksEP.toUpperCase()}
          </div>
        </div>
        <div className="bg-[#10151E] p-4">
          <div className="text-xs text-slate-400">Shader WGSL nativi</div>
          <div className="mt-1.5 font-mono text-sm font-medium text-slate-100">
            {caps.wgslAvailable ? 'Attivi (WebGPU)' : 'Fallback Float32'}
          </div>
        </div>
        <div className="bg-[#10151E] p-4">
          <div className="text-xs text-slate-400">MediaPipe HandLandmarker</div>
          <div className="mt-1.5 font-mono text-sm font-medium text-slate-100">
            Delegato {caps.mediapipeDelegate}
          </div>
        </div>
      </div>

      {/* Benchmark results */}
      {(result || error) && (
        <div className="mt-6 rounded-lg border border-slate-800 bg-[#10151E] p-5">
          <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-slate-800/80 pb-3">
            <h2 className="text-base font-semibold text-slate-100">
              Risultati benchmark locale
            </h2>
            {result && (
              <span className="font-mono text-xs tabular-nums text-slate-400">
                Media su {result.runs} iterazioni · {result.timestamp}
              </span>
            )}
          </div>

          {error ? (
            <p className="mt-4 text-sm text-rose-400">{error}</p>
          ) : (
            <div className="mt-5 space-y-4">
              {bars.map((bar) => {
                const pct = Math.max(2, (bar.ms / maxMs) * 100);
                return (
                  <div key={bar.label} className="space-y-1.5">
                    <div className="flex items-baseline justify-between gap-4 text-sm">
                      <span className="text-slate-300">{bar.label}</span>
                      <span className="font-mono tabular-nums text-slate-100">
                        {bar.ms.toFixed(2)} ms
                      </span>
                    </div>
                    <div className="h-2.5 w-full overflow-hidden rounded-sm bg-slate-900">
                      <div
                        className="h-full transition-all duration-300 ease-out"
                        style={{ width: `${pct}%`, backgroundColor: bar.accent }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* Converted artifacts table */}
      <div className="mt-8 overflow-x-auto rounded-lg border border-slate-800 bg-[#10151E]">
        <table className="w-full min-w-[720px] border-collapse text-left text-sm">
          <thead>
            <tr className="border-b border-slate-800 text-xs font-medium text-slate-400">
              <th className="px-4 py-3">File WebGPU</th>
              <th className="px-4 py-3">Origine SignSence</th>
              <th className="px-4 py-3">Dimensione</th>
              <th className="px-4 py-3">Formato</th>
              <th className="px-4 py-3">Dettagli tecnici</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {ARTIFACTS.map((a) => (
              <tr key={a.file} className="hover:bg-slate-900/50">
                <td className="px-4 py-3.5 font-mono text-xs text-cyan-300">{a.file}</td>
                <td className="px-4 py-3.5 font-mono text-xs text-slate-400">{a.source}</td>
                <td className="px-4 py-3.5 font-mono text-xs tabular-nums text-slate-200">{a.size}</td>
                <td className="px-4 py-3.5 text-xs text-slate-300">{a.format}</td>
                <td className="px-4 py-3.5 text-xs text-slate-400">{a.detail}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Pipeline & Bun info */}
      <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-lg border border-slate-800 bg-[#10151E] p-5">
          <h2 className="text-base font-semibold text-slate-100">
            Architettura ibrida e mascheramento
          </h2>
          <p className="mt-2 text-sm leading-relaxed text-slate-400">
            Il vettore geometrico a 197 dimensioni (coordinate corrette per aspect-ratio, distanze polso/punte, 10 angoli articolari e vettore di orientamento) alimenta il Residual MLP. In parallelo, il ritaglio quadrato attorno alle mani (224×224) viene elaborato da MobileNetV2. La fusione pesata per confidenza applica automaticamente la maschera 1 mano / 2 mani mantenendo raggiungibili i gesti bimanuali a contatto.
          </p>
        </div>

        <div className="rounded-lg border border-slate-800 bg-[#10151E] p-5">
          <h2 className="text-base font-semibold text-slate-100">
            Esecuzione locale con Bun
          </h2>
          <p className="mt-2 text-sm text-slate-400">
            Il progetto funziona interamente lato browser con file statici in <span className="font-mono text-slate-300">public/models/</span> e <span className="font-mono text-slate-300">public/ort/</span>.
          </p>
          <pre className="mt-3 overflow-x-auto rounded border border-slate-800 bg-[#080B10] p-3 font-mono text-xs leading-relaxed text-cyan-200">
{`bun install
bun run dev
bun run build`}
          </pre>
        </div>
      </div>
    </section>
  );
}
