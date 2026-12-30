import { Download, Trash2 } from 'lucide-react';
import { getGestureItalian } from '../lib/gestures';

export interface HistoryEntry {
  id: string;
  timestamp: string;
  source: 'Webcam' | 'Upload' | 'Collage';
  label: string;
  confidence: number;
  mode: string;
  backend: string;
  hands: number;
  latencyMs: number;
}

interface HistoryPanelProps {
  entries: HistoryEntry[];
  onClear: () => void;
}

export function HistoryPanel({ entries, onClear }: HistoryPanelProps) {
  const exportCsv = () => {
    const headers = ['DataOra', 'Sorgente', 'Gesto_IT', 'Etichetta_EN', 'Confidenza', 'Modalita', 'Backend', 'Mani', 'Latenza_ms'];
    const rows = entries.map((e) => [
      e.timestamp,
      e.source,
      `"${getGestureItalian(e.label).replace(/"/g, '""')}"`,
      `"${e.label.replace(/"/g, '""')}"`,
      (e.confidence * 100).toFixed(2),
      e.mode,
      e.backend,
      String(e.hands),
      e.latencyMs.toFixed(1),
    ]);
    const csv = [headers.join(','), ...rows.map((r) => r.join(','))].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `signsence-webgpu-${Date.now()}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section className="mx-auto max-w-[1360px] px-6 py-8">
      <div className="flex flex-col gap-4 border-b border-slate-800/80 pb-6 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">
            Cronologia riconoscimenti
          </h1>
          <p className="mt-1.5 text-sm text-slate-400">
            Salvata localmente nel browser ({entries.length} registrazioni).
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={entries.length === 0}
            onClick={exportCsv}
            className="inline-flex items-center gap-2 whitespace-nowrap rounded-md border border-slate-700 bg-[#10151E] px-3.5 py-2 text-xs font-medium text-slate-200 transition-colors hover:border-slate-500 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Download className="h-3.5 w-3.5" />
            Esporta CSV
          </button>
          <button
            type="button"
            disabled={entries.length === 0}
            onClick={onClear}
            className="inline-flex items-center gap-2 whitespace-nowrap rounded-md border border-slate-800 bg-[#10151E] px-3.5 py-2 text-xs font-medium text-rose-300 transition-colors hover:border-rose-500/50 hover:bg-rose-500/10 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Svuota
          </button>
        </div>
      </div>

      {entries.length === 0 ? (
        <div className="mt-8 rounded-lg border border-slate-800 bg-[#10151E] px-6 py-16 text-center text-sm text-slate-400">
          Nessun gesto registrato. Avvia la camera, carica un’immagine o testa un ritaglio dalla Libreria 45.
        </div>
      ) : (
        <div className="mt-6 overflow-x-auto rounded-lg border border-slate-800 bg-[#10151E]">
          <table className="w-full min-w-[760px] border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-slate-800 text-xs font-medium text-slate-400">
                <th className="px-4 py-3">Ora</th>
                <th className="px-4 py-3">Sorgente</th>
                <th className="px-4 py-3">Gesto rilevato</th>
                <th className="px-4 py-3">Confidenza</th>
                <th className="px-4 py-3">Modalità</th>
                <th className="px-4 py-3">Backend</th>
                <th className="px-4 py-3 text-right">Latenza</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {entries.map((entry) => (
                <tr key={entry.id} className="hover:bg-slate-900/50">
                  <td className="px-4 py-3 font-mono text-xs tabular-nums text-slate-400">
                    {entry.timestamp}
                  </td>
                  <td className="px-4 py-3 text-xs text-slate-300">{entry.source}</td>
                  <td className="px-4 py-3">
                    <div className="text-sm font-medium text-slate-100">
                      {getGestureItalian(entry.label)}
                    </div>
                    <div className="font-mono text-[11px] text-slate-500">{entry.label}</div>
                  </td>
                  <td className="px-4 py-3 font-mono text-xs tabular-nums text-cyan-300">
                    {(entry.confidence * 100).toFixed(1)}%
                  </td>
                  <td className="px-4 py-3 text-xs text-slate-300">
                    {entry.mode} · {entry.hands} {entry.hands === 1 ? 'mano' : 'mani'}
                  </td>
                  <td className="px-4 py-3 font-mono text-xs text-slate-400">{entry.backend}</td>
                  <td className="px-4 py-3 text-right font-mono text-xs tabular-nums text-slate-200">
                    {entry.latencyMs.toFixed(1)} ms
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
