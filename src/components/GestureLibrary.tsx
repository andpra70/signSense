import { useMemo, useState } from 'react';
import { Play, Search } from 'lucide-react';
import {
  CLASS_NAMES,
  COLLAGE_HEIGHT,
  COLLAGE_WIDTH,
  formatCategoryLabel,
  getCollageTileRect,
  getGestureCategory,
  getGestureItalian,
} from '../lib/gestures';

interface GestureLibraryProps {
  onTestGesture: (classIndex: number, className: string) => void;
  engineReady: boolean;
}

type HandFilter = 'all' | '1-hand' | '2-hand';

export function GestureLibrary({ onTestGesture, engineReady }: GestureLibraryProps) {
  const [query, setQuery] = useState('');
  const [handFilter, setHandFilter] = useState<HandFilter>('all');

  const items = useMemo(() => {
    const q = query.trim().toLowerCase();
    return CLASS_NAMES.map((name, index) => ({
      name,
      index,
      it: getGestureItalian(name),
      category: getGestureCategory(name),
    })).filter((item) => {
      if (handFilter === '1-hand' && item.category !== '1-hand') return false;
      if (handFilter === '2-hand' && item.category === '1-hand') return false;
      if (!q) return true;
      return item.name.toLowerCase().includes(q) || item.it.toLowerCase().includes(q);
    });
  }, [query, handFilter]);

  const count1 = useMemo(
    () => CLASS_NAMES.filter((n) => getGestureCategory(n) === '1-hand').length,
    [],
  );
  const count2 = CLASS_NAMES.length - count1;

  return (
    <section className="mx-auto max-w-[1360px] px-6 py-8">
      <div className="flex flex-col gap-5 border-b border-slate-800/80 pb-6 md:flex-row md:items-end md:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">
            Libreria dei 45 gesti
          </h1>
          <p className="mt-1.5 text-sm text-slate-400">
            Ritagli originali dal collage di riferimento SignSence. Premi su un gesto per eseguirlo nei modelli WebGPU reali.
          </p>
        </div>

        <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-500" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Cerca gesto o nome italiano…"
              className="w-full rounded-md border border-slate-800 bg-[#10151E] py-2 pl-9 pr-3 text-sm text-slate-100 placeholder:text-slate-500 focus:border-cyan-500 focus:outline-none sm:w-64"
            />
          </div>

          <div className="flex items-center gap-1 rounded-md border border-slate-800 bg-[#0D1118] p-1">
            {(
              [
                { id: 'all', label: `Tutte · ${CLASS_NAMES.length}` },
                { id: '1-hand', label: `1 mano · ${count1}` },
                { id: '2-hand', label: `2 mani · ${count2}` },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setHandFilter(tab.id)}
                className={`whitespace-nowrap shrink-0 rounded px-3 py-1.5 text-xs font-medium transition-colors ${
                  handFilter === tab.id
                    ? 'bg-slate-800 text-cyan-300'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {items.length === 0 ? (
        <div className="py-16 text-center text-sm text-slate-400">
          Nessun gesto corrisponde a “{query}”.
        </div>
      ) : (
        <div className="mt-6 grid grid-cols-1 gap-4 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5">
          {items.map((item) => {
            const tile = getCollageTileRect(item.index);
            // Display exact cropped region using percentage background-size/position
            const bgSizeX = (COLLAGE_WIDTH / tile.sw) * 100;
            const bgSizeY = (COLLAGE_HEIGHT / tile.sh) * 100;
            const bgPosX = (tile.sx / (COLLAGE_WIDTH - tile.sw)) * 100;
            const bgPosY = (tile.sy / (COLLAGE_HEIGHT - tile.sh)) * 100;

            return (
              <article
                key={item.name}
                className="group flex flex-col overflow-hidden rounded-lg border border-slate-800/90 bg-[#10151E] transition-colors hover:border-slate-700"
              >
                <div className="relative aspect-square w-full overflow-hidden bg-slate-900">
                  <div
                    role="img"
                    aria-label={item.it}
                    className="h-full w-full transition-transform duration-200 ease-out group-hover:scale-[1.03]"
                    style={{
                      backgroundImage: 'url(/assets/all_45_gestures_collage.jpg)',
                      backgroundSize: `${bgSizeX}% ${bgSizeY}%`,
                      backgroundPosition: `${bgPosX}% ${bgPosY}%`,
                      backgroundRepeat: 'no-repeat',
                    }}
                  />
                  <div className="pointer-events-none absolute inset-x-0 bottom-0 h-12 bg-gradient-to-t from-[#080B10]/85 to-transparent" />
                  <span className="pointer-events-none absolute bottom-2 left-2.5 font-mono text-[11px] tabular-nums text-slate-300">
                    {String(item.index + 1).padStart(2, '0')}
                  </span>
                </div>

                <div className="flex flex-1 flex-col justify-between p-3.5">
                  <div>
                    <h2 className="text-sm font-semibold leading-snug text-slate-100">
                      {item.it}
                    </h2>
                    <p className="mt-1 truncate font-mono text-[11px] text-slate-400" title={item.name}>
                      {item.name}
                    </p>
                    <p className="mt-1.5 text-xs text-slate-500">
                      {formatCategoryLabel(item.category)}
                    </p>
                  </div>

                  <button
                    type="button"
                    disabled={!engineReady}
                    onClick={() => onTestGesture(item.index, item.name)}
                    className="mt-3.5 inline-flex w-full items-center justify-center gap-2 whitespace-nowrap rounded border border-slate-700/80 bg-slate-900/70 px-3 py-2 text-xs font-medium text-cyan-300 transition-colors hover:border-cyan-500/60 hover:bg-cyan-500/10 disabled:cursor-not-allowed disabled:opacity-45"
                  >
                    <Play className="h-3.5 w-3.5" />
                    Testa su WebGPU
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
