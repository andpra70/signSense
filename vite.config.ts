import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import fs from 'fs';
import path from 'path';
import {defineConfig} from 'vite';

function createWasmMiddleware() {
  const mounts = [
    {prefix: '/ort/', dir: path.resolve(__dirname, 'ort-assets')},
    {prefix: '/mediapipe/', dir: path.resolve(__dirname, 'mediapipe-assets')},
  ];
  return (
    req: {url?: string},
    res: {setHeader: (k: string, v: string) => void},
    next: () => void,
  ) => {
    const rawUrl = (req.url || '').split('?')[0];
    for (const m of mounts) {
      if (!rawUrl.startsWith(m.prefix)) continue;
      const rel = rawUrl.slice(m.prefix.length);
      const filePath = path.resolve(m.dir, rel);
      if (
        !filePath.startsWith(m.dir + path.sep) ||
        !fs.existsSync(filePath) ||
        fs.statSync(filePath).isDirectory()
      ) {
        continue;
      }
      const ext = path.extname(filePath).toLowerCase();
      const mime =
        ext === '.wasm'
          ? 'application/wasm'
          : ext === '.mjs' || ext === '.js'
          ? 'text/javascript; charset=utf-8'
          : 'application/octet-stream';
      res.setHeader('Content-Type', mime);
      res.setHeader('Cache-Control', 'public, max-age=3600');
      fs.createReadStream(filePath).pipe(res as unknown as NodeJS.WritableStream);
      return;
    }
    next();
  };
}

export default defineConfig(() => {
  return {
    plugins: [
      react(),
      tailwindcss(),
      // Copies src/assets into dist/ so root-relative URLs like
      // "/src/assets/images/..." (e.g. generate_image output) still resolve
      // in production builds. Do not remove.
      {
        name: 'copy-unbundled-src-assets',
        apply: 'build',
        closeBundle(error?: Error): void {
          if (error) {
            return;
          }
          const distDir = path.resolve(__dirname, 'dist');
          const srcAssets = path.resolve(__dirname, 'src/assets');
          const distAssets = path.resolve(distDir, 'src/assets');
          if (fs.existsSync(distDir) && fs.existsSync(srcAssets)) {
            fs.cpSync(srcAssets, distAssets, {recursive: true, force: true});
          }
        },
      },
      // Serves ONNX Runtime WebGPU/WASM and MediaPipe runtimes from outside /public
      // so dynamic ES module imports (e.g. /ort/ort-wasm-simd-threaded.jsep.mjs)
      // never trip Vite's "/public cannot be imported" transform error.
      {
        name: 'serve-wasm-runtimes',
        configureServer(server) {
          server.middlewares.use(createWasmMiddleware());
        },
        configurePreviewServer(server) {
          server.middlewares.use(createWasmMiddleware());
        },
        closeBundle(error?: Error): void {
          if (error) {
            return;
          }
          const distDir = path.resolve(__dirname, 'dist');
          if (!fs.existsSync(distDir)) {
            return;
          }
          const pairs = [
            [path.resolve(__dirname, 'ort-assets'), path.resolve(distDir, 'ort')],
            [path.resolve(__dirname, 'mediapipe-assets'), path.resolve(distDir, 'mediapipe')],
          ];
          for (const [src, dst] of pairs) {
            if (fs.existsSync(src)) {
              fs.cpSync(src, dst, {recursive: true, force: true});
            }
          }
        },
      },
    ],
    // Pre-bundle pre-installed React hook libraries at boot so lazy discovery
    // with HMR disabled cannot split React across mismatched .vite/deps hashes.
    optimizeDeps: {
      include: ['react', 'react-dom', 'react-dom/client', 'lucide-react'],
      exclude: ['onnxruntime-web'],
    },
    resolve: {
      dedupe: ['react', 'react-dom'],
      alias: {
        '@': path.resolve(__dirname, '.'),
      },
    },
    server: {
      // HMR is disabled in AI Studio via DISABLE_HMR env var.
      // Do not modify—file watching is disabled to prevent flickering during agent edits.
      hmr: process.env.DISABLE_HMR !== 'true',
      // Disable file watching when DISABLE_HMR is true to save CPU during agent edits.
      watch: process.env.DISABLE_HMR === 'true' ? null : {},
    },
  };
});
