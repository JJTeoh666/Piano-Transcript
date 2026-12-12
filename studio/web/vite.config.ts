import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// In development the Python server runs separately: python -m piano_studio --no-window --port 8765
const backend = `http://127.0.0.1:${process.env.STUDIO_PORT ?? 8765}`;

export default defineConfig({
  base: './',
  plugins: [react()],
  worker: { format: 'es' },
  build: { outDir: 'dist', target: 'es2022', chunkSizeWarningLimit: 9000 },
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      '/api': { target: backend, changeOrigin: true },
      '/media': { target: backend, changeOrigin: true },
    },
  },
  test: { environment: 'node' },
});
