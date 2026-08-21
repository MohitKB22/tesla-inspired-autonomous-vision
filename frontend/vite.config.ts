import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// The dev server proxies API and WebSocket traffic to the backend so the browser
// sees a single origin. That keeps CORS out of the local development path
// entirely, and means VITE_API_BASE_URL only has to be set for deployments where
// the two are genuinely on different hosts.
const BACKEND = process.env.VITE_BACKEND_ORIGIN ?? 'http://localhost:8000';

export default defineConfig({
  plugins: [react()],
  server: {
    host: true,
    port: 5173,
    strictPort: true,
    proxy: {
      '/api': { target: BACKEND, changeOrigin: true },
      '/health': { target: BACKEND, changeOrigin: true },
      '/ready': { target: BACKEND, changeOrigin: true },
      '/metrics': { target: BACKEND, changeOrigin: true },
      '/ws': { target: BACKEND, ws: true, changeOrigin: true },
    },
  },
  preview: { host: true, port: 5173, strictPort: true },
  build: {
    outDir: 'dist',
    sourcemap: true,
    // Recharts is large and only needed by the timeline; splitting it keeps the
    // initial bundle small so the camera feed paints quickly.
    rollupOptions: {
      output: {
        manualChunks: {
          react: ['react', 'react-dom'],
          charts: ['recharts'],
        },
      },
    },
  },
  test: {
    environment: 'jsdom',
    globals: true,
    include: ['src/**/*.test.{ts,tsx}'],
  },
});
