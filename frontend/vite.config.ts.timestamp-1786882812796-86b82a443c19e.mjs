// vite.config.ts
import { defineConfig } from "file:///sessions/brave-sleepy-franklin/mnt/Desktop/projects/autonomous-vision-platform/apps/frontend/node_modules/vite/dist/node/index.js";
import react from "file:///sessions/brave-sleepy-franklin/mnt/Desktop/projects/autonomous-vision-platform/apps/frontend/node_modules/@vitejs/plugin-react/dist/index.js";
var BACKEND = process.env.VITE_BACKEND_ORIGIN ?? "http://localhost:8000";
var vite_config_default = defineConfig({
  plugins: [react()],
  server: {
    host: true,
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": { target: BACKEND, changeOrigin: true },
      "/health": { target: BACKEND, changeOrigin: true },
      "/ready": { target: BACKEND, changeOrigin: true },
      "/metrics": { target: BACKEND, changeOrigin: true },
      "/ws": { target: BACKEND, ws: true, changeOrigin: true }
    }
  },
  preview: { host: true, port: 5173, strictPort: true },
  build: {
    outDir: "dist",
    sourcemap: true,
    // Recharts is large and only needed by the timeline; splitting it keeps the
    // initial bundle small so the camera feed paints quickly.
    rollupOptions: {
      output: {
        manualChunks: {
          react: ["react", "react-dom"],
          charts: ["recharts"]
        }
      }
    }
  },
  test: {
    environment: "jsdom",
    globals: true,
    include: ["src/**/*.test.{ts,tsx}"]
  }
});
export {
  vite_config_default as default
};
//# sourceMappingURL=data:application/json;base64,ewogICJ2ZXJzaW9uIjogMywKICAic291cmNlcyI6IFsidml0ZS5jb25maWcudHMiXSwKICAic291cmNlc0NvbnRlbnQiOiBbImNvbnN0IF9fdml0ZV9pbmplY3RlZF9vcmlnaW5hbF9kaXJuYW1lID0gXCIvc2Vzc2lvbnMvYnJhdmUtc2xlZXB5LWZyYW5rbGluL21udC9EZXNrdG9wL3Byb2plY3RzL2F1dG9ub21vdXMtdmlzaW9uLXBsYXRmb3JtL2FwcHMvZnJvbnRlbmRcIjtjb25zdCBfX3ZpdGVfaW5qZWN0ZWRfb3JpZ2luYWxfZmlsZW5hbWUgPSBcIi9zZXNzaW9ucy9icmF2ZS1zbGVlcHktZnJhbmtsaW4vbW50L0Rlc2t0b3AvcHJvamVjdHMvYXV0b25vbW91cy12aXNpb24tcGxhdGZvcm0vYXBwcy9mcm9udGVuZC92aXRlLmNvbmZpZy50c1wiO2NvbnN0IF9fdml0ZV9pbmplY3RlZF9vcmlnaW5hbF9pbXBvcnRfbWV0YV91cmwgPSBcImZpbGU6Ly8vc2Vzc2lvbnMvYnJhdmUtc2xlZXB5LWZyYW5rbGluL21udC9EZXNrdG9wL3Byb2plY3RzL2F1dG9ub21vdXMtdmlzaW9uLXBsYXRmb3JtL2FwcHMvZnJvbnRlbmQvdml0ZS5jb25maWcudHNcIjtpbXBvcnQgeyBkZWZpbmVDb25maWcgfSBmcm9tICd2aXRlJztcbmltcG9ydCByZWFjdCBmcm9tICdAdml0ZWpzL3BsdWdpbi1yZWFjdCc7XG5cbi8vIFRoZSBkZXYgc2VydmVyIHByb3hpZXMgQVBJIGFuZCBXZWJTb2NrZXQgdHJhZmZpYyB0byB0aGUgYmFja2VuZCBzbyB0aGUgYnJvd3NlclxuLy8gc2VlcyBhIHNpbmdsZSBvcmlnaW4uIFRoYXQga2VlcHMgQ09SUyBvdXQgb2YgdGhlIGxvY2FsIGRldmVsb3BtZW50IHBhdGhcbi8vIGVudGlyZWx5LCBhbmQgbWVhbnMgVklURV9BUElfQkFTRV9VUkwgb25seSBoYXMgdG8gYmUgc2V0IGZvciBkZXBsb3ltZW50cyB3aGVyZVxuLy8gdGhlIHR3byBhcmUgZ2VudWluZWx5IG9uIGRpZmZlcmVudCBob3N0cy5cbmNvbnN0IEJBQ0tFTkQgPSBwcm9jZXNzLmVudi5WSVRFX0JBQ0tFTkRfT1JJR0lOID8/ICdodHRwOi8vbG9jYWxob3N0OjgwMDAnO1xuXG5leHBvcnQgZGVmYXVsdCBkZWZpbmVDb25maWcoe1xuICBwbHVnaW5zOiBbcmVhY3QoKV0sXG4gIHNlcnZlcjoge1xuICAgIGhvc3Q6IHRydWUsXG4gICAgcG9ydDogNTE3MyxcbiAgICBzdHJpY3RQb3J0OiB0cnVlLFxuICAgIHByb3h5OiB7XG4gICAgICAnL2FwaSc6IHsgdGFyZ2V0OiBCQUNLRU5ELCBjaGFuZ2VPcmlnaW46IHRydWUgfSxcbiAgICAgICcvaGVhbHRoJzogeyB0YXJnZXQ6IEJBQ0tFTkQsIGNoYW5nZU9yaWdpbjogdHJ1ZSB9LFxuICAgICAgJy9yZWFkeSc6IHsgdGFyZ2V0OiBCQUNLRU5ELCBjaGFuZ2VPcmlnaW46IHRydWUgfSxcbiAgICAgICcvbWV0cmljcyc6IHsgdGFyZ2V0OiBCQUNLRU5ELCBjaGFuZ2VPcmlnaW46IHRydWUgfSxcbiAgICAgICcvd3MnOiB7IHRhcmdldDogQkFDS0VORCwgd3M6IHRydWUsIGNoYW5nZU9yaWdpbjogdHJ1ZSB9LFxuICAgIH0sXG4gIH0sXG4gIHByZXZpZXc6IHsgaG9zdDogdHJ1ZSwgcG9ydDogNTE3Mywgc3RyaWN0UG9ydDogdHJ1ZSB9LFxuICBidWlsZDoge1xuICAgIG91dERpcjogJ2Rpc3QnLFxuICAgIHNvdXJjZW1hcDogdHJ1ZSxcbiAgICAvLyBSZWNoYXJ0cyBpcyBsYXJnZSBhbmQgb25seSBuZWVkZWQgYnkgdGhlIHRpbWVsaW5lOyBzcGxpdHRpbmcgaXQga2VlcHMgdGhlXG4gICAgLy8gaW5pdGlhbCBidW5kbGUgc21hbGwgc28gdGhlIGNhbWVyYSBmZWVkIHBhaW50cyBxdWlja2x5LlxuICAgIHJvbGx1cE9wdGlvbnM6IHtcbiAgICAgIG91dHB1dDoge1xuICAgICAgICBtYW51YWxDaHVua3M6IHtcbiAgICAgICAgICByZWFjdDogWydyZWFjdCcsICdyZWFjdC1kb20nXSxcbiAgICAgICAgICBjaGFydHM6IFsncmVjaGFydHMnXSxcbiAgICAgICAgfSxcbiAgICAgIH0sXG4gICAgfSxcbiAgfSxcbiAgdGVzdDoge1xuICAgIGVudmlyb25tZW50OiAnanNkb20nLFxuICAgIGdsb2JhbHM6IHRydWUsXG4gICAgaW5jbHVkZTogWydzcmMvKiovKi50ZXN0Lnt0cyx0c3h9J10sXG4gIH0sXG59KTtcbiJdLAogICJtYXBwaW5ncyI6ICI7QUFBeWMsU0FBUyxvQkFBb0I7QUFDdGUsT0FBTyxXQUFXO0FBTWxCLElBQU0sVUFBVSxRQUFRLElBQUksdUJBQXVCO0FBRW5ELElBQU8sc0JBQVEsYUFBYTtBQUFBLEVBQzFCLFNBQVMsQ0FBQyxNQUFNLENBQUM7QUFBQSxFQUNqQixRQUFRO0FBQUEsSUFDTixNQUFNO0FBQUEsSUFDTixNQUFNO0FBQUEsSUFDTixZQUFZO0FBQUEsSUFDWixPQUFPO0FBQUEsTUFDTCxRQUFRLEVBQUUsUUFBUSxTQUFTLGNBQWMsS0FBSztBQUFBLE1BQzlDLFdBQVcsRUFBRSxRQUFRLFNBQVMsY0FBYyxLQUFLO0FBQUEsTUFDakQsVUFBVSxFQUFFLFFBQVEsU0FBUyxjQUFjLEtBQUs7QUFBQSxNQUNoRCxZQUFZLEVBQUUsUUFBUSxTQUFTLGNBQWMsS0FBSztBQUFBLE1BQ2xELE9BQU8sRUFBRSxRQUFRLFNBQVMsSUFBSSxNQUFNLGNBQWMsS0FBSztBQUFBLElBQ3pEO0FBQUEsRUFDRjtBQUFBLEVBQ0EsU0FBUyxFQUFFLE1BQU0sTUFBTSxNQUFNLE1BQU0sWUFBWSxLQUFLO0FBQUEsRUFDcEQsT0FBTztBQUFBLElBQ0wsUUFBUTtBQUFBLElBQ1IsV0FBVztBQUFBO0FBQUE7QUFBQSxJQUdYLGVBQWU7QUFBQSxNQUNiLFFBQVE7QUFBQSxRQUNOLGNBQWM7QUFBQSxVQUNaLE9BQU8sQ0FBQyxTQUFTLFdBQVc7QUFBQSxVQUM1QixRQUFRLENBQUMsVUFBVTtBQUFBLFFBQ3JCO0FBQUEsTUFDRjtBQUFBLElBQ0Y7QUFBQSxFQUNGO0FBQUEsRUFDQSxNQUFNO0FBQUEsSUFDSixhQUFhO0FBQUEsSUFDYixTQUFTO0FBQUEsSUFDVCxTQUFTLENBQUMsd0JBQXdCO0FBQUEsRUFDcEM7QUFDRixDQUFDOyIsCiAgIm5hbWVzIjogW10KfQo=
