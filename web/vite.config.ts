import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// En desarrollo, Vite sirve el panel con recarga en caliente y redirige la API y el
// WebSocket al backend (pulpeo serve, puerto 8000). En producción, FastAPI sirve web/dist.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/ws": { target: "ws://127.0.0.1:8000", ws: true },
    },
  },
  build: { outDir: "dist", emptyOutDir: true, chunkSizeWarningLimit: 1200 },
});
