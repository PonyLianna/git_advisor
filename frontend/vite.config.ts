import { defineConfig } from "vite";
import vue from "@vitejs/plugin-vue";
import { resolve } from "node:path";

export default defineConfig({
  plugins: [vue()],
  base: "/",
  publicDir: "public",
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8773",
      "/health": "http://127.0.0.1:8773",
      "/docs": "http://127.0.0.1:8773",
      "/openapi.json": "http://127.0.0.1:8773",
    },
  },
  build: {
    outDir: resolve(__dirname, "../git_advisor/viewer/web"),
    emptyOutDir: true,
    target: "es2022",
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks: {
          vue: ["vue", "pinia", "@vueuse/core"],
          charts: ["chart.js", "vue-chartjs"],
          graph: ["cytoscape", "cytoscape-dagre"],
        },
      },
    },
  },
});
