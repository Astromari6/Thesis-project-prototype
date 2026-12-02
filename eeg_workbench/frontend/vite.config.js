import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` serves the app on :5173 and forwards API calls to the FastAPI server on :8000.
const api = "http://127.0.0.1:8000";
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/sessions": api, "/ml": api, "/workload": api, "/demo": api,
      "/import": api, "/devices": api,
      "/ws": { target: api, ws: true },
    },
  },
});
