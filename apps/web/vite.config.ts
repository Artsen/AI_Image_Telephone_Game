import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const apiOrigin = `http://127.0.0.1:${process.env.IMAGE_TELEPHONE_API_PORT || "8000"}`;
const proxy = {
  "/api": apiOrigin,
  "/health": apiOrigin,
  "/ready": apiOrigin,
};

export default defineConfig({
  plugins: [react()],
  server: {
    proxy,
  },
  preview: { proxy },
  test: {
    environment: "jsdom",
    setupFiles: "./src/testing/setup.ts",
    css: true,
  },
});
