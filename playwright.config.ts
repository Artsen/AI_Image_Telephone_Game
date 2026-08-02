import { defineConfig, devices } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  timeout: 60_000,
  fullyParallel: false,
  use: { baseURL: "http://127.0.0.1:4173", trace: "retain-on-failure" },
  webServer: [
    {
      command:
        "node scripts/python.mjs -m uvicorn app.main:app --app-dir apps/api --host 127.0.0.1 --port 8011",
      url: "http://127.0.0.1:8011/ready",
      env: {
        ...process.env,
        IMAGE_TELEPHONE_MOCK_GENERATION: "true",
        IMAGE_TELEPHONE_MOCK_DELAY_MS: "450",
        IMAGE_TELEPHONE_DATA_DIR: "./data/e2e",
      },
      reuseExistingServer: false,
    },
    {
      command:
        "npm run build --workspace apps/web && npm exec vite preview --workspace apps/web -- --host 127.0.0.1 --port 4173",
      url: "http://127.0.0.1:4173",
      env: { ...process.env, IMAGE_TELEPHONE_API_PORT: "8011" },
      reuseExistingServer: false,
    },
  ],
  projects: [
    { name: "desktop", use: { ...devices["Desktop Chrome"] } },
    { name: "mobile", use: { ...devices["Pixel 7"] } },
  ],
});
