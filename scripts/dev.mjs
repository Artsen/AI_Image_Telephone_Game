import { spawn, spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import process from "node:process";

const python =
  process.platform === "win32" && existsSync(".venv/Scripts/python.exe")
    ? ".venv/Scripts/python.exe"
    : process.platform !== "win32" && existsSync(".venv/bin/python")
      ? ".venv/bin/python"
      : "python";
const npm = process.platform === "win32" ? "npm.cmd" : "npm";
const webCommand = process.env.npm_execpath
  ? [
      process.execPath,
      [process.env.npm_execpath, "run", "dev", "--workspace", "apps/web"],
    ]
  : [npm, ["run", "dev", "--workspace", "apps/web"]];
const children = [];
let stopping = false;
function stop(code = 0) {
  if (stopping) return;
  stopping = true;
  for (const child of children) {
    if (child.exitCode !== null) continue;
    if (process.platform === "win32")
      spawnSync("taskkill", ["/PID", String(child.pid), "/T", "/F"], {
        stdio: "ignore",
      });
    else {
      try {
        process.kill(-child.pid, "SIGTERM");
      } catch {
        // The process may already have exited between the status check and signal.
      }
    }
  }
  process.exit(code);
}
try {
  children.push(
    spawn(
      python,
      [
        "-m",
        "uvicorn",
        "app.main:app",
        "--app-dir",
        "apps/api",
        "--reload",
        "--host",
        process.env.IMAGE_TELEPHONE_API_HOST || "127.0.0.1",
        "--port",
        process.env.IMAGE_TELEPHONE_API_PORT || "8000",
      ],
      { stdio: "inherit", detached: process.platform !== "win32" },
    ),
  );
  children.push(
    spawn(webCommand[0], webCommand[1], {
      stdio: "inherit",
      detached: process.platform !== "win32",
    }),
  );
} catch (error) {
  console.error(`Image Telephone could not start: ${error.message}`);
  stop(1);
}
for (const signal of ["SIGINT", "SIGTERM"]) process.on(signal, () => stop(0));
for (const child of children)
  child.on("exit", (code) => {
    if (!stopping) stop(code || 1);
  });
console.log(
  "Image Telephone starting at http://127.0.0.1:5173 (API http://127.0.0.1:8000). Press Ctrl+C to stop.",
);
