import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import process from "node:process";

const executable =
  process.platform === "win32" && existsSync(".venv/Scripts/python.exe")
    ? ".venv/Scripts/python.exe"
    : process.platform !== "win32" && existsSync(".venv/bin/python")
      ? ".venv/bin/python"
      : "python";
const result = spawnSync(executable, process.argv.slice(2), {
  stdio: "inherit",
});
process.exit(result.status ?? 1);
