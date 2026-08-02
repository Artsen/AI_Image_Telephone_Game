import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import path from "node:path";

test("run three steps, append two, refresh, and delete", async ({
  page,
}, testInfo) => {
  const runName = `E2E telephone run ${testInfo.project.name}-${Date.now()}-${testInfo.workerIndex}`;
  const errors: string[] = [];
  let deleting = false;
  page.on("console", (message) => {
    if (message.type() === "error" && !deleting) errors.push(message.text());
  });
  await page.goto("/");
  await page
    .locator("input[type=file]")
    .setInputFiles(path.join(process.cwd(), "e2e", "fixtures", "source.png"));
  await page.getByLabel("Run name").fill(runName);
  await page.getByRole("spinbutton", { name: "Iterations" }).fill("3");
  await page.getByRole("button", { name: "Start 3-step run" }).click();

  await expect(page.getByRole("button", { name: /^Source/ })).toBeVisible();
  await expect(page.getByRole("button", { name: /^Step 1 / })).toBeVisible();
  await expect(page.getByRole("button", { name: /^Step 2 / })).toBeVisible();
  await expect(page.getByRole("button", { name: /^Step 3 / })).toBeVisible();
  await expect(
    page.getByRole("region", { name: "Run progress" }),
  ).toContainText("3 of 3 complete");

  await page.getByLabel("Additional steps").fill("2");
  await page.getByRole("button", { name: "Add 2 steps" }).click();
  await expect(page.getByRole("button", { name: /^Step 4 / })).toBeVisible();
  await expect(page.getByRole("button", { name: /^Step 5 / })).toBeVisible();
  await expect(
    page.getByRole("region", { name: "Run progress" }),
  ).toContainText("5 of 5 complete");

  await page.reload();
  await expect(page.getByRole("heading", { name: runName })).toBeVisible();
  await expect(page.getByRole("button", { name: /^Step 5 / })).toBeVisible();
  await page.getByRole("button", { name: "Delete run" }).click();
  const dialog = page.getByRole("alertdialog");
  await expect(dialog).toContainText("5 step records");
  deleting = true;
  await dialog.getByRole("button", { name: "Delete run" }).click();
  await expect(
    page.getByRole("heading", { name: "Run history" }),
  ).toBeVisible();
  await expect(page.getByText(runName)).toHaveCount(0);
  expect(errors).toEqual([]);
});

test("main views have no serious accessibility violations", async ({
  page,
}) => {
  await page.goto("/");
  let results = await new AxeBuilder({ page }).analyze();
  expect(
    results.violations.filter((item) =>
      ["serious", "critical"].includes(item.impact || ""),
    ),
  ).toEqual([]);
  await page.getByRole("button", { name: "History" }).click();
  results = await new AxeBuilder({ page }).analyze();
  expect(
    results.violations.filter((item) =>
      ["serious", "critical"].includes(item.impact || ""),
    ),
  ).toEqual([]);
});
