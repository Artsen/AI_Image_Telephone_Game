import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import path from "node:path";

test("upload, generate, refresh, and reopen a persisted run", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });
  await page.goto("/");
  await page
    .locator("input[type=file]")
    .setInputFiles(path.join(process.cwd(), "e2e", "fixtures", "source.png"));
  await page.getByLabel("Temporary OpenAI API key").fill("mock-e2e-key");
  await page.getByRole("button", { name: "Start generation" }).click();
  await expect(page.getByText("Run measurements")).toBeVisible();
  await expect(page.getByAltText("Generated result")).toBeVisible();
  await page.reload();
  await expect(page.getByText("Run measurements")).toBeVisible();
  await page.getByRole("button", { name: "History" }).click();
  await page
    .getByText(/source/i)
    .first()
    .click();
  await expect(page.getByText("Original and result")).toBeVisible();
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
