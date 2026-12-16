// Load the page in headless Chromium at desktop and mobile widths, run one
// route, and save screenshots. Fails on console errors or sideways overflow.
//
//   node repro/browser_check.mjs <url> <out-dir> [chromium-path]
import { chromium } from "playwright";
import fs from "node:fs";

const [url, outDir, exe] = process.argv.slice(2);
fs.mkdirSync(outDir, { recursive: true });
const browser = await chromium.launch({ executablePath: exe || undefined, args: ["--no-sandbox"] });
let failed = false;
const summary = [];

for (const [name, viewport, mobile] of [["desktop", { width: 1280, height: 900 }, false],
                                        ["mobile", { width: 390, height: 844 }, true]]) {
  const page = await browser.newPage({ viewport, deviceScaleFactor: mobile ? 2 : 1, isMobile: mobile, hasTouch: mobile });
  const errors = [];
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto(url, { waitUntil: "load" });
  await page.waitForFunction(() => document.body.dataset.ready === "1" || /Couldn't/.test(document.getElementById("hint").textContent), null, { timeout: 60000 });
  if (!(await page.evaluate(() => document.body.dataset.ready === "1"))) throw new Error(await page.locator("#hint").innerText());
  // pick two street pixels far apart from the first map
  const pts = await page.evaluate(async () => {
    const m = (await (await fetch("assets/maps.json")).json()).maps[0];
    const on = [];
    m.streets.forEach((row, r) => [...row].forEach((v, c) => v === "1" && on.push([r, c])));
    let best = [on[0], on[1]], bd = -1;
    for (let i = 0; i < on.length; i += 7) for (let j = 0; j < on.length; j += 7) {
      const d = (on[i][0] - on[j][0]) ** 2 + (on[i][1] - on[j][1]) ** 2;
      if (d > bd) { bd = d; best = [on[i], on[j]]; }
    }
    return best;
  });
  // bring the whole map into the viewport so taps near its bottom edge land
  await page.evaluate(() => { const m = document.getElementById("map"); window.scrollBy(0, m.getBoundingClientRect().top - 8); });
  const box = await page.locator("#map").boundingBox();
  for (const [r, c] of pts) {
    const x = box.x + ((c + 0.5) / 64) * box.width, y = box.y + ((r + 0.5) / 64) * box.height;
    if (mobile) await page.touchscreen.tap(x, y); else await page.mouse.click(x, y);
  }
  try {
    await page.waitForFunction(() => /(steps|tries) in/.test(document.getElementById("hint").textContent), null, { timeout: 120000 });
  } catch (e) {
    await page.screenshot({ path: `${outDir}/${name}-timeout.png`, fullPage: true });
    console.log("TIMEOUT", name, await page.locator("#hint").innerText(), await page.locator("#verdict").innerText(), JSON.stringify(errors));
    throw e;
  }
  // scrub to an early step for a second screenshot
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  const verdict = await page.locator("#verdict").innerText();
  const hint = await page.locator("#hint").innerText();
  await page.screenshot({ path: `${outDir}/${name}.png`, fullPage: true });
  await page.locator("#scrub").fill("5");
  await page.locator("#map").screenshot({ path: `${outDir}/${name}-step5.png` });
  summary.push({ name, overflow, verdict, hint, errors });
  if (overflow > 0 || errors.length) failed = true;
  await page.close();
}
await browser.close();
console.log(JSON.stringify(summary, null, 1));
process.exit(failed ? 1 : 0);
