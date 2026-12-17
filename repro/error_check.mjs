// Load the live page, throw one uncaught error in it, and wait for the page's
// own error reporter to send it to /api/error. Prints the reply status.
//
//   node repro/error_check.mjs <url> <marker>
import { chromium } from "playwright";

const [url, marker] = process.argv.slice(2);
const browser = await chromium.launch({ args: ["--no-sandbox"] });
const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
await page.goto(url, { waitUntil: "load" });
await page.waitForFunction(() => document.body.dataset.ready === "1", null, { timeout: 60000 });
const sent = page.waitForResponse((r) => r.url().endsWith("/api/error") && r.request().method() === "POST", { timeout: 30000 });
// a real uncaught error, so it goes through window's "error" listener like any other
await page.evaluate((m) => setTimeout(() => { throw new Error(m); }, 0), marker);
const res = await sent;
const body = JSON.parse(res.request().postData());
console.log(JSON.stringify({ status: res.status(), sent: { kind: body.kind, message: body.message } }));
await browser.close();
process.exit(res.status() === 204 ? 0 : 1);
