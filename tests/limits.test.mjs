// node --test tests/   Per-visitor limit and error reports (no network).
// The Durable Object class runs for real here, on an in-memory storage.
import test from "node:test";
import assert from "node:assert/strict";
import * as mod from "../src/worker.js";
import { LIMIT_PER_DAY } from "../src/limits.js";
const worker = mod.default;

function memoryStorage() {
  const m = new Map();
  return {
    alarm: null,
    async get(k) { return m.get(k); },
    async put(k, v) { m.set(k, structuredClone(v)); },
    async setAlarm(t) { this.alarm = t; },
    async deleteAll() { m.clear(); },
    size: () => m.size,
  };
}

// A stand-in for the VISITORS namespace that runs the real VisitorLimit class.
function namespace() {
  const objects = new Map();
  return {
    objects,
    idFromName: (name) => name,
    get(id) {
      if (!objects.has(id)) objects.set(id, new mod.VisitorLimit({ storage: memoryStorage() }));
      const o = objects.get(id);
      return { fetch: (url, init) => o.fetch(new Request(url, init)) };
    },
  };
}

const env = (extra = {}) => ({
  AI: { run: async () => ({ response: { preference: "quiet", in_scope: true } }) },
  ASSETS: { fetch: async () => new Response("asset") },
  VISITORS: namespace(),
  ...extra,
});
const ask = (e, ip, text = "calm streets") => worker.fetch(new Request("https://detour.lowkey-srinivas.workers.dev/api/parse", {
  method: "POST", headers: { "Content-Type": "application/json", "CF-Connecting-IP": ip, Origin: "https://detour-scpm.onrender.com" },
  body: JSON.stringify({ text }),
}), e);

test("one visitor is cut off after the daily limit; others are not", async () => {
  const limit = LIMIT_PER_DAY;
  assert.ok(Number.isInteger(limit) && limit > 0);
  let modelCalls = 0;
  const e = env({ AI: { run: async () => { modelCalls += 1; return { response: { preference: "main", in_scope: true } }; } } });
  for (let i = 0; i < limit; i++) assert.equal((await ask(e, "203.0.113.7")).status, 200, `request ${i + 1}`);
  const r = await ask(e, "203.0.113.7");
  assert.equal(r.status, 429);
  assert.ok(Number(r.headers.get("retry-after")) > 0);
  assert.equal(r.headers.get("access-control-allow-origin"), "https://detour-scpm.onrender.com");
  assert.equal(modelCalls, limit, "the over-limit request never reaches the model");
  assert.equal((await ask(e, "198.51.100.9")).status, 200, "a second visitor still gets answers");
});

test("the visitor key is a hash, not the address", async () => {
  const e = env();
  await ask(e, "203.0.113.7");
  const [key] = [...e.VISITORS.objects.keys()];
  assert.match(key, /^[0-9a-f]{64}$/);
  assert.ok(!key.includes("203.0.113.7"));
});

test("the count starts again on a new UTC day and old days are deleted", () => {
  const day = 86_400_000, t0 = Date.UTC(2026, 11, 16, 23, 59);
  let s = null, r;
  for (let i = 0; i < 3; i++) { r = mod.take(s, t0, 3); assert.equal(r.ok, true); s = r.next; }
  r = mod.take(s, t0, 3);
  assert.equal(r.ok, false);
  assert.equal(r.retryAfter, 60);
  r = mod.take(s, t0 + 2 * 60_000, 3);
  assert.equal(r.ok, true, "a new day resets the count");
  assert.equal(r.next.count, 1);
  assert.equal(mod.endOfDay(t0), Math.ceil(t0 / day) * day);
});

test("if the limiter is down, requests fall back instead of reaching the model", async () => {
  let modelCalls = 0;
  const e = env({ AI: { run: async () => { modelCalls += 1; return {}; } },
    VISITORS: { idFromName: (n) => n, get: () => ({ fetch: async () => { throw new Error("down"); } }) } });
  const r = await ask(e, "203.0.113.7");
  assert.equal(r.status, 503);
  assert.equal(modelCalls, 0);
});

test("page errors are logged without the visitor's address or text", async () => {
  const logged = [];
  const orig = console.error;
  console.error = (...a) => logged.push(a.join(" "));
  try {
    const body = JSON.stringify({ kind: "model_load", message: "x".repeat(2000), stack: "at main (app.js:400)", page: "detour-scpm.onrender.com" });
    const r = await worker.fetch(new Request("https://detour.lowkey-srinivas.workers.dev/api/error", {
      method: "POST", headers: { "Content-Type": "text/plain", "CF-Connecting-IP": "203.0.113.7", Origin: "https://detour-scpm.onrender.com",
        "User-Agent": "Mozilla/5.0 (Linux; Android 14) Chrome/131.0 Mobile Safari/537.36" }, body }), env());
    assert.equal(r.status, 204);
    assert.equal(r.headers.get("access-control-allow-origin"), "https://detour-scpm.onrender.com");
  } finally { console.error = orig; }
  assert.equal(logged.length, 1);
  const line = JSON.parse(logged[0]);
  assert.equal(line.event, "page_error");
  assert.equal(line.kind, "model_load");
  assert.equal(line.page, "detour-scpm.onrender.com");
  assert.equal(line.browser, "Chrome mobile");
  assert.ok(line.message.length <= 300);
  assert.ok(!logged[0].includes("203.0.113.7"));
});

test("error reports from other sites or with junk bodies are refused", async () => {
  const send = (origin, body) => worker.fetch(new Request("https://detour.lowkey-srinivas.workers.dev/api/error", {
    method: "POST", headers: { Origin: origin, "Content-Type": "text/plain" }, body }), env());
  assert.equal((await send("https://example.com", '{"kind":"x"}')).status, 403);
  assert.equal((await send("https://detour.lowkey-srinivas.workers.dev", "not json")).status, 400);
  assert.equal((await send("https://detour.lowkey-srinivas.workers.dev", "x".repeat(10000))).status, 413);
});
