// node --test tests/   (mocked Workers AI binding; no network)
import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import worker, { normalise } from "../src/worker.js";
const { parseRules } = createRequire(import.meta.url)("../web/rules.js");

// The visitor limit always says yes here; tests/limits.test.mjs covers it.
const allow = { idFromName: (n) => n, get: () => ({ fetch: async () => Response.json({ ok: true }) }) };
const env = (run) => ({ AI: { run }, ASSETS: { fetch: async () => new Response("asset") }, VISITORS: allow });
const call = (e, path, init) => worker.fetch(new Request("https://detour.lowkey-srinivas.workers.dev" + path, init), e);
const post = (text, origin = "https://detour-scpm.onrender.com") =>
  ({ method: "POST", headers: { Origin: origin, "Content-Type": "application/json" }, body: JSON.stringify({ text }) });

test("parse returns the model's preference with CORS for our pages only", async () => {
  const e = env(async () => ({ response: { preference: "quiet", in_scope: true } }));
  let r = await call(e, "/api/parse", post("calm streets"));
  assert.equal(r.status, 200);
  assert.equal(r.headers.get("access-control-allow-origin"), "https://detour-scpm.onrender.com");
  assert.equal(r.headers.get("x-robots-tag"), "noindex, nofollow");
  assert.equal((await r.json()).preference, "quiet");
  r = await call(e, "/api/parse", post("calm", "https://example.com"));
  assert.equal(r.headers.get("access-control-allow-origin"), null);
});

test("other paths go to the static files; bad requests are refused", async () => {
  const e = env(async () => ({}));
  assert.equal(await (await call(e, "/")).text(), "asset");
  assert.equal((await call(e, "/api/parse")).status, 405);
  assert.equal((await call(e, "/api/parse", post("   "))).status, 400);
});

test("free-limit errors become 429, unusable answers 502", async () => {
  assert.equal((await call(env(async () => { throw new Error("3036 limit"); }), "/api/parse", post("x"))).status, 429);
  assert.equal((await call(env(async () => ({ response: "no json" })), "/api/parse", post("x"))).status, 502);
});

test("normalise accepts strings and objects, rejects other values", () => {
  assert.deepEqual(normalise('{"preference":"MAIN","in_scope":false}'), { preference: "main", in_scope: false });
  assert.equal(normalise({ preference: "scenic" }), null);
});

test("keyword fallback handles the plain cases and negation", () => {
  assert.equal(parseRules("quiet streets please").preference, "quiet");
  assert.equal(parseRules("avoid the main road").preference, "quiet");
  assert.equal(parseRules("stick to main roads").preference, "main");
  assert.equal(parseRules("no side streets").preference, "main");
  assert.equal(parseRules("fastest").preference, "any");
});
