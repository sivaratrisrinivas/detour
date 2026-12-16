// Detour's only server code: turn a plain-English route request into one of
// the three preferences the model understands. Everything else is static
// files in web/, served by the assets binding.
//
// Uses Workers AI through the `ai` binding (free plan: 10,000 Neurons a day;
// past that, calls fail with error 3036 and nothing is charged). No API key
// exists anywhere: the binding is authorised by the account itself.
//
// Two guards, both on the free plan:
// - VisitorLimit (a Durable Object) caps each visitor at LIMIT_PER_DAY requests
//   per UTC day, so one person can't use up the shared daily allowance. Over the
//   cap the API answers 429 and the page quietly falls back to keyword matching.
// - POST /api/error takes short error reports from the page and writes one JSON
//   line to Workers Logs (dashboard: Workers & Pages > detour > Observability).

import { LIMIT_PER_DAY } from "./limits.js";

// Only functions, classes and the default handler may be exported from this
// file: the Workers runtime rejects other exported values once a Durable
// Object class is present. Plain values live in limits.js.

const MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast";
const ALLOWED_ORIGINS = new Set([
  "https://detour.lowkey-srinivas.workers.dev",
  "https://detour-scpm.onrender.com",
]);
const MAX_CHARS = 200;
const DAY_MS = 86_400_000;

const SYSTEM_PROMPT = `You turn a person's request about a walking or driving route into one setting for a route planner.

The planner knows only one thing about streets: whether each street is a main road (a wide, busy arterial such as a trunk, primary or secondary road) or a side street (residential lanes and small streets). It has exactly three settings:

- "quiet": stay off main roads where possible; prefer side streets, back lanes, calm or residential streets, less traffic, less noise.
- "main": stay on main roads where possible; prefer big, wide, busy, well-known roads, arterials, highways, avenues; avoid small lanes and back streets.
- "any": no preference; just the shortest route. Use this when the request only asks for the fastest or shortest way, says it doesn't matter, or gives no usable preference.

Set "in_scope" to false when the request asks for something the planner cannot judge from road size alone (for example hills, shade, scenery, safety at night, lighting, shops, cafes, parks, bike lanes, a specific place to pass by). If such a request also clearly implies quiet or main roads, still pick that setting; otherwise pick "any".

Requests may be in any language, may be misspelled, and may be phrased as complaints ("I hate traffic"). A request that cannot be understood at all gets "any" with in_scope false.

Reply with JSON only: {"preference": "any" | "quiet" | "main", "in_scope": true | false}`;

const SCHEMA = {
  type: "object",
  properties: {
    preference: { type: "string", enum: ["any", "quiet", "main"] },
    in_scope: { type: "boolean" },
  },
  required: ["preference", "in_scope"],
};

function cors(origin) {
  const h = { "Vary": "Origin" };
  if (ALLOWED_ORIGINS.has(origin)) {
    h["Access-Control-Allow-Origin"] = origin;
    h["Access-Control-Allow-Methods"] = "POST, OPTIONS";
    h["Access-Control-Allow-Headers"] = "Content-Type";
    h["Access-Control-Max-Age"] = "86400";
  }
  return h;
}

function json(body, status, origin) {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Robots-Tag": "noindex, nofollow",
      ...cors(origin),
    },
  });
}

export function normalise(raw) {
  let v = raw;
  if (typeof v === "string") {
    const m = v.match(/\{[\s\S]*\}/);
    if (!m) return null;
    try { v = JSON.parse(m[0]); } catch { return null; }
  }
  if (!v || typeof v !== "object") return null;
  const pref = String(v.preference || "").toLowerCase().trim();
  if (!["any", "quiet", "main"].includes(pref)) return null;
  return { preference: pref, in_scope: v.in_scope !== false };
}

export async function parse(env, text, opts = {}) {
  const input = {
    messages: [
      { role: "system", content: SYSTEM_PROMPT },
      { role: "user", content: text },
    ],
    max_tokens: 40,
    temperature: 0,
  };
  // No response_format: on this model Cloudflare's schema-forced JSON mode
  // answered {"preference":"any","in_scope":false} for nearly every request
  // (checked on the live deploy, Dec 16 2026), while the same prompt without
  // it answers correctly. The prompt asks for JSON and normalise() checks it.
  if (opts.schema) input.response_format = { type: "json_schema", json_schema: SCHEMA };
  const out = await env.AI.run(MODEL, input);
  const raw = out && out.response !== undefined ? out.response : out;
  const r = normalise(raw);
  if (opts.debug) return { result: r, raw: JSON.stringify(raw).replace(/[^\x20-\x7e]/g, "").slice(0, 300) };
  return r;
}

// ------------------------------------------------------------ visitor limit

export const endOfDay = (now) => (Math.floor(now / DAY_MS) + 1) * DAY_MS;

// One counting step. `prev` is what the visitor's object holds ({ day, count }).
export function take(prev, now, limit = LIMIT_PER_DAY) {
  const day = Math.floor(now / DAY_MS);
  const s = prev && prev.day === day ? { ...prev } : { day, count: 0 };
  if (s.count >= limit) return { ok: false, next: s, retryAfter: Math.ceil((endOfDay(now) - now) / 1000) };
  s.count += 1;
  return { ok: true, next: s };
}

// One instance per visitor (named by a hash of their IP address). Durable
// Objects handle one request at a time, so the count is exact. It holds only
// { day, count } and deletes itself when the day ends.
export class VisitorLimit {
  constructor(state) { this.storage = state.storage; }
  async fetch(request) {
    const { now } = await request.json();
    const prev = await this.storage.get("c");
    const r = take(prev, now);
    if (r.ok) {
      if (!prev || prev.day !== r.next.day) await this.storage.setAlarm(endOfDay(now) + 60_000);
      await this.storage.put("c", r.next);
    }
    return Response.json({ ok: r.ok, retryAfter: r.retryAfter || 0 });
  }
  async alarm() { await this.storage.deleteAll(); }
}

async function visitorKey(request) {
  const ip = request.headers.get("CF-Connecting-IP") || "unknown";
  const d = await crypto.subtle.digest("SHA-256", new TextEncoder().encode("detour:" + ip));
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function checkVisitor(request, env) {
  const stub = env.VISITORS.get(env.VISITORS.idFromName(await visitorKey(request)));
  const r = await stub.fetch("https://limit/take", { method: "POST", body: JSON.stringify({ now: Date.now() }) });
  return r.json();
}

// ------------------------------------------------------------- error reports

const clip = (v, n) => String(v == null ? "" : v).replace(/[^\x20-\x7e\n]/g, "").slice(0, n);

function browserFamily(ua) {
  const name = /Edg\//.test(ua) ? "Edge" : /Firefox\//.test(ua) ? "Firefox" : /Chrome\//.test(ua) ? "Chrome"
    : /Safari\//.test(ua) ? "Safari" : "other";
  return name + (/Mobile|Android|iPhone|iPad/.test(ua) ? " mobile" : " desktop");
}

// Logs one line per report. Kept out: IP address, full user agent, anything the
// visitor typed (the page never sends it).
async function reportError(request, origin) {
  if (!ALLOWED_ORIGINS.has(origin)) return json({ error: "unknown origin" }, 403, origin);
  const raw = await request.text();
  if (raw.length > 4096) return json({ error: "too large" }, 413, origin);
  let b;
  try { b = JSON.parse(raw); } catch { return json({ error: "send JSON" }, 400, origin); }
  if (!b || typeof b !== "object") return json({ error: "send JSON" }, 400, origin);
  console.error(JSON.stringify({
    event: "page_error",
    kind: clip(b.kind, 40),
    message: clip(b.message, 300),
    stack: clip(b.stack, 1000),
    page: new URL(origin).host,
    browser: browserFamily(request.headers.get("User-Agent") || ""),
  }));
  return new Response(null, { status: 204, headers: { "Cache-Control": "no-store", ...cors(origin) } });
}

// ------------------------------------------------------------------- routing

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const origin = request.headers.get("Origin") || "";
    if (url.pathname === "/api/error") {
      if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: cors(origin) });
      if (request.method !== "POST") return json({ error: "use POST" }, 405, origin);
      return reportError(request, origin);
    }
    if (url.pathname !== "/api/parse") return env.ASSETS.fetch(request);
    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: cors(origin) });
    if (request.method !== "POST") return json({ error: "use POST" }, 405, origin);
    // Every POST counts, before the body is read, so junk requests can't dodge it.
    let lim;
    try { lim = await checkVisitor(request, env); } catch (e) {
      console.error(JSON.stringify({ event: "limiter_down", detail: clip(e && e.message || e, 160) }));
      return json({ error: "limiter unavailable" }, 503, origin);
    }
    if (!lim.ok) {
      console.log(JSON.stringify({ event: "visitor_limit", limit: LIMIT_PER_DAY }));
      const r = json({ error: "daily limit for this visitor reached", limit: LIMIT_PER_DAY }, 429, origin);
      r.headers.set("Retry-After", String(lim.retryAfter));
      return r;
    }
    let text = "", body = {};
    try { body = await request.json(); text = String(body.text || ""); } catch { return json({ error: "send JSON {text}" }, 400, origin); }
    text = text.replace(/\s+/g, " ").trim().slice(0, MAX_CHARS);
    if (!text) return json({ error: "empty request" }, 400, origin);
    try {
      // debug: show the model's raw answer (for checking the deploy; never holds secrets).
      if (body.debug === true) return json(await parse(env, text, { debug: true, schema: body.schema === true }), 200, origin);
      const r = await parse(env, text);
      if (!r) {
        console.error(JSON.stringify({ event: "parse_unusable" }));
        return json({ error: "model gave no usable answer" }, 502, origin);
      }
      return json({ ...r, model: MODEL }, 200, origin);
    } catch (e) {
      const msg = String(e && e.message || e);
      const limited = msg.includes("3036") || /limit/i.test(msg);
      // A short reason helps debugging; it never contains keys (the binding has none).
      const detail = msg.replace(/[^\x20-\x7e]/g, "").slice(0, 160);
      console.error(JSON.stringify({ event: "parse_failed", limited, detail }));
      return json({ error: limited ? "daily free limit reached" : "model unavailable", detail }, limited ? 429 : 503, origin);
    }
  },
};
