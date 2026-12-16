// Detour's only server code: turn a plain-English route request into one of
// the three preferences the model understands. Everything else is static
// files in web/, served by the assets binding.
//
// Uses Workers AI through the `ai` binding (free plan: 10,000 Neurons a day;
// past that, calls fail with error 3036 and nothing is charged). No API key
// exists anywhere: the binding is authorised by the account itself.

const MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast";
const ALLOWED_ORIGINS = new Set([
  "https://detour.lowkey-srinivas.workers.dev",
  "https://detour-scpm.onrender.com",
]);
const MAX_CHARS = 200;

export const SYSTEM_PROMPT = `You turn a person's request about a walking or driving route into one setting for a route planner.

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

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname !== "/api/parse") return env.ASSETS.fetch(request);
    const origin = request.headers.get("Origin") || "";
    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: cors(origin) });
    if (request.method !== "POST") return json({ error: "use POST" }, 405, origin);
    let text = "", body = {};
    try { body = await request.json(); text = String(body.text || ""); } catch { return json({ error: "send JSON {text}" }, 400, origin); }
    text = text.replace(/\s+/g, " ").trim().slice(0, MAX_CHARS);
    if (!text) return json({ error: "empty request" }, 400, origin);
    try {
      // debug: show the model's raw answer (for checking the deploy; never holds secrets).
      if (body.debug === true) return json(await parse(env, text, { debug: true, schema: body.schema === true }), 200, origin);
      const r = await parse(env, text);
      if (!r) return json({ error: "model gave no usable answer" }, 502, origin);
      return json({ ...r, model: MODEL }, 200, origin);
    } catch (e) {
      const msg = String(e && e.message || e);
      const limited = msg.includes("3036") || /limit/i.test(msg);
      // A short reason helps debugging; it never contains keys (the binding has none).
      const detail = msg.replace(/[^\x20-\x7e]/g, "").slice(0, 160);
      return json({ error: limited ? "daily free limit reached" : "model unavailable", detail }, limited ? 429 : 503, origin);
    }
  },
};
