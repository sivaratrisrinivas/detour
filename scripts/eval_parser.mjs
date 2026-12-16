// Score plain-English request parsing on evals/parser/requests.jsonl.
//   node scripts/eval_parser.mjs                       # keyword rules only
//   node scripts/eval_parser.mjs --url https://.../api/parse --origin https://...
// Prints a JSON summary; with --out also writes per-request traces.
import fs from "node:fs";
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const { parseRules } = require("../web/rules.js");

const arg = (k) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : null; };
const url = arg("--url"), origin = arg("--origin"), out = arg("--out");
const rows = fs.readFileSync(new URL("../evals/parser/requests.jsonl", import.meta.url), "utf8")
  .trim().split("\n").map((l) => JSON.parse(l));

async function callApi(text) {
  for (let attempt = 0; attempt < 3; attempt++) {
    const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json", ...(origin ? { Origin: origin } : {}) }, body: JSON.stringify({ text }) });
    const body = await r.json().catch(() => ({}));
    if (r.ok) return body;
    if (r.status === 429) return { error: body.error || "limit" };
    await new Promise((s) => setTimeout(s, 1500 * (attempt + 1)));
  }
  return { error: "failed" };
}

function score(name, preds) {
  const by = (key) => {
    const g = {};
    rows.forEach((r, i) => {
      const k = r[key]; g[k] ??= { n: 0, ok: 0 };
      g[k].n++; if (preds[i].pref_ok) g[k].ok++;
    });
    for (const k in g) g[k].acc = +(g[k].ok / g[k].n).toFixed(3);
    return g;
  };
  const n = rows.length, ok = preds.filter((p) => p.pref_ok).length;
  const sc = preds.filter((p, i) => rows[i].in_scope !== null);
  const flagOk = sc.filter((p) => p.flag_ok).length;
  const errors = preds.filter((p) => p.error).length;
  return { system: name, n, preference_accuracy: +(ok / n).toFixed(3), in_scope_accuracy: +(flagOk / sc.length).toFixed(3),
    errors, by_intent: by("intent"), by_phrasing: by("phrasing"), by_language: by("language"),
    misses: preds.map((p, i) => (p.pref_ok ? null : `${rows[i].id}:${p.preference || p.error}`)).filter(Boolean) };
}

const traces = [], summaries = [];
const systems = [["rules", async (t) => parseRules(t)]];
if (url) systems.push(["llm", callApi]);
for (const [name, fn] of systems) {
  const preds = [];
  for (const r of rows) {
    const p = await fn(r.text);
    const pref_ok = !!p.preference && r.expect.includes(p.preference);
    const flag_ok = r.in_scope === null ? null : p.in_scope === r.in_scope;
    preds.push({ ...p, pref_ok, flag_ok });
    traces.push({ system: name, id: r.id, text: r.text, expect: r.expect, in_scope: r.in_scope, got: p, pref_ok, flag_ok });
    if (name === "llm") await new Promise((s) => setTimeout(s, 150));
  }
  summaries.push(score(name, preds));
}
if (out) fs.writeFileSync(out, traces.map((t) => JSON.stringify(t)).join("\n") + "\n");
console.log(JSON.stringify(summaries, null, 1));
