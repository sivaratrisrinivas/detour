// Detour: run the route denoiser in the browser and draw every step.
"use strict";

const N = 64;
const STEPS = 25;
const $ = (id) => document.getElementById(id);
const canvas = $("map"), ctx = canvas.getContext("2d");
const PX = canvas.width / N;

let session = null, maps = [], cur = null;
let streets = null;            // Uint8Array(N*N)
let start = null, end = null;  // [r, c]
let traj = [];                 // Float32Array(N*N) per step (sigmoid probs)
let shown = STEPS;
let seed = 1;
let running = false;

// ---------------------------------------------------------------- maths

function alphaBar(t) {
  const s = 0.008;
  const f = Math.cos(((t + s) / (1 + s)) * Math.PI / 2) ** 2;
  const f0 = Math.cos((s / (1 + s)) * Math.PI / 2) ** 2;
  return Math.min(0.9999, Math.max(1e-5, f / f0));
}

function rng(a) {           // mulberry32 + Box-Muller
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gaussian(n, s) {
  const u = rng(s), out = new Float32Array(n);
  for (let i = 0; i < n; i += 2) {
    const r = Math.sqrt(-2 * Math.log(u() + 1e-12)), th = 2 * Math.PI * u();
    out[i] = r * Math.cos(th);
    if (i + 1 < n) out[i + 1] = r * Math.sin(th);
  }
  return out;
}

const NB = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];

// Dijkstra over pixels where on[i] is true; returns {dist, prev}.
function dijkstra(on, src) {
  const dist = new Float64Array(N * N).fill(Infinity), prev = new Int32Array(N * N).fill(-1);
  const done = new Uint8Array(N * N);
  dist[src] = 0;
  const heap = [[0, src]];
  const push = (x) => { heap.push(x); let i = heap.length - 1; while (i > 0) { const p = (i - 1) >> 1; if (heap[p][0] <= heap[i][0]) break; [heap[p], heap[i]] = [heap[i], heap[p]]; i = p; } };
  const pop = () => { const top = heap[0], last = heap.pop(); if (heap.length) { heap[0] = last; let i = 0; for (;;) { const l = 2 * i + 1, r = l + 1; let m = i; if (l < heap.length && heap[l][0] < heap[m][0]) m = l; if (r < heap.length && heap[r][0] < heap[m][0]) m = r; if (m === i) break; [heap[m], heap[i]] = [heap[i], heap[m]]; i = m; } } return top; };
  heap.length = 0; push([0, src]);
  while (heap.length) {
    const [d, v] = pop();
    if (done[v]) continue;
    done[v] = 1;
    const r = (v / N) | 0, c = v % N;
    for (const [dr, dc] of NB) {
      const r2 = r + dr, c2 = c + dc;
      if (r2 < 0 || r2 >= N || c2 < 0 || c2 >= N) continue;
      const u = r2 * N + c2;
      if (!on[u] || done[u]) continue;
      const nd = d + (dr && dc ? Math.SQRT2 : 1);
      if (nd < dist[u]) { dist[u] = nd; prev[u] = v; push([nd, u]); }
    }
  }
  return { dist, prev };
}

function pathTo(prev, dst) {
  const p = [dst];
  while (prev[p[p.length - 1]] >= 0) p.push(prev[p[p.length - 1]]);
  return p.reverse();
}

// The same strict judge as detour/judge.py.
function judge(prob) {
  const lit = new Uint8Array(N * N);
  let off = 0;
  for (let i = 0; i < N * N; i++) {
    if (prob[i] >= 0.5) { lit[i] = 1; if (!streets[i]) off++; }
  }
  const s = start[0] * N + start[1], t = end[0] * N + end[1];
  const L = dijkstra(streets, s).dist[t];
  if (off) return { ok: false, why: `it drew ${off} pixel${off > 1 ? "s" : ""} off the streets` };
  if (!lit[s] || !lit[t]) return { ok: false, why: "the route doesn't reach both points" };
  const d = dijkstra(lit, s).dist[t];
  if (!isFinite(d)) return { ok: false, why: "the route has a gap in it" };
  return { ok: true, ratio: d / L, metres: d * cur.metres_per_px, shortestM: L * cur.metres_per_px };
}

// ---------------------------------------------------------------- drawing

// A diagonal link is only drawn when it is a real diagonal street, not the
// corner of a block or crossing (those already join through the straight links).
function diagonalOk(r, c, r2, c2, on) {
  if (r === r2 || c === c2) return true;
  return !(on(r, c2) || on(r2, c));
}

function draw() {
  ctx.globalCompositeOperation = "source-over";
  ctx.fillStyle = "#070a10";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  // streets: segments between neighbouring street pixels
  ctx.strokeStyle = "#26304a";
  ctx.lineWidth = Math.max(1.5, PX * 0.32);
  ctx.lineCap = "round";
  ctx.beginPath();
  for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
    if (!streets[r * N + c]) continue;
    for (const [dr, dc] of [[0, 1], [1, 0], [1, 1], [1, -1]]) {
      const r2 = r + dr, c2 = c + dc;
      if (r2 >= N || c2 < 0 || c2 >= N || !streets[r2 * N + c2]) continue;
      if (!diagonalOk(r, c, r2, c2, (a, b) => streets[a * N + b] === 1)) continue;
      ctx.moveTo((c + 0.5) * PX, (r + 0.5) * PX);
      ctx.lineTo((c2 + 0.5) * PX, (r2 + 0.5) * PX);
    }
  }
  ctx.stroke();

  // the model's guess at the shown step: sodium-lamp glow along the streets it believes in
  const prob = traj[shown - 1];
  if (prob) {
    const LEVELS = 8, buckets = Array.from({ length: LEVELS }, () => []);
    const dots = [];
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
      const i = r * N + c, p = prob[i];
      if (p < 0.08) continue;
      let linked = false;
      for (const [dr, dc] of [[0, 1], [1, 0], [1, 1], [1, -1], [0, -1], [-1, 0], [-1, -1], [-1, 1]]) {
        const r2 = r + dr, c2 = c + dc;
        if (r2 < 0 || r2 >= N || c2 < 0 || c2 >= N) continue;
        const j = r2 * N + c2, q = prob[j];
        if (q < 0.08 || !(streets[i] && streets[j])) continue;
        if (!diagonalOk(r, c, r2, c2, (a, b) => streets[a * N + b] === 1 && prob[a * N + b] >= 0.08)) continue;
        linked = true;
        if (j < i) continue;
        const a = Math.sqrt(p * q);
        buckets[Math.min(LEVELS - 1, Math.floor(a * LEVELS))].push([c, r, c2, r2]);
      }
      if (!linked || !streets[i]) dots.push([c, r, p]);
    }
    ctx.globalCompositeOperation = "lighter";
    ctx.lineCap = "round";
    for (const [width, alpha, colour] of [[PX * 2.2, 0.10, "255,150,40"], [PX * 0.95, 0.55, "255,190,90"], [PX * 0.35, 0.95, "255,236,200"]]) {
      ctx.lineWidth = width;
      buckets.forEach((segs, k) => {
        if (!segs.length) return;
        ctx.strokeStyle = `rgba(${colour},${alpha * (k + 1) / LEVELS})`;
        ctx.beginPath();
        for (const [c, r, c2, r2] of segs) { ctx.moveTo((c + 0.5) * PX, (r + 0.5) * PX); ctx.lineTo((c2 + 0.5) * PX, (r2 + 0.5) * PX); }
        ctx.stroke();
      });
    }
    for (const [c, r, p] of dots) {        // guesses off the street layout show as loose red sparks
      ctx.fillStyle = streets[r * N + c] ? `rgba(255,200,120,${p * 0.8})` : `rgba(255,90,90,${p * 0.9})`;
      ctx.beginPath(); ctx.arc((c + 0.5) * PX, (r + 0.5) * PX, PX * 0.32, 0, 7); ctx.fill();
    }
    ctx.globalCompositeOperation = "source-over";
  }

  if ($("showShortest").checked && start && end) {
    const s = start[0] * N + start[1], t = end[0] * N + end[1];
    const p = pathTo(dijkstra(streets, s).prev, t);
    ctx.strokeStyle = "rgba(127,212,255,.95)";
    ctx.setLineDash([PX * 0.6, PX * 0.6]);
    ctx.lineWidth = Math.max(1.5, PX * 0.22);
    ctx.beginPath();
    p.forEach((v, k) => { const x = (v % N + 0.5) * PX, y = (((v / N) | 0) + 0.5) * PX; k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.stroke();
    ctx.setLineDash([]);
  }
  for (const [pt, label] of [[start, "A"], [end, "B"]]) {
    if (!pt) continue;
    const px = (pt[1] + 0.5) * PX, py = (pt[0] + 0.5) * PX;
    // keep the badge fully on the canvas when the point sits on the edge
    const lim = (v) => Math.min(canvas.width - PX * 1.35, Math.max(PX * 1.35, v));
    const x = lim(px), y = lim(py);
    ctx.strokeStyle = "rgba(232,227,214,.35)"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(px, py, PX * 2.1, 0, 7); ctx.stroke();
    ctx.fillStyle = "#e8e3d6";
    ctx.beginPath(); ctx.arc(x, y, PX * 1.25, 0, 7); ctx.fill();
    ctx.fillStyle = "#06080d";
    ctx.font = `700 ${Math.round(PX * 1.4)}px ui-monospace, Menlo, monospace`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(label, x, y + 1);
  }
}

// ---------------------------------------------------------------- model run

async function run() {
  if (!start || !end || running) return;
  running = true;
  $("reseed").disabled = true; $("scrub").disabled = true;
  $("verdict").textContent = "";
  $("hint").textContent = "denoising…";
  const cond = new Float32Array(3 * N * N).fill(-1);
  for (let i = 0; i < N * N; i++) cond[i] = streets[i] ? 1 : -1;
  cond[N * N + start[0] * N + start[1]] = 1;
  cond[2 * N * N + end[0] * N + end[1]] = 1;
  let x = gaussian(N * N, seed * 7919 + 17);
  traj = [];
  const input = new Float32Array(4 * N * N);
  input.set(cond, N * N);
  const t0 = performance.now();
  for (let i = 0; i < STEPS; i++) {
    const t = 1 - i / STEPS, tn = 1 - (i + 1) / STEPS;
    input.set(x, 0);
    const out = await session.run({
      x: new ort.Tensor("float32", input, [1, 4, N, N]),
      t: new ort.Tensor("float32", new Float32Array([t]), [1]),
    });
    const logits = out.logits.data;
    const prob = new Float32Array(N * N);
    const ab = alphaBar(t), abn = tn > 0 ? alphaBar(tn) : 1;
    const nx = new Float32Array(N * N);
    for (let k = 0; k < N * N; k++) {
      const p = 1 / (1 + Math.exp(-logits[k]));
      prob[k] = p;
      const x0 = 2 * p - 1;
      const eps = (x[k] - Math.sqrt(ab) * x0) / Math.sqrt(1 - ab);
      nx[k] = Math.sqrt(abn) * x0 + Math.sqrt(1 - abn) * eps;
    }
    x = nx;
    traj.push(prob);
    shown = i + 1;
    $("scrub").value = shown;
    $("step").textContent = `step ${shown} / ${STEPS}`;
    draw();
    await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 40)));
  }
  const ms = performance.now() - t0;
  const v = judge(traj[STEPS - 1]);
  $("verdict").innerHTML = v.ok
    ? `<span class="ok">Valid route.</span> ${Math.round(v.metres)} m, ${v.ratio < 1.0005 ? "the same length as" : Math.round((v.ratio - 1) * 100) + "% longer than"} the shortest (${Math.round(v.shortestM)} m).`
    : `<span class="bad">The judge rejects it:</span> ${v.why}.`;
  $("hint").textContent = `${STEPS} steps in ${(ms / 1000).toFixed(1)} s · drag the slider to replay`;
  $("reseed").disabled = false; $("scrub").disabled = false;
  running = false;
}

// ---------------------------------------------------------------- UI

function nearestStreet(r, c) {
  let best = null, bd = Infinity;
  for (let i = 0; i < N * N; i++) {
    if (!streets[i]) continue;
    const d = (((i / N) | 0) - r) ** 2 + ((i % N) - c) ** 2;
    if (d < bd) { bd = d; best = [(i / N) | 0, i % N]; }
  }
  return best;
}

function choose(m) {
  cur = m;
  streets = new Uint8Array(N * N);
  m.streets.forEach((row, r) => { for (let c = 0; c < N; c++) streets[r * N + c] = row[c] === "1" ? 1 : 0; });
  start = end = null; traj = []; shown = STEPS;
  $("verdict").textContent = "";
  $("step").textContent = `step – / ${STEPS}`;
  $("scrub").disabled = true; $("reseed").disabled = true;
  $("hint").textContent = `${m.name} · 960 m square · tap a start point`;
  document.querySelectorAll("#cities button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.id === m.id));
  draw();
}

canvas.addEventListener("click", (e) => {
  if (!session || running) return;
  const rect = canvas.getBoundingClientRect();
  const c = Math.floor(((e.clientX - rect.left) / rect.width) * N);
  const r = Math.floor(((e.clientY - rect.top) / rect.height) * N);
  const p = nearestStreet(r, c);
  if (!start || end) { start = p; end = null; traj = []; $("verdict").textContent = ""; $("hint").textContent = "now tap an end point"; draw(); }
  else { end = p; seed = 1; draw(); run(); }
});
$("scrub").addEventListener("input", (e) => { shown = +e.target.value; $("step").textContent = `step ${shown} / ${STEPS}`; draw(); });
$("reseed").addEventListener("click", () => { seed += 1; run(); });
$("showShortest").addEventListener("change", draw);

function resultsTable(r) {
  if (!r) return "";
  const a = r.routes && r.routes.all, b = r.shortest && r.shortest.all;
  if (!a || !b) return "";
  const pct = (v) => (v == null ? "–" : Math.round(v * 100) + "%");
  const row = (name, x) => `<tr><td>${name}</td><td>${pct(x.valid)}</td><td>×${x.ratio_median.toFixed(2)}</td><td>${x.held_early.toFixed(2)}</td><td>${x.seeds_distinct.toFixed(2)}</td></tr>`;
  return `<h2>Measured on ${a.n} held-out trips</h2><div class="tablewrap"><table>
<tr><th>trained on</th><th>judge accepts</th><th>median length vs shortest</th><th>good routes still lit at step 5</th><th>different valid routes over 8 seeds</th></tr>
${row("routes up to 15% longer", a)}${row("shortest route only", b)}</table></div>
<p class="fine">Both models light up more than one good road early on; that comes from diffusion itself. Training on near-shortest routes adds a little more spread (${a.held_early.toFixed(2)} vs ${b.held_early.toFixed(2)}) and a few more distinct routes, and costs some reliability (${pct(a.valid)} vs ${pct(b.valid)}). One training run each, so treat small gaps with care. "Still lit" counts reference routes, on the ${a.n_multi} trips that have two or more clearly different good routes.</p>`;
}

async function main() {
  const res = await fetch("assets/maps.json").then((r) => r.json());
  maps = res.maps;
  const nav = $("cities");
  for (const m of maps) {
    const b = document.createElement("button");
    b.dataset.id = m.id;
    const twin = maps.filter((x) => x.area === m.area).length > 1;
    b.textContent = m.name.split(",")[0] + (twin ? " " + "ab"[+m.id.slice(-1)] : "");
    b.addEventListener("click", () => !running && choose(m));
    nav.appendChild(b);
  }
  choose(maps[0]);
  fetch("assets/results.json").then((r) => (r.ok ? r.json() : null)).then((r) => { $("results").innerHTML = resultsTable(r); }).catch(() => {});
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL("vendor/", location.href).href;
  session = await ort.InferenceSession.create("assets/model.onnx", { executionProviders: ["wasm"] });
  $("hint").textContent = `${cur.name} · 960 m square · tap a start point`;
  document.body.dataset.ready = "1";
}
main().catch((e) => { $("hint").textContent = "Couldn't load the model: " + e.message; console.error(e); });
