# Detour

Tap two points on real city streets, say what kind of route you want ("avoid the busy road"), and a small diffusion model draws it. You can watch it light up several roads before it settles on one.

**Live:** https://detour.lowkey-srinivas.workers.dev (also https://detour-scpm.onrender.com)

![How often each system follows the asked preference, on 1,100 trips in places it never trained on](docs/preference-chart.svg)

## What it is

- Streets come from OpenStreetMap and are drawn as a 64 × 64 picture of a 960 m square (15 m per pixel), with main roads (trunk, primary, secondary) as a second layer.
- A 3.0M-parameter U-Net denoises a picture of the route, given the streets, the main roads, the two points and a **preference**: any, quiet streets, or main roads. It predicts the clean route at every step and samples with 25 DDIM steps.
- It learned preferences from examples, not rules: for each trip, up to three routes within 15% of the best one under that preference's cost (main-road pixels cost ×3 for "quiet", side-street pixels ×3 for "main").
- A typed request goes to Llama 3.3 70B on Cloudflare Workers AI (free tier, no key in the browser), which picks one of the three. If that fails, a keyword match picks instead.
- Training: 20,000 trips from neighbourhoods in Bengaluru, Mumbai, Delhi, Chennai, Chicago, Los Angeles and Houston. Testing: 1,100 trips from 11 areas it never saw, in Hyderabad, Kolkata, Pune, Philadelphia, San Francisco, Atlanta, New York, Paris, Barcelona and two other parts of Bengaluru.
- The page runs the real model in your browser with ONNX Runtime Web (12 MB model). It runs four tries at once and keeps the best one, which is the fix described below.

It will not beat a shortest-path search, which is exact and instant here. The search is the ceiling. The question is how close a learned model gets, and how it fails.

## Results

1,100 held-out trips, one training run (8,000 steps, 1 h 56 min on a 4-core CPU), one evaluation run. Brackets are 95% intervals. Full numbers per city are in `results/pref_eval.json`.

| system | follows "quiet" | follows "main" | judge accepts (quiet / main) | median length vs shortest (quiet / main) |
|---|---|---|---|---|
| Shortest-path search, same weights | 100% | 100% | 100% / 100% | ×1.01 / ×1.03 |
| **New model, best of 4 tries** | **67.7%** [63.4, 71.8] | **66.0%** [62.2, 69.6] | 96.8% / 97.7% | ×1.00 / ×1.01 |
| New model, one try | 40.8% [36.5, 45.3] | 38.0% [34.3, 41.8] | 86.9% / 90.0% | ×1.02 / ×1.02 |
| First Detour model, nudged while denoising | 30.3% [26.4, 34.7] | 27.5% [24.2, 31.1] | 74.2% / 67.0% | ×1.02 / ×1.03 |

"Follows" is scored only on trips where the preference changes the best route (468 trips for quiet, 632 for main). The route has to move at least half as far toward or away from main roads as the best possible route does. A route the judge rejects counts as not following.

What the preference does to the route on those trips (share of the route on main roads, valid routes only):

- **Quiet:** best of 4 goes from 49% with "any" to 24%. The search goes from 49% to 12%.
- **Main:** best of 4 goes from 26% to 53%. The search goes from 24% to 68%.

So the preference really moves the route, about half to two thirds as far as the exact search, at almost no cost in length.

By region (best of 4, quiet / main followed): unseen Bengaluru 76% / 64%, other Indian metros 64% / 65%, US metros 67% / 72%, Europe 69% / 56%.

## What we tried, in order

Each row is one experiment with its own numbers. Later rows were built because of what the row above showed.

| # | experiment | result | what we did with it |
|---|---|---|---|
| 1 | **First version:** train on routes up to 15% longer than the shortest, against a copy trained on the shortest route only. Bengaluru-only training, 500 trips in 5 unseen areas. | Judge accepts 85.0% vs 89.2% for the shortest-only copy. Good routes still lit at step 5: 2.58 vs 2.31. | The 15% data added only a little spread and cost 4.2 points of reliability. Most of the "considers several roads" effect comes from diffusion itself. |
| 2 | **Same first model on harder streets.** Acceptance by unseen area. | New York 92%, Paris 88%, Barcelona 87%, but Bengaluru's Malleshwaram 77% and HSR Layout 81%. | Dense lanes blur together at 15 m per pixel. Version 2 trains on more cities and tests on 11 areas instead of 5. |
| 3 | **Preferences without retraining:** nudge the first model while denoising (subtract 3.0 from the logits of disliked pixels). | Follows 30.3% (quiet) and 27.5% (main), and breaks the route far more: 74.2% / 67.0% valid, against 86.5% for the same model with no nudge on the same 1,100 trips. | Dropped. Nudging bends the picture but tears the route. |
| 4 | **Preferences trained in as an input**, 20,000 trips from 7 cities. | One try follows 40.8% (quiet) and 38.0% (main); 90.8% valid with "any". | Better than nudging on every number, but still ignores most requests. |
| 5 | **Best of 4 tries**, keep the valid one that best fits the preference. | Follows 67.7% / 66.0%; 96.8% / 97.7% valid. | Shipped. The page does this. |
| 6 | **Parser model.** Llama 3.1 8B, then Llama 3.3 70B with Cloudflare's schema-forced JSON, then JSON asked for in the prompt, against keyword rules. | 8B stopped answering (Cloudflare retired it on 2026-05-30). Schema mode: 36.1% right. Prompt JSON: 95.9%. Keywords: 66%. | Shipped Llama 3.3 70B with prompt JSON, and keywords as the fallback. |

Sources: rows 1 and 2 `results/v1/eval.json` and `results/v1/eval_shortest.json` (6,000 training steps each, about 2 h 20 min on a 4-core CPU, per the README at commit 15eafc0); rows 3 to 5 `results/pref_eval.json` and `results/pref_eval.log`; row 6 `evals/parser/results.md` and commit 5f18b58.

Ideas written down but not tried yet are under [What's next](#whats-next).

## Where it fails

Full write-up with the failure sheet: [docs/failure-analysis.md](docs/failure-analysis.md).

- **Ignoring the request** is the biggest miss. On one try, 204 of 468 quiet trips and 327 of 632 main trips get a valid route that doesn't move enough.
- **Hedging** looks like the cause. The model often lights two or three parallel routes at once, and the judge's shortest walk through them takes the plain short way.
- **Broken routes** come next (86 quiet, 64 main on one try). They're worst in the dense lanes of Hyderabad, Kolkata and Pune, where only 79% of one-try quiet routes are valid.
- **The fix tested:** four tries, keeping the one the judge accepts that best fits the preference. It lifts "follows" from about 40% to about 67% and validity to about 97%, for four times the compute.
- **The parser had its own failure.** Cloudflare's schema-forced JSON mode made Llama answer "any" for nearly everything (36% right). Asking for JSON in the prompt instead gets 96% right.

## Things that broke while building it

Not model failures, but they changed the numbers or the code:

- **The eval miscounted failures.** numpy booleans made every ignored request count as "ok". The rates were right, the failure counts weren't. Fixed in `detour/checks.py`, with a test that fails before the fix and passes after ([details](docs/failure-analysis.md#two-bugs-found-by-checking-the-checks)).
- **The first parser model disappeared.** Cloudflare retired Llama 3.1 8B on 2026-05-30, so `/api/parse` errored until it moved to Llama 3.3 70B (commit 5f18b58).
- **Schema-forced JSON made the parser useless** (36.1% right), as above. Fixed by asking for JSON in the prompt (commit 897072b).
- **The post-deploy check tested the old version.** Right after a deploy, Cloudflare could still serve the previous Worker, so the request-cap check gave a wrong answer. The check now waits for the new version before testing (commit 6d83d51).

## Plain-English requests

`src/worker.js` sends the text to `@cf/meta/llama-3.3-70b-instruct-fp8-fast` at temperature 0 and checks that the answer is one of the three preferences. It's tested live, through a GitHub Actions run, on 97 synthetic requests: direct, indirect, negated, misspelled, Hinglish, Spanish, French, Hindi and Kannada, plus out-of-scope ones.

| | preference right | out-of-scope flag right |
|---|---|---|
| Keyword rules (fallback) | 66% | 62.5% |
| Llama 3.3 70B | 95.9% | 87.5% |

The labels were written by Claude and not reviewed by anyone else. Details are in [evals/parser/results.md](evals/parser/results.md).

## How the evaluation was built

The method follows skills from the [evals-skills](https://github.com/ai-evals-course/evals-skills) course. They were used as reference through Claude's skill list; nothing from the repo was installed or run.

- **generate-synthetic-data:** dimensions first (intent, phrasing, language, scope), then 97 requests from them, for the parser test set (`evals/parser/dimensions.md`).
- **write-code-eval:** every check is code, because every rule here can be checked from the route and the map: valid, followed, too long (`detour/checks.py`).
- **error-discovery:** failures clustered on simple features, one per cluster plus random ones, drawn on one sheet (`scripts/failure_sheet.py`). There was no interactive review session; the sheet was read by Claude, not a human.
- **eval-audit:** a pass over the whole setup before the final run (`docs/eval-audit.md`). Checking the checks also found a bug: numpy booleans made every ignored request count as "ok". The rates were right; the failure counts weren't. It's fixed, with a test that fails before the fix and passes after.
- **Not used:** write-judge-prompt and validate-evaluator (no judge model, since nothing here needs one), evaluate-rag (no retrieval), build-review-interface (no human reviewers).

## The strict judge

`detour/judge.py`, mirrored in `web/app.js`. After thresholding the final picture at 0.5, with no repair:

1. every lit pixel must be a street pixel, and
2. the start and the end must both be lit and joined by lit pixels (8-connected).

The route's length and main-road share are measured along the shortest walk through lit pixels.

## Run it yourself

```bash
python -m venv venv && . venv/bin/activate
pip install torch numpy scipy onnx onnxruntime pillow pytest
bash repro/run_all.sh          # full run, about 4 hours on a 4-core CPU
QUICK=1 bash repro/run_all.sh  # small run to check the pipeline
```

Every push runs the Python and Worker tests (`deploy-cloudflare` workflow); the Cloudflare deploy runs only after they pass on `main`.

Street data is in `data/osm/`. To fetch it again, run the `fetch-osm` GitHub Actions workflow. The parser evaluation needs the live API, so it runs as the `eval-parser` workflow.

## What's next

- Read the route out of the lit pixels using the preference's weights instead of the plain shortest walk. Hedging suggests this would fix many ignored requests at no extra compute. It's untested.
- Train on one target route per preference, so the model has less reason to hedge.
- More street data from Indian cities, where routes break most.

## Trade-offs

Choices made on purpose, what each one bought, and what it cost.

- **A picture of the streets, not a street graph.** One small U-Net works on every city with no map-specific code. The cost: lanes closer than about 15 m merge, which is where routes break most (dense parts of Bengaluru, Hyderabad, Kolkata, Pune).
- **A 64 × 64 window of 960 m.** Small enough for a 12 MB model that runs in a browser. The cost: routes are neighbourhood-scale only.
- **The model runs in your browser, not on a server.** No GPU server to pay for, free static hosting, and the points you tap never leave your device. The cost: a large first download, speed that depends on your device, and random seeds that don't match the Python evaluation.
- **Up to three good routes per trip in training, not one.** It teaches the model that several roads are fine. The cost: it probably taught it to hedge, the biggest cause of ignored requests.
- **Best of 4 tries.** About 27 to 28 more points of "follows" and 7 to 10 more points of validity, for four times the compute on every request.
- **An LLM for typed requests, with keywords behind it.** 95.9% right instead of 66%, at no cost on Cloudflare's free tier. The cost: it depends on a shared free allowance, so each visitor is capped at 120 requests a day. If the cap is hit, or the counter is down, the page falls back to keywords instead of failing.
- **Code checks, not a judge model.** Every check is exact, cheap and repeatable. The cost: "follows" uses thresholds we chose (a choice trip is one where the preference moves the best route's main-road share by at least 0.10, and the route must make half that move), and a different line would give different percentages.
- **CPU-only training, one run.** It kept the whole project at $0. The cost: no error bars for training noise, so gaps of a few points between models could be luck.
- **No European city in training.** Europe is test-only, to check the model on street layouts it never saw. It is the weakest region for "main" (56% followed with best of 4).
- **Hidden from search engines on purpose.** Both sites send `noindex` and block crawlers in `robots.txt`. It's a portfolio demo, not a public service.

## Honest limits

- **Pixels, not a street graph.** Streets closer than about 15 m can touch in the picture, so a route may step between two lanes that aren't really joined.
- **Neighbourhood-scale only.** Each map is 960 m across, so long trips across a city are out of reach.
- **One-way rules are ignored.** These are walking-style routes, not driving directions.
- **"Main road" means OSM's trunk, primary and secondary tags.** That is a stand-in for "busy", not traffic data.
- **One training run, one evaluation run.** The intervals cover the sample of trips, not training noise.
- **Seeds differ between Python and the browser.** Same model and sampler, but different random generators.
- **The plain-English parser is capped at 120 requests per visitor per UTC day** (counted by IP address, stored only as a hash, deleted when the day ends), so one person can't use up the shared free model allowance. Past the cap, the page uses the keyword match. People behind one shared address share the cap.
- **Page errors are logged, not alerted.** The page reports model-load and runtime failures to the Worker, which writes them to Cloudflare Workers Logs (kept 7 days). Nothing the visitor typed is sent.

The first version's numbers (routes without preferences, Bengaluru-only training) are in `results/v1/`, from commit 15eafc0. Experiments 1 and 2 above describe them.

## Data and licence

Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), available under the Open Database License (ODbL 1.0). The files in `data/osm/` and `web/assets/maps.json` are derived from it and stay under the ODbL.
