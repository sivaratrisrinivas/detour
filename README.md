# Detour

Tap two points on real city streets. A small diffusion model draws the route, and you can watch it light up several roads before it settles on one.

**Live:** _(added after deploy)_

![Step 5 of 25: the model's guess spreads over several roads](docs/step5.png)

## What it is

- Streets come from OpenStreetMap and are drawn as a 64 × 64 picture of a 960 m square (15 m per pixel).
- A 2.9M-parameter U-Net is trained to denoise a picture of the route, given the streets and the two points. It predicts the clean route at every step (x0-prediction) and samples with 25 deterministic DDIM steps.
- It is trained on routes **up to 15% longer than the shortest one**, not just the shortest, so it sees that several roads are fine. A second model trained on the shortest route only is the baseline (same data, same steps).
- Training uses eight Bengaluru neighbourhoods only. The demo and the numbers use areas it never saw: Malleshwaram and HSR Layout in Bengaluru, Le Marais in Paris, the East Village in New York, and Eixample in Barcelona. No test area overlaps a training area (checked in code).
- The page runs the real model in your browser with ONNX Runtime Web. No server.

It will never beat a shortest-path search: Dijkstra is exact and instant here. The point is to see the model hold several routes at once.

## Results

500 held-out trips (100 per test area), scored by the strict judge below. Both models: 6,000 steps, batch 32, about 2 h 20 min each on a 4-core CPU. Full numbers per area are in `results/eval.json`.

| trained on | judge accepts (seed 0) | median length vs shortest | valid routes within 15% | good routes still lit at step 5 | different valid routes over 8 seeds |
|---|---|---|---|---|---|
| routes up to 15% longer | 85.0% | ×1.00 | 94.6% | 2.58 | 3.19 |
| shortest route only | 89.2% | ×1.00 | 98.0% | 2.31 | 2.98 |

"Still lit at step 5" counts the reference routes (clearly different good routes, under 50% overlap) whose own pixels the model's guess still covers at step 5 of 25, on the 423 trips that have two or more of them.

What this says, plainly:

- **Both models weigh several roads early.** Even the shortest-only model lights up 2.31 good routes on average at step 5. Most of the "watch it consider several roads" effect comes from diffusion itself, not from the 15% training.
- **The 15% training adds a little spread and costs some reliability**: +0.27 routes lit early, +0.21 distinct routes over 8 seeds, and 4.2 points lower judge acceptance. One training run each and no error bars, so treat these small gaps with care.
- **It mostly holds up on cities it never saw.** Seed-0 acceptance for the 15% model: Paris 88%, New York 92%, Barcelona 87%, and 77% and 81% on the two held-out Bengaluru areas, whose streets are denser at 15 m per pixel.
- **Failures** (15% model, 75 of 500): 37 broken routes, 24 with a lit pixel off the streets, 14 missing an endpoint.
- The final picture is not always one clean line. Short side pieces next to the route can survive the 0.5 threshold; the judge allows them if they are on streets, and the length is measured along the shortest lit path.

## The strict judge

`detour/judge.py`, mirrored in `web/app.js`. After thresholding the final picture at 0.5, with no repair:

1. every lit pixel must be a street pixel, and
2. the start and the end must both be lit and joined by lit pixels (8-connected).

The route's length is the shortest walk through lit pixels, compared with the true shortest street route.

## Run it yourself

```bash
python -m venv venv && . venv/bin/activate
pip install torch numpy scipy onnx onnxruntime pillow pytest
bash repro/run_all.sh          # full run, about 3 hours on a 4-core CPU
QUICK=1 bash repro/run_all.sh  # small run to check the pipeline
```

Street data is already in `data/osm/`. To fetch it again, run the `fetch-osm` GitHub Actions workflow (it rotates between public Overpass servers).

Browser check (desktop 1280 px and mobile 390 px screenshots, fails on console errors or sideways scrolling):

```bash
npm i playwright && node repro/browser_check.mjs http://localhost:8000/ shots/
```

## Honest limits

- **Pixels, not a street graph.** Streets closer than about 15 m can touch in the picture, so a "route" may step between two lanes that aren't really joined. The judge only knows the picture.
- **One-way rules are ignored.** These are walking-style routes on the street layout, not driving directions.
- **Small windows.** Each map is 960 m across; routes are neighbourhood-scale.
- **Seeds differ between Python and the browser.** Both use the same model and sampler, but the random starting noise comes from different generators, so seed 1 in the page is not seed 1 in the evaluation.

## Data and licence

Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), available under the Open Database License (ODbL 1.0). The files in `data/osm/` and `web/assets/maps.json` are derived from it and stay under the ODbL.
