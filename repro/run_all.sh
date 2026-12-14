#!/usr/bin/env bash
# Rebuild everything from the committed OpenStreetMap data.
#   bash repro/run_all.sh            # full run (~3 h on a 4-core CPU)
#   QUICK=1 bash repro/run_all.sh    # tiny run to check the pipeline (~10 min)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
if [[ "${QUICK:-0}" == 1 ]]; then
  TRAIN=200; TEST=10; STEPS=150; LIMIT=20
else
  TRAIN=1500; TEST=100; STEPS=6000; LIMIT=0
fi
$PY -m pytest -q tests
$PY scripts/build_data.py --train-per-area $TRAIN --test-per-area $TEST
# Same data, same model, same steps. Only the target differs.
$PY scripts/train.py --target routes   --out runs/routes   --steps $STEPS --threads 2 & a=$!
$PY scripts/train.py --target shortest --out runs/shortest --steps $STEPS --threads 2 & b=$!
wait $a; wait $b
# Score both on the held-out trips, side by side, then merge.
$PY scripts/evaluate.py runs/routes/ema.pt   --out results/eval_routes.json   --limit $LIMIT --threads 2 & a=$!
$PY scripts/evaluate.py runs/shortest/ema.pt --out results/eval_shortest.json --limit $LIMIT --threads 2 & b=$!
wait $a; wait $b
$PY -c "import json; json.dump({**json.load(open('results/eval_routes.json')), **json.load(open('results/eval_shortest.json'))}, open('results/eval.json', 'w'), indent=1)"
$PY scripts/export_web.py runs/routes/ema.pt --out web/assets
cp results/eval.json web/assets/results.json
$PY -m pytest -q tests
echo "done: results/eval.json, web/assets/"
