#!/usr/bin/env bash
# Rebuild everything from the committed OpenStreetMap data.
#   bash repro/run_all.sh            # full run (~3 h on a 4-core CPU)
#   QUICK=1 bash repro/run_all.sh    # tiny run to check the pipeline (~10 min)
# The first release's numbers (results/v1/) came from commit 15eafc0.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
if [[ "${QUICK:-0}" == 1 ]]; then
  TRAIN=60; TEST=6; STEPS=150; LIMIT=30; BEST=2
else
  TRAIN=1000; TEST=100; STEPS=8000; LIMIT=0; BEST=4
fi
$PY -m pytest -q tests/test_core.py
node --test tests/worker.test.mjs
$PY scripts/build_data.py --train-per-area $TRAIN --test-per-area $TEST
$PY scripts/train.py --data data/cache/train.npz --out runs/pref --steps $STEPS --threads 4
# Same held-out trips for every system: weighted shortest path (exact), the first
# Detour model (plain and with training-free steering), the new model, and the
# new model with best-of-N seeds.
$PY scripts/evaluate_pref.py --new runs/pref/ema.pt --old models/detour-v1.onnx \
    --best-of $BEST --limit $LIMIT --threads 4
$PY scripts/failure_sheet.py --system new --out results/failures_new.png
node scripts/eval_parser.mjs > results/parser_rules.json   # keyword fallback only; the LLM run needs the live API
$PY scripts/export_web.py runs/pref/ema.pt --out web/assets
$PY scripts/web_results.py results/pref_eval.json web/assets/results.json
$PY scripts/chart.py web/assets/results.json docs/preference-chart.svg
$PY -m pytest -q tests
echo "done: results/, web/assets/"
