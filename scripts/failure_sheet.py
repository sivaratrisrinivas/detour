"""Pick a diverse sample of failed trips and draw them on one sheet for review.

  python scripts/failure_sheet.py --system new --out results/failures_new.png

Sampling follows the error-discovery method (ai-evals-course/evals-skills):
cluster the failures on simple features, take the trip closest to each
cluster centre, then add random failures so the clusters can't hide anything.

Each tile: streets (dark), main roads (lighter), the model's route (amber),
the weighted shortest path for the asked preference (thin cyan), start (green)
and end (red). The caption gives trip id, area, preference and failure kind.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.cluster.vq import kmeans2

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from detour.dataset import PREFS, unpack_routes  # noqa: E402

TILE, PAD, CAP = 192, 8, 30


def features(r, d):
    i = r["idx"]
    return [
        PREFS.index(r["pref"]),
        ["off_street", "endpoint_missing", "broken", "ignored_request", "too_long"].index(r["kind"]),
        float(d["shortest"][i]) / 64,
        float(d["streets"][i].mean()) * 10,
        float(d["main"][i].sum() / max(1, d["streets"][i].sum())) * 5,
        r["share_any"] * 5,
    ]


def tile(d, i, pred, best):
    s, m = d["streets"][i].astype(bool), d["main"][i].astype(bool)
    img = np.zeros((64, 64, 3), np.uint8) + np.array([7, 10, 16], np.uint8)
    img[s] = (38, 48, 74)
    img[m] = (78, 92, 128)
    img[best.astype(bool)] = (90, 200, 240)
    img[pred.astype(bool) & ~s] = (255, 80, 80)        # off-street pixels in red
    img[pred.astype(bool) & s] = (255, 181, 71)
    big = Image.fromarray(img).resize((TILE, TILE), Image.NEAREST)
    dr = ImageDraw.Draw(big)
    k = TILE / 64
    for (r, c), col in ((d["start"][i], (80, 230, 120)), (d["end"][i], (255, 90, 90))):
        dr.ellipse([(c + .5) * k - 5, (r + .5) * k - 5, (c + .5) * k + 5, (r + .5) * k + 5], outline=col, width=2)
    return big


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="new")
    ap.add_argument("--data", default="data/cache/test.npz")
    ap.add_argument("--traces", default="results/pref_traces.jsonl")
    ap.add_argument("--preds", default="results/pref_preds.npz")
    ap.add_argument("--out", default="results/failures_new.png")
    ap.add_argument("--clusters", type=int, default=12)
    ap.add_argument("--random", type=int, default=8)
    args = ap.parse_args()
    d = dict(np.load(args.data))
    P = np.load(args.preds)
    rows = [json.loads(l) for l in open(args.traces)]
    fails = [r for r in rows if r["system"] == args.system and r["kind"] != "ok"]
    rng = np.random.default_rng(0)
    X = np.array([features(r, d) for r in fails], float)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    cent, lab = kmeans2(X, args.clusters, seed=0, minit="++")
    pick = []
    for k in range(len(cent)):
        idx = np.where(lab == k)[0]
        if len(idx):
            pick.append(int(idx[np.argmin(((X[idx] - cent[k]) ** 2).sum(1))]))
    rest = [j for j in range(len(fails)) if j not in pick]
    pick += [int(j) for j in rng.choice(rest, min(args.random, len(rest)), replace=False)]
    cols = 5
    rowsn = -(-len(pick) // cols)
    sheet = Image.new("RGB", (cols * (TILE + PAD) + PAD, rowsn * (TILE + CAP + PAD) + PAD), (6, 8, 13))
    dr = ImageDraw.Draw(sheet)
    from detour.dataset import load_area_layers  # noqa: F401  (keeps import path checked)
    sample = []
    for n, j in enumerate(pick):
        r = fails[j]
        i, k = r["idx"], PREFS.index(r["pref"])
        pred = unpack_routes(P[f"{args.system}|{r['pref']}"][i])
        # best route for the preference: the first stored route is the weighted shortest path
        best = unpack_routes(d["routes_bits"][i, k, 0])
        x, y = PAD + (n % cols) * (TILE + PAD), PAD + (n // cols) * (TILE + CAP + PAD)
        sheet.paste(tile(d, i, pred, best), (x, y))
        dr.text((x, y + TILE + 3), f"#{i} {r['area']} {r['pref']}", fill=(200, 196, 186))
        dr.text((x, y + TILE + 15), f"{r['kind']}" + (f" x{r['ratio']:.2f}" if r["ratio"] else ""), fill=(255, 181, 71))
        sample.append(dict(tile=n, idx=i, area=r["area"], pref=r["pref"], kind=r["kind"], ratio=r["ratio"],
                           share=r["share"], share_any=r["share_any"], share_best=r["share_best"],
                           from_cluster=n < len(cent)))
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    pathlib.Path(args.out).with_suffix(".json").write_text(json.dumps(sample, indent=1))
    kinds = {}
    for r in fails:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(f"{len(fails)} failures, kinds {kinds}; drew {len(pick)} to {args.out}")


if __name__ == "__main__":
    main()
