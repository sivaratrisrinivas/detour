"""Build cached datasets from data/osm into data/cache/*.npz.

  python scripts/build_data.py --train-per-area 1500 --test-per-area 100
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from detour.areas import AREAS, check_split  # noqa: E402
from detour.dataset import build, load_area_streets, pack  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-per-area", type=int, default=1500)
    ap.add_argument("--test-per-area", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    check_split()
    cache = ROOT / "data" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for a in AREAS:
        img = load_area_streets(a)
        print(f"{a.key:20s} {a.split:5s} {img.shape} street px={int(img.sum())}")
    for split, n, seed in (("train", args.train_per_area, args.seed),
                           ("test", args.test_per_area, args.seed + 1000)):
        t0 = time.time()
        rows = build(split, n, seed)
        p = pack(rows)
        np.savez_compressed(cache / f"{split}.npz", **p)
        print(f"{split}: {len(rows)} examples, mean good routes kept={p['n_routes'].mean():.2f}, "
              f"mean distinct routes (<=50% overlap)={p['n_distinct'].mean():.2f}, "
              f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
