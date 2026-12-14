"""Build route examples: a 64x64 street crop, a start, an end, and good routes.

For each example we store the true shortest route plus up to K other routes
that are at most 15% longer, so training can show the model that several
roads are acceptable.
"""
from __future__ import annotations

import gzip
import json
import pathlib

import numpy as np
from scipy.sparse.csgraph import dijkstra

from .areas import AREAS, Area
from .streets import (build_graph, distinct_routes, largest_component_mask, near_shortest_routes,
                      path_to_mask, rasterize, ways_from_overpass)

SIZE = 64
K_ROUTES = 4
MIN_DIST_PX = 22      # start and end at least ~330 m apart in a straight line
ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_area_streets(area: Area, osm_dir: pathlib.Path | None = None) -> np.ndarray:
    osm_dir = osm_dir or ROOT / "data" / "osm"
    with gzip.open(osm_dir / f"{area.key}.json.gz", "rt") as f:
        doc = json.load(f)
    return rasterize(ways_from_overpass(doc), area)


def make_example(crop: np.ndarray, rng: np.random.Generator, slack: float = 0.15):
    """Returns dict or None. crop: (64,64) uint8 street image (any components)."""
    streets = largest_component_mask(crop)
    if streets.sum() < 250:
        return None
    rr, cc = np.nonzero(streets)
    for _ in range(10):
        i, j = rng.integers(len(rr), size=2)
        s, t = (int(rr[i]), int(cc[i])), (int(rr[j]), int(cc[j]))
        if np.hypot(s[0] - t[0], s[1] - t[1]) >= MIN_DIST_PX:
            break
    else:
        return None
    g = build_graph(streets)
    src, dst = s[0] * SIZE + s[1], t[0] * SIZE + t[1]
    L, routes = near_shortest_routes(g, streets.shape, src, dst, rng, slack=slack)
    if L is None or not routes:
        return None
    picked = distinct_routes(routes, streets.shape, max_jaccard=0.7, limit=K_ROUTES)
    ref = distinct_routes(routes, streets.shape, max_jaccard=0.5, limit=6)
    masks = np.stack([path_to_mask(p, streets.shape) for p in picked])
    out = np.zeros((K_ROUTES, SIZE, SIZE), np.uint8)
    out[: len(masks)] = masks
    return dict(streets=streets, start=s, end=t, shortest=float(L), routes=out,
                n_routes=len(masks), n_distinct=len(ref))


def build(split: str, n_per_area: int, seed: int, areas: list[Area] | None = None):
    """Random crops from every area in the split."""
    rng = np.random.default_rng(seed)
    areas = areas or [a for a in AREAS if a.split == split]
    rows = []
    for a in areas:
        img = load_area_streets(a)
        H, W = img.shape
        got = 0
        while got < n_per_area:
            r = int(rng.integers(0, H - SIZE + 1))
            c = int(rng.integers(0, W - SIZE + 1))
            ex = make_example(img[r:r + SIZE, c:c + SIZE], rng)
            if ex is None:
                continue
            ex["area"] = a.key
            ex["origin"] = (r, c)
            rows.append(ex)
            got += 1
    return rows


def pack(rows) -> dict:
    return dict(
        streets=np.stack([r["streets"] for r in rows]).astype(np.uint8),
        start=np.array([r["start"] for r in rows], np.int16),
        end=np.array([r["end"] for r in rows], np.int16),
        shortest=np.array([r["shortest"] for r in rows], np.float32),
        routes=np.stack([r["routes"] for r in rows]).astype(np.uint8),
        n_routes=np.array([r["n_routes"] for r in rows], np.int8),
        n_distinct=np.array([r["n_distinct"] for r in rows], np.int8),
        area=np.array([r["area"] for r in rows]),
        origin=np.array([r["origin"] for r in rows], np.int16),
    )


def cond_tensor(streets: np.ndarray, start, end) -> np.ndarray:
    """(B,3,64,64) float32 in {-1,1}: streets, start dot, end dot."""
    B = streets.shape[0]
    c = np.full((B, 3, SIZE, SIZE), -1.0, np.float32)
    c[:, 0] = streets * 2.0 - 1.0
    idx = np.arange(B)
    c[idx, 1, start[:, 0], start[:, 1]] = 1.0
    c[idx, 2, end[:, 0], end[:, 1]] = 1.0
    return c
