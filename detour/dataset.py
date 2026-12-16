"""Build route examples: a 64x64 street crop, a main-road layer, a start, an
end, and good routes for each route preference.

Preferences (what the user asks for):
  any    plain length: the routes Detour always drew
  quiet  main-road pixels cost QUIET_COST x as much, so routes keep to side streets
  main   side-street pixels cost MAIN_COST x as much, so routes keep to main roads

For each preference we store up to K good routes: the best one under that
preference's cost plus others at most 15% dearer, so training still shows the
model that several roads are acceptable.
"""
from __future__ import annotations

import gzip
import json
import pathlib

import numpy as np

from .areas import AREAS, Area
from .streets import (build_graph, distinct_routes, largest_component_mask, main_share,
                      near_shortest_routes, path_to_mask, rasterize, route_length,
                      ways_from_overpass)

SIZE = 64
K_ROUTES = 3
MIN_DIST_PX = 22      # start and end at least ~330 m apart in a straight line
PREFS = ("any", "quiet", "main")
PREF_VALUE = {"any": 0.0, "quiet": 1.0, "main": -1.0}   # the constant input plane
QUIET_COST = 3.0
MAIN_COST = 3.0
ROOT = pathlib.Path(__file__).resolve().parents[1]


def _doc(area: Area, osm_dir: pathlib.Path | None = None) -> dict:
    osm_dir = osm_dir or ROOT / "data" / "osm"
    with gzip.open(osm_dir / f"{area.key}.json.gz", "rt") as f:
        return json.load(f)


def load_area_streets(area: Area, osm_dir: pathlib.Path | None = None) -> np.ndarray:
    return rasterize(ways_from_overpass(_doc(area, osm_dir)), area)


def load_area_layers(area: Area, osm_dir: pathlib.Path | None = None):
    """(streets, main): both uint8 images; main-road pixels are a subset of streets."""
    doc = _doc(area, osm_dir)
    streets = rasterize(ways_from_overpass(doc), area)
    main = rasterize(ways_from_overpass(doc, only="main"), area) & streets
    return streets, main


def pref_cost(pref: str, main: np.ndarray) -> np.ndarray | None:
    """Per-pixel walking cost for a preference (None = plain length)."""
    if pref == "any":
        return None
    m = main.astype(bool)
    if pref == "quiet":
        return np.where(m, QUIET_COST, 1.0)
    return np.where(m, 1.0, MAIN_COST)


def make_example(crop: np.ndarray, rng: np.random.Generator, slack: float = 0.15,
                 main_crop: np.ndarray | None = None):
    """Returns dict or None. crop: (64,64) uint8 street image (any components)."""
    streets = largest_component_mask(crop)
    if streets.sum() < 250:
        return None
    main = (np.zeros_like(streets) if main_crop is None else (main_crop & streets)).astype(np.uint8)
    rr, cc = np.nonzero(streets)
    for _ in range(10):
        i, j = rng.integers(len(rr), size=2)
        s, t = (int(rr[i]), int(cc[i])), (int(rr[j]), int(cc[j]))
        if np.hypot(s[0] - t[0], s[1] - t[1]) >= MIN_DIST_PX:
            break
    else:
        return None
    src, dst = s[0] * SIZE + s[1], t[0] * SIZE + t[1]
    out = np.zeros((len(PREFS), K_ROUTES, SIZE, SIZE), np.uint8)
    n_routes = np.zeros(len(PREFS), np.int8)
    best_len = np.zeros(len(PREFS), np.float32)
    best_share = np.zeros(len(PREFS), np.float32)
    shortest = n_distinct = None
    for k, pref in enumerate(PREFS):
        cost = pref_cost(pref, main)
        g = build_graph(streets, cost)
        L, routes = near_shortest_routes(g, streets.shape, src, dst, rng, slack=slack, px_cost=cost)
        if L is None or not routes:
            return None
        picked = distinct_routes(routes, streets.shape, max_jaccard=0.7, limit=K_ROUTES)
        out[k, : len(picked)] = np.stack([path_to_mask(p, streets.shape) for p in picked])
        n_routes[k] = len(picked)
        best_len[k] = route_length(routes[0], SIZE)
        best_share[k] = main_share(routes[0], main)
        if pref == "any":
            shortest = float(L)
            n_distinct = len(distinct_routes(routes, streets.shape, max_jaccard=0.5, limit=6))
    return dict(streets=streets, main=main, start=s, end=t, shortest=shortest, routes=out,
                n_routes=n_routes, n_distinct=n_distinct, best_len=best_len, best_share=best_share)


def build(split: str, n_per_area: int, seed: int, areas: list[Area] | None = None):
    """Random crops from every area in the split."""
    rng = np.random.default_rng(seed)
    areas = areas or [a for a in AREAS if a.split == split]
    rows = []
    for a in areas:
        img, main = load_area_layers(a)
        H, W = img.shape
        got = 0
        while got < n_per_area:
            r = int(rng.integers(0, H - SIZE + 1))
            c = int(rng.integers(0, W - SIZE + 1))
            ex = make_example(img[r:r + SIZE, c:c + SIZE], rng,
                              main_crop=main[r:r + SIZE, c:c + SIZE])
            if ex is None:
                continue
            ex["area"] = a.key
            ex["origin"] = (r, c)
            rows.append(ex)
            got += 1
    return rows


def pack(rows) -> dict:
    routes = np.stack([r["routes"] for r in rows]).astype(np.uint8)       # (N,P,K,64,64)
    N, P, K = routes.shape[:3]
    return dict(
        streets=np.stack([r["streets"] for r in rows]).astype(np.uint8),
        main=np.stack([r["main"] for r in rows]).astype(np.uint8),
        start=np.array([r["start"] for r in rows], np.int16),
        end=np.array([r["end"] for r in rows], np.int16),
        shortest=np.array([r["shortest"] for r in rows], np.float32),
        routes_bits=np.packbits(routes.reshape(N, P, K, SIZE * SIZE), axis=-1),
        n_routes=np.stack([r["n_routes"] for r in rows]).astype(np.int8),
        n_distinct=np.array([r["n_distinct"] for r in rows], np.int8),
        best_len=np.stack([r["best_len"] for r in rows]).astype(np.float32),
        best_share=np.stack([r["best_share"] for r in rows]).astype(np.float32),
        area=np.array([r["area"] for r in rows]),
        origin=np.array([r["origin"] for r in rows], np.int16),
    )


def unpack_routes(bits: np.ndarray) -> np.ndarray:
    """(..., 512) packed -> (..., 64, 64) uint8."""
    return np.unpackbits(bits, axis=-1)[..., : SIZE * SIZE].reshape(*bits.shape[:-1], SIZE, SIZE)


def cond_tensor(streets: np.ndarray, start, end, main: np.ndarray | None = None,
                pref=None) -> np.ndarray:
    """Conditioning planes in {-1,1} (pref plane in {-1,0,1}).

    Without main/pref: (B,3,64,64) streets, start dot, end dot (the first model).
    With them: (B,5,64,64) adds the main-road layer and a constant preference plane.
    pref: array of PREF_VALUE numbers, one per row.
    """
    B = streets.shape[0]
    n = 3 if main is None else 5
    c = np.full((B, n, SIZE, SIZE), -1.0, np.float32)
    c[:, 0] = streets * 2.0 - 1.0
    idx = np.arange(B)
    c[idx, 1, start[:, 0], start[:, 1]] = 1.0
    c[idx, 2, end[:, 0], end[:, 1]] = 1.0
    if main is not None:
        c[:, 3] = main * 2.0 - 1.0
        p = np.zeros(B, np.float32) if pref is None else np.asarray(pref, np.float32)
        c[:, 4] = p[:, None, None]
    return c
