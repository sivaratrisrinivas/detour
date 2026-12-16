"""Turn OpenStreetMap ways into a street image, and work with routes on it.

A street image is a 2D uint8 array: 1 where a street runs, 0 elsewhere.
Routes move between street pixels in 8 directions (a step costs 1, a
diagonal step costs sqrt(2)). One-way rules are ignored: this is a
walking-style route on the street layout, not driving directions.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from .areas import Area, METRES_PER_PX

SQRT2 = math.sqrt(2.0)
NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# ---------------------------------------------------------------- OSM -> image

# OSM road classes we treat as "main roads": the big, busy through-roads.
# Everything else we keep (tertiary, unclassified, residential, living_street)
# counts as a side street.
MAIN_CLASSES = frozenset({"trunk", "trunk_link", "primary", "primary_link",
                          "secondary", "secondary_link"})


def ways_from_overpass(doc: dict, only: str | None = None) -> list[list[tuple[float, float]]]:
    """Overpass `out geom` JSON -> list of polylines of (lat, lon).

    only=None keeps every way; only="main" keeps main roads (MAIN_CLASSES).
    """
    ways = []
    for el in doc.get("elements", []):
        if el.get("type") != "way" or "geometry" not in el:
            continue
        if only == "main" and el.get("tags", {}).get("highway") not in MAIN_CLASSES:
            continue
        pts = [(g["lat"], g["lon"]) for g in el["geometry"] if g is not None]
        if len(pts) >= 2:
            ways.append(pts)
    return ways


def _bresenham(r0: int, c0: int, r1: int, c1: int):
    dr, dc = abs(r1 - r0), abs(c1 - c0)
    sr, sc = (1 if r1 > r0 else -1), (1 if c1 > c0 else -1)
    err = dc - dr
    r, c = r0, c0
    while True:
        yield r, c
        if r == r1 and c == c1:
            return
        e2 = 2 * err
        if e2 > -dr:
            err -= dr
            c += sc
        if e2 < dc:
            err += dc
            r += sr


def rasterize(ways, area: Area, metres_per_px: float = METRES_PER_PX) -> np.ndarray:
    """Draw polylines as 1-pixel lines. Row 0 is the north edge."""
    s, w, n, e = area.bbox()
    lat0 = (s + n) / 2
    m_per_deg_lat = 110_574.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(lat0))
    width_m = (e - w) * m_per_deg_lon
    height_m = (n - s) * m_per_deg_lat
    W = int(round(width_m / metres_per_px))
    H = int(round(height_m / metres_per_px))
    img = np.zeros((H, W), dtype=np.uint8)

    def to_px(lat, lon):
        col = (lon - w) * m_per_deg_lon / metres_per_px
        row = (n - lat) * m_per_deg_lat / metres_per_px
        return int(math.floor(row)), int(math.floor(col))

    for pts in ways:
        px = [to_px(lat, lon) for lat, lon in pts]
        for (r0, c0), (r1, c1) in zip(px, px[1:]):
            # skip segments far outside the box (clip by bounds after drawing)
            if max(r0, r1) < -H or min(r0, r1) > 2 * H or max(c0, c1) < -W or min(c0, c1) > 2 * W:
                continue
            for r, c in _bresenham(r0, c0, r1, c1):
                if 0 <= r < H and 0 <= c < W:
                    img[r, c] = 1
    return img


# ---------------------------------------------------------------- pixel graph

def build_graph(streets: np.ndarray, px_cost: np.ndarray | None = None) -> csr_matrix:
    """8-connected graph over street pixels; node id = r * W + c.

    px_cost (optional, same shape) makes some pixels dearer to walk through:
    an edge costs its step length times the mean cost of its two pixels.
    """
    H, W = streets.shape
    rows, cols, wts = [], [], []
    rr, cc = np.nonzero(streets)
    on = streets.astype(bool)
    for dr, dc in NEIGHBOURS:
        r2, c2 = rr + dr, cc + dc
        ok = (r2 >= 0) & (r2 < H) & (c2 >= 0) & (c2 < W)
        r1_, c1_, r2_, c2_ = rr[ok], cc[ok], r2[ok], c2[ok]
        hit = on[r2_, c2_]
        rows.append(r1_[hit] * W + c1_[hit])
        cols.append(r2_[hit] * W + c2_[hit])
        step = np.full(hit.sum(), SQRT2 if dr and dc else 1.0)
        if px_cost is not None:
            step = step * 0.5 * (px_cost[r1_[hit], c1_[hit]] + px_cost[r2_[hit], c2_[hit]])
        wts.append(step)
    rows, cols, wts = (np.concatenate(x) for x in (rows, cols, wts))
    return csr_matrix((wts, (rows, cols)), shape=(H * W, H * W))


def largest_component_mask(streets: np.ndarray, graph: csr_matrix | None = None) -> np.ndarray:
    g = build_graph(streets) if graph is None else graph
    _, labels = connected_components(g, directed=False)
    labels = labels.reshape(streets.shape)
    on = streets.astype(bool)
    if not on.any():
        return np.zeros_like(streets)
    counts = np.bincount(labels[on])
    best = np.argmax(counts)
    return (on & (labels == best)).astype(np.uint8)


def path_from_pred(pred: np.ndarray, src: int, dst: int) -> list[int]:
    path = [dst]
    while path[-1] != src:
        p = pred[path[-1]]
        if p < 0:
            return []
        path.append(int(p))
    return path[::-1]


def route_length(path: list[int], W: int) -> float:
    total = 0.0
    for a, b in zip(path, path[1:]):
        ra, ca = divmod(a, W)
        rb, cb = divmod(b, W)
        total += SQRT2 if (ra != rb and ca != cb) else 1.0
    return total


def path_cost(path: list[int], W: int, px_cost: np.ndarray | None = None) -> float:
    """Cost of a pixel path under build_graph's edge costs."""
    if px_cost is None:
        return route_length(path, W)
    flat = px_cost.ravel()
    total = 0.0
    for a, b in zip(path, path[1:]):
        ra, ca = divmod(a, W)
        rb, cb = divmod(b, W)
        step = SQRT2 if (ra != rb and ca != cb) else 1.0
        total += step * 0.5 * (flat[a] + flat[b])
    return total


def main_share(path: list[int], main: np.ndarray) -> float:
    """Share of a route's length that runs on main-road pixels.

    Each step counts as main if both of its pixels are main-road pixels.
    """
    W = main.shape[1]
    flat = main.ravel().astype(bool)
    on = tot = 0.0
    for a, b in zip(path, path[1:]):
        ra, ca = divmod(a, W)
        rb, cb = divmod(b, W)
        step = SQRT2 if (ra != rb and ca != cb) else 1.0
        tot += step
        if flat[a] and flat[b]:
            on += step
    return on / tot if tot else 0.0


def path_to_mask(path: list[int], shape) -> np.ndarray:
    m = np.zeros(shape, dtype=np.uint8)
    W = shape[1]
    for v in path:
        m[v // W, v % W] = 1
    return m


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def near_shortest_routes(graph: csr_matrix, shape, src: int, dst: int, rng: np.random.Generator,
                         slack: float = 0.15, tries: int = 40, px_cost: np.ndarray | None = None):
    """Sample good routes from src to dst: each is at most (1+slack) x shortest.

    Method: pick a random "via" street pixel v with d(s,v) + d(v,t) <= (1+slack) L,
    join the shortest s->v and v->t paths, and keep it only if it never visits a
    pixel twice. Returns (shortest_length, [shortest_path, *other_paths]).
    With px_cost, "length" means cost under that graph (graph must match it).
    """
    d, pred = dijkstra(graph, directed=False, indices=[src, dst], return_predecessors=True)
    L = d[0, dst]
    if not np.isfinite(L):
        return None, []
    shortest = path_from_pred(pred[0], src, dst)
    total = d[0] + d[1]
    ok = np.nonzero(total <= (1 + slack) * L + 1e-9)[0]
    routes = [shortest]
    if len(ok) == 0:
        return L, routes
    for v in rng.choice(ok, size=min(tries, len(ok)), replace=False):
        a = path_from_pred(pred[0], src, int(v))
        b = path_from_pred(pred[1], dst, int(v))[::-1]   # v -> dst
        if not a or not b:
            continue
        p = a + b[1:]
        if len(set(p)) != len(p):
            continue
        if path_cost(p, shape[1], px_cost) <= (1 + slack) * L + 1e-9:
            routes.append(p)
    return L, routes


def distinct_routes(routes, shape, max_jaccard: float = 0.5, limit: int = 6):
    """Greedy pick of routes that overlap each other by at most max_jaccard."""
    keep, masks = [], []
    for p in routes:
        m = path_to_mask(p, shape)
        if all(jaccard(m, k) <= max_jaccard for k in masks):
            keep.append(p)
            masks.append(m)
            if len(keep) >= limit:
                break
    return keep
