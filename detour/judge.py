"""The strict judge: does a predicted route image count as a real route?

A prediction passes only if, after thresholding at 0.5 with no repair:
  1. every lit pixel is a street pixel (nothing drawn off the streets), and
  2. the start and the end are both lit and joined by lit pixels
     (8-connected).
The route's length is then the shortest walk from start to end that uses
only lit pixels, compared with the true shortest street route.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.csgraph import dijkstra

from .streets import build_graph, path_from_pred


@dataclass
class Verdict:
    valid: bool
    reason: str
    off_street_px: int
    length: float          # inf when invalid
    ratio: float           # length / shortest, inf when invalid
    path: list = field(default_factory=list)   # the shortest lit walk, when valid


def judge(prob: np.ndarray, streets: np.ndarray, src: tuple[int, int], dst: tuple[int, int],
          shortest: float, threshold: float = 0.5) -> Verdict:
    lit = prob >= threshold
    off = int((lit & ~streets.astype(bool)).sum())
    if off:
        return Verdict(False, "off_street", off, float("inf"), float("inf"))
    if not (lit[src] and lit[dst]):
        return Verdict(False, "endpoint_missing", 0, float("inf"), float("inf"))
    W = lit.shape[1]
    g = build_graph(lit.astype(np.uint8))
    s = src[0] * W + src[1]
    t = dst[0] * W + dst[1]
    dist, pred = dijkstra(g, directed=False, indices=s, return_predecessors=True)
    d = dist[t]
    if not np.isfinite(d):
        return Verdict(False, "broken", 0, float("inf"), float("inf"))
    return Verdict(True, "ok", 0, float(d), float(d / shortest), path_from_pred(pred, s, t))
