import numpy as np
import torch

from detour.areas import AREAS, check_split, Area
from detour.dataset import SIZE, cond_tensor, make_example
from detour.diffusion import sample, training_loss
from detour.judge import judge
from detour.model import RouteUNet
from detour.streets import (build_graph, near_shortest_routes, path_to_mask, rasterize,
                            route_length)


def grid_city(n=SIZE, gap=8):
    g = np.zeros((n, n), np.uint8)
    g[::gap, :] = 1
    g[:, ::gap] = 1
    return g


def test_split_has_no_leakage():
    check_split()
    assert {a.split for a in AREAS} == {"train", "test"}


def test_rasterize_draws_a_connected_line():
    a = Area("x", "x", 12.9, 77.6, "test")
    s, w, n, e = a.bbox()
    img = rasterize([[(s + 0.001, w + 0.001), (n - 0.001, e - 0.001)]], a)
    assert img.sum() > 100
    g = build_graph(img)
    from scipy.sparse.csgraph import connected_components
    k, _ = connected_components(g, directed=False)
    assert k == 1 + (img.size - img.sum())  # one street component + isolated empty nodes


def test_near_shortest_routes_are_good_and_varied():
    streets = grid_city()
    g = build_graph(streets)
    src, dst = 0 * SIZE + 0, 56 * SIZE + 56
    rng = np.random.default_rng(0)
    L, routes = near_shortest_routes(g, streets.shape, src, dst, rng, slack=0.15)
    # Diagonal steps may cut a corner at a crossing, so L sits between the
    # straight line and the plain Manhattan walk.
    assert 56 * 2 ** 0.5 <= L <= 112
    assert len(routes) > 3
    masks = set()
    for p in routes:
        assert p[0] == src and p[-1] == dst
        assert len(set(p)) == len(p)
        assert route_length(p, SIZE) <= 1.15 * L + 1e-9
        m = path_to_mask(p, streets.shape)
        assert (m <= streets).all()
        masks.add(m.tobytes())
    assert len(masks) > 1


def test_judge_strict():
    streets = grid_city()
    g = build_graph(streets)
    rng = np.random.default_rng(1)
    L, routes = near_shortest_routes(g, streets.shape, 0, 56 * SIZE + 56, rng)
    m = path_to_mask(routes[0], streets.shape).astype(float)
    v = judge(m, streets, (0, 0), (56, 56), L)
    assert v.valid and abs(v.ratio - 1.0) < 1e-9
    off = m.copy(); off[3, 3] = 1.0            # (3,3) is not a street
    assert judge(off, streets, (0, 0), (56, 56), L).reason == "off_street"
    gap = m.copy(); gap[0, 4] = 0.0; gap[4, 0] = 0.0; gap[0:1, 1:8] = 0.0
    assert not judge(gap, streets, (0, 0), (56, 56), L).valid
    miss = m.copy(); miss[56, 56] = 0.0
    assert judge(miss, streets, (0, 0), (56, 56), L).reason == "endpoint_missing"


def test_make_example_shapes():
    ex = make_example(grid_city(), np.random.default_rng(3))
    assert ex is not None
    assert ex["routes"].shape == (4, SIZE, SIZE)
    assert ex["routes"][0].sum() > 0
    assert (ex["routes"] <= ex["streets"][None]).all()


def test_model_trains_and_samples():
    torch.manual_seed(0)
    m = RouteUNet(base=16, mults=(1, 2), attn_levels=(1,))
    streets = grid_city()[None].repeat(4, 0)
    cond = torch.from_numpy(cond_tensor(streets, np.array([[0, 0]] * 4), np.array([[56, 56]] * 4)))
    route = torch.from_numpy(streets[:, None].astype(np.float32))
    loss = training_loss(m, route, cond)
    loss.backward()
    assert torch.isfinite(loss)
    m.eval()
    prob, traj = sample(m, cond, steps=3, seed=0, keep_trajectory=True)
    assert prob.shape == (4, SIZE, SIZE) and len(traj) == 3
    assert float(prob.min()) >= 0 and float(prob.max()) <= 1


def test_augment_keeps_points_on_their_pixels():
    from scripts.train import augment
    a = np.zeros((1, SIZE, SIZE)); a[0, 5, 10] = 1
    p = np.array([[5, 10]])
    for k in range(4):
        for flip in (False, True):
            (b,), st, en = augment([a], p, p, k, flip)
            assert b[0, st[0, 0], st[0, 1]] == 1
