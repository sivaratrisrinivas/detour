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
    assert ex["routes"].shape == (3, 3, SIZE, SIZE)       # preference x routes
    assert ex["routes"][0, 0].sum() > 0
    assert (ex["routes"] <= ex["streets"][None, None]).all()


def city_with_avenue():
    """A grid whose row 24 is a main road: the quiet and main routes differ."""
    streets = grid_city()
    main = np.zeros_like(streets)
    main[24, :] = 1
    return streets, main


def test_weighted_routes_follow_the_preference():
    from detour.dataset import pref_cost
    from detour.streets import main_share
    streets, main = city_with_avenue()
    src, dst = 24 * SIZE + 0, 24 * SIZE + 56          # both ends on the avenue
    shares = {}
    for p in ("any", "quiet", "main"):
        cost = pref_cost(p, main)
        g = build_graph(streets, px_cost=cost)
        _, routes = near_shortest_routes(g, streets.shape, src, dst, np.random.default_rng(0),
                                         slack=0.0, px_cost=cost)
        shares[p] = main_share(routes[0], main)
    assert shares["main"] > 0.9
    assert shares["quiet"] < 0.5
    assert shares["quiet"] < shares["main"]


def test_make_example_with_main_layer():
    streets, main = city_with_avenue()
    ex = make_example(streets, np.random.default_rng(5), main_crop=main)
    assert ex is not None
    assert ex["best_share"].shape == (3,)
    assert ex["best_len"][1] >= ex["best_len"][0] - 1e-9   # quiet is never shorter than any
    assert ex["best_share"][1] <= ex["best_share"][0] + 1e-9
    assert ex["best_share"][2] >= ex["best_share"][0] - 1e-9


def test_cond_tensor_preference_planes():
    streets, main = city_with_avenue()
    s = np.array([[0, 0], [8, 8]]); e = np.array([[56, 56], [48, 48]])
    c = cond_tensor(streets[None].repeat(2, 0), s, e, main[None].repeat(2, 0), np.array([1.0, -1.0]))
    assert c.shape == (2, 5, SIZE, SIZE)
    assert (c[0, 4] == 1).all() and (c[1, 4] == -1).all()
    assert (c[:, 3][:, 24] == 1).all() and c[0, 3, 0, 0] == -1
    assert cond_tensor(streets[None], s[:1], e[:1]).shape == (1, 3, SIZE, SIZE)


def test_pack_roundtrip():
    from detour.dataset import pack, unpack_routes
    streets, main = city_with_avenue()
    rng = np.random.default_rng(2)
    rows = []
    while len(rows) < 3:
        ex = make_example(streets, rng, main_crop=main)
        if ex is not None:
            ex["area"], ex["origin"] = "x", (0, 0)
            rows.append(ex)
    p = pack(rows)
    assert (unpack_routes(p["routes_bits"]) == np.stack([r["routes"] for r in rows])).all()


def test_code_checks():
    from detour.checks import check_followed, check_length, failure_kind, is_choice_trip
    from detour.judge import Verdict
    assert not is_choice_trip("quiet", 0.4, 0.35)     # best route barely moves: not a choice trip
    assert is_choice_trip("quiet", 0.4, 0.1)
    assert check_followed("quiet", True, 0.2, 0.4, 0.1)[0] is True     # 2/3 of the possible move
    assert check_followed("quiet", True, 0.35, 0.4, 0.1)[0] is False
    assert check_followed("main", True, 0.7, 0.2, 0.8)[0] is True
    assert check_followed("quiet", False, 0.0, 0.4, 0.1)[0] is False   # an invalid route did not follow it
    assert check_followed("quiet", True, 0.3, 0.3, 0.3)[0] is None     # not a choice trip
    assert check_length(True, 1.6)[0] is False and check_length(True, 1.2)[0] is True
    ok = Verdict(True, "ok", 0, 10.0, 1.0)
    assert failure_kind(ok, True, 1.0) == "ok"
    assert failure_kind(ok, False, 1.0) == "ignored_request"
    assert failure_kind(ok, True, 1.7) == "too_long"
    assert failure_kind(Verdict(False, "broken", 0, 0.0, 0.0), None, 0.0) == "broken"


def test_steering_is_applied_to_logits():
    torch.manual_seed(0)
    m = RouteUNet(base=16, mults=(1, 2), attn_levels=(1,)).eval()
    streets = grid_city()[None]
    cond = torch.from_numpy(cond_tensor(streets, np.array([[0, 0]]), np.array([[56, 56]])))
    p0, _ = sample(m, cond, steps=3, seed=0)
    p1, _ = sample(m, cond, steps=3, seed=0, steer=lambda z: z - 100.0)
    assert float(p1.max()) < 1e-6 < float(p0.max())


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


def test_ignored_request_counted_with_numpy_shares():
    """Regression: numpy shares gave numpy bools, and `np.False_ is False` is
    False, so routes that ignored the request were labelled ok."""
    import numpy as np
    from detour.checks import check_followed, failure_kind
    from detour.judge import Verdict
    fol, _ = check_followed("quiet", True, np.float32(0.4), np.float32(0.5), np.float32(0.1))
    assert fol is False
    v = Verdict(True, "ok", 0, 10.0, 1.0)
    assert failure_kind(v, fol, 1.0) == "ignored_request"
    assert failure_kind(v, np.False_, 1.0) == "ignored_request"
