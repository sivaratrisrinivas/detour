"""Checks that need the trained model and real data; skipped until they exist."""
import json
import pathlib

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
CKPT = ROOT / "runs" / "routes" / "ema.pt"
ONNX = ROOT / "web" / "assets" / "model.onnx"
MAPS = ROOT / "web" / "assets" / "maps.json"


@pytest.mark.skipif(not (CKPT.exists() and ONNX.exists()), reason="needs trained model and export")
def test_browser_model_matches_torch():
    import onnxruntime as ort
    from detour.model import RouteUNet
    m = RouteUNet(); m.load_state_dict(torch.load(CKPT, map_location="cpu")); m.eval()
    s = ort.InferenceSession(str(ONNX))
    x, t = torch.randn(2, 4, 64, 64), torch.tensor([0.9, 0.1])
    with torch.no_grad():
        ref = m(x, t).numpy()
    out = s.run(None, {"x": x.numpy(), "t": t.numpy()})[0]
    assert np.abs(out - ref).max() < 1e-3


@pytest.mark.skipif(not MAPS.exists(), reason="needs exported maps")
def test_demo_maps_are_held_out_and_connected():
    from detour.areas import BY_KEY
    from detour.streets import largest_component_mask
    doc = json.loads(MAPS.read_text())
    assert "OpenStreetMap" in doc["attribution"]
    for m in doc["maps"]:
        assert BY_KEY[m["area"]].split == "test"
        g = np.array([[int(ch) for ch in row] for row in m["streets"]], np.uint8)
        assert g.shape == (64, 64)
        assert (largest_component_mask(g) == g).all()


def test_site_is_not_indexed():
    web = ROOT / "web"
    assert 'name="robots" content="noindex, nofollow"' in (web / "index.html").read_text()
    assert "Disallow: /" in (web / "robots.txt").read_text()
    assert "X-Robots-Tag: noindex, nofollow" in (web / "_headers").read_text()
