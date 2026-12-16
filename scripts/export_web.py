"""Export the trained model to ONNX and the demo maps to JSON for the page.

  python scripts/export_web.py runs/routes/ema.pt --out web/assets

Writes:
  model.onnx   inputs x (B,6,64,64) float32, t (B,) float32 -> logits (B,1,64,64)
               channels: noisy route, streets, start, end, main roads, preference
  maps.json    one 64x64 street window per held-out area, with its main-road
               layer (ODbL data)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from detour.areas import AREAS, METRES_PER_PX  # noqa: E402
from detour.dataset import SIZE, load_area_layers  # noqa: E402
from detour.model import RouteUNet  # noqa: E402
from detour.streets import largest_component_mask  # noqa: E402

WINDOWS_PER_AREA = 1


def pick_windows(img, k, rng, main=None):
    """Windows with many connected street pixels and some main road (so the
    preference has something to act on), not overlapping much."""
    H, W = img.shape
    cands = []
    for r in range(0, H - SIZE + 1, 8):
        for c in range(0, W - SIZE + 1, 8):
            lc = largest_component_mask(img[r:r + SIZE, c:c + SIZE])
            n = int(lc.sum())
            share = 0.0 if main is None or n == 0 else float((main[r:r + SIZE, c:c + SIZE] & lc).sum()) / n
            score = n * (1.0 if 0.08 <= share <= 0.35 else 0.5)
            cands.append((score, r, c, lc))
    cands.sort(key=lambda x: -x[0])
    chosen = []
    for score, r, c, lc in cands:
        if all(abs(r - r2) >= SIZE // 2 or abs(c - c2) >= SIZE // 2 for _, r2, c2, _ in chosen):
            chosen.append((score, r, c, lc))
        if len(chosen) == k:
            break
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", default="web/assets")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = RouteUNet(in_ch=6)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()
    x = torch.randn(1, 6, SIZE, SIZE)
    t = torch.tensor([0.5])
    torch.onnx.export(model, (x, t), out / "model.onnx", input_names=["x", "t"],
                      output_names=["logits"], opset_version=17, dynamo=False,
                      dynamic_axes={"x": {0: "b"}, "t": {0: "b"}, "logits": {0: "b"}})

    rng = np.random.default_rng(0)
    maps = []
    for a in AREAS:
        if a.split != "test":
            continue
        img, main = load_area_layers(a)
        for i, (score, r, c, lc) in enumerate(pick_windows(img, WINDOWS_PER_AREA, rng, main)):
            mw = main[r:r + SIZE, c:c + SIZE].astype(bool) & lc.astype(bool)
            maps.append(dict(
                id=f"{a.key}-{i}", area=a.key, name=a.name, city=a.name.split(", ")[-1],
                metres_per_px=METRES_PER_PX, origin=[r, c],
                # streets as a 64-row list of 0/1 strings (tiny, readable)
                streets=["".join("1" if v else "0" for v in row) for row in lc],
                main=["".join("1" if v else "0" for v in row) for row in mw],
            ))
    (out / "maps.json").write_text(json.dumps(dict(
        attribution="Map data © OpenStreetMap contributors, ODbL 1.0",
        size=SIZE, maps=maps)))
    print(f"wrote {out/'model.onnx'} and {len(maps)} maps")


if __name__ == "__main__":
    main()
