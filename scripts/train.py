"""Train the route denoiser on CPU.

  python scripts/train.py --out runs/pref

Each training example picks one of three preferences at random (any, quiet,
main), shows the model the main-road layer and a constant plane saying which
preference is on, and asks it to draw one of that preference's good routes
(the best route under that preference's cost, or one at most 15% dearer).
"""
from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from detour.dataset import PREF_VALUE, PREFS, cond_tensor, unpack_routes  # noqa: E402
from detour.diffusion import training_loss  # noqa: E402
from detour.model import RouteUNet, n_params  # noqa: E402


def augment(arrs, start, end, k, flip):
    """Rotate by k*90 degrees and optionally flip; keep start/end in step."""
    n = arrs[0].shape[-1]
    out = []
    for a in arrs:
        a = np.rot90(a, k, axes=(-2, -1))
        if flip:
            a = a[..., ::-1]
        out.append(np.ascontiguousarray(a))
    pts = []
    for p in (start, end):
        r, c = p[:, 0].astype(int), p[:, 1].astype(int)
        for _ in range(k):            # np.rot90 (counter-clockwise): (r,c) -> (n-1-c, r)
            r, c = n - 1 - c, r
        if flip:
            c = n - 1 - c
        pts.append(np.stack([r, c], 1))
    return out, pts[0], pts[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cache/train.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    d = np.load(args.data)
    streets, main, start, end = d["streets"], d["main"], d["start"], d["end"]
    bits, n_routes = d["routes_bits"], d["n_routes"]
    N = len(streets)
    pref_vals = np.array([PREF_VALUE[p] for p in PREFS], np.float32)

    model = RouteUNet(in_ch=6)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps,
                                                pct_start=0.05)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "a")
    print(f"examples={N} params={n_params(model)}", flush=True)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        idx = rng.integers(0, N, args.batch)
        mode = rng.integers(0, len(PREFS), args.batch)
        pick = (rng.random(args.batch) * n_routes[idx, mode]).astype(int)
        tgt = unpack_routes(bits[idx, mode, pick])
        (s_, m_, t_), st, en = augment([streets[idx], main[idx], tgt], start[idx], end[idx],
                                       int(rng.integers(4)), bool(rng.integers(2)))
        cond = torch.from_numpy(cond_tensor(s_, st, en, m_, pref_vals[mode]))
        route = torch.from_numpy(t_[:, None].astype(np.float32))
        loss = training_loss(model, route, cond)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            decay = min(0.999, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(decay).add_(pm, alpha=1 - decay)
        if step % 100 == 0:
            rec = dict(step=step, loss=float(loss), lr=sched.get_last_lr()[0],
                       sec=round(time.time() - t0, 1))
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % 500 == 0:
                print(rec, flush=True)
        if step % 2000 == 0 or step == args.steps:
            torch.save(ema.state_dict(), out / "ema.pt")
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
