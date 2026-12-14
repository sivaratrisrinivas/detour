"""Score trained models on held-out streets with the strict judge.

  python scripts/evaluate.py runs/routes/ema.pt runs/shortest/ema.pt --out results/eval.json

Per model and per area:
  valid      share of seed-0 routes the strict judge accepts
  ratio      median length / true shortest, over valid routes
  within15   share of valid routes at most 15% longer than the shortest
  seeds_distinct  mean number of clearly different valid routes over 8 seeds
  held_early / held_final  mean number of reference routes (clearly different
             good routes) the model is still lighting up at step 5 of 25 and
             at the end, counted on examples that have 2+ such routes.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from detour.dataset import cond_tensor  # noqa: E402
from detour.diffusion import sample  # noqa: E402
from detour.judge import judge  # noqa: E402
from detour.model import RouteUNet  # noqa: E402
from detour.streets import jaccard  # noqa: E402

STEPS = 25
EARLY = 5          # step index (of 25) used for "early" belief
SEEDS = 8


def reference_set(routes, n):
    keep = []
    for m in routes[:n]:
        if all(jaccard(m, k) <= 0.5 for k in keep):
            keep.append(m)
    return keep


def held_count(prob, refs, frac=0.6, level=0.3):
    if len(refs) < 2:
        return None
    held = 0
    for i, r in enumerate(refs):
        others = np.zeros_like(r, bool)
        for j, o in enumerate(refs):
            if j != i:
                others |= o.astype(bool)
        own = r.astype(bool) & ~others
        if own.sum() == 0:
            continue
        if (prob[own] >= level).mean() >= frac:
            held += 1
    return held


def evaluate(ckpt, d, batch=64):
    model = RouteUNet()
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    N = len(d["streets"])
    cond_all = cond_tensor(d["streets"], d["start"], d["end"])
    per = []
    t0 = time.time()
    for b0 in range(0, N, batch):
        sl = slice(b0, min(N, b0 + batch))
        cond = torch.from_numpy(cond_all[sl])
        finals, early0 = [], None
        for seed in range(SEEDS):
            prob, traj = sample(model, cond, steps=STEPS, seed=seed, keep_trajectory=(seed == 0))
            finals.append(prob.numpy())
            if seed == 0:
                early0 = traj[EARLY - 1].numpy()
        for k, i in enumerate(range(sl.start, sl.stop)):
            streets = d["streets"][i]
            s, t = tuple(d["start"][i]), tuple(d["end"][i])
            L = float(d["shortest"][i])
            verdicts = [judge(f[k], streets, s, t, L) for f in finals]
            valid_masks = []
            for v, f in zip(verdicts, finals):
                if v.valid:
                    m = f[k] >= 0.5
                    if all(jaccard(m, o) <= 0.5 for o in valid_masks):
                        valid_masks.append(m)
            refs = reference_set(d["routes"][i], int(d["n_routes"][i]))
            per.append(dict(
                area=str(d["area"][i]), valid=verdicts[0].valid, reason=verdicts[0].reason,
                ratio=verdicts[0].ratio, seeds_valid=sum(v.valid for v in verdicts),
                seeds_distinct=len(valid_masks), n_refs=len(refs),
                held_early=held_count(early0[k], refs), held_final=held_count(finals[0][k], refs)))
        print(f"  {sl.stop}/{N} {time.time() - t0:.0f}s", flush=True)
    return per


def summarise(rows):
    def agg(rs):
        v = [r for r in rs if r["valid"]]
        multi = [r for r in rs if r["held_early"] is not None]
        reasons = {}
        for r in rs:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        return dict(
            n=len(rs), valid=round(len(v) / len(rs), 3),
            ratio_median=round(float(np.median([r["ratio"] for r in v])), 3) if v else None,
            within15=round(float(np.mean([r["ratio"] <= 1.15 + 1e-9 for r in v])), 3) if v else None,
            seed_valid=round(float(np.mean([r["seeds_valid"] / SEEDS for r in rs])), 3),
            seeds_distinct=round(float(np.mean([r["seeds_distinct"] for r in rs])), 2),
            n_multi=len(multi),
            held_early=round(float(np.mean([r["held_early"] for r in multi])), 2) if multi else None,
            held_final=round(float(np.mean([r["held_final"] for r in multi])), 2) if multi else None,
            reasons=reasons)
    out = {"all": agg(rows)}
    for a in sorted({r["area"] for r in rows}):
        out[a] = agg([r for r in rows if r["area"] == a])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--data", default="data/cache/test.npz")
    ap.add_argument("--out", default="results/eval.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    d = dict(np.load(args.data))
    if args.limit:
        d = {k: v[: args.limit] for k, v in d.items()}
    res = {}
    for c in args.ckpts:
        name = pathlib.Path(c).parent.name
        print("evaluating", name, flush=True)
        res[name] = summarise(evaluate(c, d))
        print(json.dumps(res[name]["all"]), flush=True)
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
