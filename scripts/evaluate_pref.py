"""Score route preferences on held-out trips with plain code checks.

  python scripts/evaluate_pref.py --new runs/pref/ema.pt --old web/assets/model_v1.onnx \
      --data data/cache/test.npz --out results/pref_eval.json

Systems compared, each on the same trips (seed 0, 25 DDIM steps):
  new          the preference-conditioned model (main-road layer + preference plane)
  old          the first Detour model (no preference input); "any" only
  old+steer    the first model with training-free steering: at every step the
               logits on the pixels the preference dislikes are pushed down by STEER
  baseline     weighted shortest path (Dijkstra) under the same preference cost:
               exact, instant, and the thing the diffusion model is trained to imitate

Checks (detour/checks.py): valid route, followed the preference (only on trips
where the preference changes the best route), and too long (> 1.5x shortest).
Rates come with 95% Wilson intervals over trips.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from detour.checks import check_followed, check_length, failure_kind, is_choice_trip  # noqa: E402
from detour.dataset import PREF_VALUE, PREFS, cond_tensor  # noqa: E402
from detour.diffusion import sample  # noqa: E402
from detour.judge import Verdict, judge  # noqa: E402
from detour.model import RouteUNet  # noqa: E402
from detour.streets import main_share  # noqa: E402

STEPS = 25
STEER = 3.0

GROUPS = {
    "blr-malleshwaram": "Bengaluru (unseen areas)", "blr-hsr": "Bengaluru (unseen areas)",
    "hyd-ameerpet": "Indian metros (unseen cities)", "ccu-ballygunge": "Indian metros (unseen cities)",
    "pnq-shivajinagar": "Indian metros (unseen cities)",
    "phl-centercity": "US metros (unseen cities)", "sfo-mission": "US metros (unseen cities)",
    "atl-midtown": "US metros (unseen cities)", "nyc-eastvillage": "US metros (unseen cities)",
    "paris-marais": "Europe (unseen cities)", "bcn-eixample": "Europe (unseen cities)",
}
FIRST_TEST_AREAS = {"blr-malleshwaram", "blr-hsr", "paris-marais", "nyc-eastvillage", "bcn-eixample"}


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(mid - half, 3), round(mid + half, 3)]


class OnnxModel:
    """Callable (x, t) -> logits backed by onnxruntime, for the first model."""

    def __init__(self, path):
        import onnxruntime as ort
        self.s = ort.InferenceSession(str(path))

    def __call__(self, x, t):
        out = self.s.run(None, {"x": x.numpy().astype(np.float32), "t": t.numpy().astype(np.float32)})[0]
        return torch.from_numpy(out)


def steer_fn(pref: str, main: np.ndarray, streets: np.ndarray, strength: float):
    m = torch.from_numpy(main.astype(np.float32))[:, None]
    side = torch.from_numpy((streets.astype(bool) & ~main.astype(bool)).astype(np.float32))[:, None]
    disliked = m if pref == "quiet" else side
    return lambda logits: logits - strength * disliked


def record(system, pref, i, d, v: Verdict, share_any, share_best):
    main = d["main"][i]
    share = main_share(v.path, main) if v.valid else None
    fol, why = check_followed(pref, v.valid, share if share is not None else 0.0, share_any, share_best) \
        if pref != "any" else (None, "any")
    ln, _ = check_length(v.valid, v.ratio)
    return dict(system=system, pref=pref, idx=int(i), area=str(d["area"][i]), valid=bool(v.valid),
                reason=v.reason, ratio=None if not v.valid else round(v.ratio, 4),
                share=None if share is None else round(share, 4),
                share_any=round(float(share_any), 4), share_best=round(float(share_best), 4),
                choice=bool(is_choice_trip(pref, share_any, share_best)), followed=fol, follow_why=why,
                too_long=(None if ln is None else (not ln)),
                kind=failure_kind(v, fol, v.ratio if v.valid else float("inf")))


PREDS = {}   # (system, pref) -> (N, 512) packed thresholded routes, for drawing failures


def run_model(system, model, d, prefs, batch, conditioned, steer=None):
    N = len(d["streets"])
    out = []
    for pref in prefs:
        PREDS[(system, pref)] = np.zeros((N, 512), np.uint8)
    t0 = time.time()
    for b0 in range(0, N, batch):
        sl = np.arange(b0, min(N, b0 + batch))
        for pref in prefs:
            if conditioned:
                cond = cond_tensor(d["streets"][sl], d["start"][sl], d["end"][sl], d["main"][sl],
                                   np.full(len(sl), PREF_VALUE[pref], np.float32))
            else:
                cond = cond_tensor(d["streets"][sl], d["start"][sl], d["end"][sl])
            st = steer_fn(pref, d["main"][sl], d["streets"][sl], steer) if steer and pref != "any" else None
            prob, _ = sample(model, torch.from_numpy(cond), steps=STEPS, seed=0, steer=st)
            prob = prob.numpy()
            k = PREFS.index(pref)
            PREDS[(system, pref)][sl] = np.packbits((prob >= 0.5).reshape(len(sl), -1), axis=-1)
            for j, i in enumerate(sl):
                v = judge(prob[j], d["streets"][i], tuple(d["start"][i]), tuple(d["end"][i]),
                          float(d["shortest"][i]))
                out.append(record(system, pref, i, d, v, d["best_share"][i, 0], d["best_share"][i, k]))
        print(f"  {system}: {sl[-1] + 1}/{N} {time.time() - t0:.0f}s", flush=True)
    return out


def pick_best(pref, cands):
    """Inference-time choice among seeds, using only what the page also knows:
    drop routes the judge rejects, then take the one that best fits the
    preference (lowest weighted cost: main pixels x3 for quiet, side x3 for main)."""
    valid = [(v, sh) for v, sh in cands if v.valid]
    if not valid:
        return cands[0][0]
    def cost(item):
        v, sh = item
        w = {"any": 1.0, "quiet": 1.0 + 2.0 * sh, "main": 1.0 + 2.0 * (1.0 - sh)}[pref]
        return v.length * w
    return min(valid, key=cost)[0]


def run_best_of(system, model, d, prefs, batch, n_seeds):
    """Sample n_seeds routes per trip and keep one with pick_best."""
    N = len(d["streets"])
    out = []
    t0 = time.time()
    for pref in prefs:
        PREDS[(system, pref)] = np.zeros((N, 512), np.uint8)
    for b0 in range(0, N, batch):
        sl = np.arange(b0, min(N, b0 + batch))
        for pref in prefs:
            k = PREFS.index(pref)
            cond = torch.from_numpy(cond_tensor(d["streets"][sl], d["start"][sl], d["end"][sl], d["main"][sl],
                                                np.full(len(sl), PREF_VALUE[pref], np.float32)))
            cands = [[] for _ in sl]
            for sd in range(n_seeds):
                prob, _ = sample(model, cond, steps=STEPS, seed=sd)
                prob = prob.numpy()
                for j, i in enumerate(sl):
                    v = judge(prob[j], d["streets"][i], tuple(d["start"][i]), tuple(d["end"][i]),
                              float(d["shortest"][i]))
                    sh = main_share(v.path, d["main"][i]) if v.valid else 0.0
                    cands[j].append((v, sh, prob[j] >= 0.5))
            for j, i in enumerate(sl):
                best_v = pick_best(pref, [(v, sh) for v, sh, _ in cands[j]])
                mask = next(m for v, sh, m in cands[j] if v is best_v)
                PREDS[(system, pref)][i] = np.packbits(mask.reshape(-1))
                out.append(record(system, pref, i, d, best_v, d["best_share"][i, 0], d["best_share"][i, k]))
        print(f"  {system}: {sl[-1] + 1}/{N} {time.time() - t0:.0f}s", flush=True)
    return out


def run_baseline(d):
    out = []
    for i in range(len(d["streets"])):
        for k, pref in enumerate(PREFS):
            ratio = float(d["best_len"][i, k] / d["shortest"][i])
            v = Verdict(True, "ok", 0, float(d["best_len"][i, k]), ratio)
            r = dict(system="baseline", pref=pref, idx=i, area=str(d["area"][i]), valid=True, reason="ok",
                     ratio=round(ratio, 4), share=round(float(d["best_share"][i, k]), 4),
                     share_any=round(float(d["best_share"][i, 0]), 4),
                     share_best=round(float(d["best_share"][i, k]), 4))
            fol, why = (None, "any") if pref == "any" else check_followed(
                pref, True, r["share"], r["share_any"], r["share_best"])
            r.update(choice=bool(is_choice_trip(pref, r["share_any"], r["share_best"])), followed=fol,
                     follow_why=why, too_long=ratio > 1.5, kind=failure_kind(v, fol, ratio))
            out.append(r)
    return out


def summarise(rows):
    def agg(rs):
        n = len(rs)
        if not n:
            return None
        v = [r for r in rs if r["valid"]]
        ch = [r for r in rs if r["choice"]]
        fol = [r for r in ch if r["followed"]]
        kinds = {}
        for r in rs:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        return dict(
            n=n, valid=round(len(v) / n, 3), valid_ci=wilson(len(v), n),
            ratio_median=round(float(np.median([r["ratio"] for r in v])), 3) if v else None,
            ratio_mean=round(float(np.mean([r["ratio"] for r in v])), 3) if v else None,
            main_share_mean=round(float(np.mean([r["share"] for r in v])), 3) if v else None,
            n_choice=len(ch),
            followed=round(len(fol) / len(ch), 3) if ch else None,
            followed_ci=wilson(len(fol), len(ch)),
            # same, but only over choice trips where the route was valid
            followed_valid=round(len(fol) / max(1, sum(r["valid"] for r in ch)), 3) if ch else None,
            main_share_choice=round(float(np.mean([r["share"] for r in ch if r["valid"]])), 3)
            if any(r["valid"] for r in ch) else None,
            kinds=kinds)
    out = {}
    for sys_ in sorted({r["system"] for r in rows}):
        for pref in PREFS:
            rs = [r for r in rows if r["system"] == sys_ and r["pref"] == pref]
            if not rs:
                continue
            key = f"{sys_}|{pref}"
            out[key] = {"all": agg(rs)}
            out[key]["first_test_areas"] = agg([r for r in rs if r["area"] in FIRST_TEST_AREAS])
            for g in sorted(set(GROUPS.values())):
                out[key][g] = agg([r for r in rs if GROUPS.get(r["area"]) == g])
            for a in sorted({r["area"] for r in rs}):
                out[key][a] = agg([r for r in rs if r["area"] == a])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", help="preference model checkpoint (ema.pt)")
    ap.add_argument("--new-onnx", help="or the exported preference model (model.onnx)")
    ap.add_argument("--old", help="first Detour model, ONNX (4 input channels)")
    ap.add_argument("--data", default="data/cache/test.npz")
    ap.add_argument("--out", default="results/pref_eval.json")
    ap.add_argument("--traces", default="results/pref_traces.jsonl")
    ap.add_argument("--preds", default="results/pref_preds.npz")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--skip-steer", action="store_true")
    ap.add_argument("--best-of", type=int, default=0, help="also run the new model with N seeds + pick_best")
    ap.add_argument("--only-best-of", action="store_true", help="skip the single-seed new-model run")
    ap.add_argument("--resummarise", action="store_true",
                    help="rebuild --out from saved --traces (recomputing failure kinds), no model runs")
    args = ap.parse_args()
    if args.resummarise:
        rows = [json.loads(l) for l in open(args.traces)]
        for r in rows:
            v = Verdict(r["valid"], r["reason"], 0, 0.0, r["ratio"] if r["valid"] else float("inf"))
            r["kind"] = failure_kind(v, r["followed"], v.ratio)
        with open(args.traces, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        pathlib.Path(args.out).write_text(json.dumps(summarise(rows), indent=1))
        print("rebuilt", args.out, "from", len(rows), "traces")
        return
    torch.set_num_threads(args.threads)
    d = dict(np.load(args.data))
    if args.limit:
        d = {k: v[: args.limit] for k, v in d.items()}
    rows = run_baseline(d)
    if args.new or args.new_onnx:
        if args.new:
            m = RouteUNet(in_ch=6)
            m.load_state_dict(torch.load(args.new, map_location="cpu"))
            m.eval()
        else:
            m = OnnxModel(args.new_onnx)
        if not args.only_best_of:
            rows += run_model("new", m, d, PREFS, args.batch, conditioned=True)
        if args.best_of:
            rows += run_best_of(f"new best-of-{args.best_of}", m, d, PREFS, args.batch, args.best_of)
    if args.old:
        old = OnnxModel(args.old)
        rows += run_model("old", old, d, ("any",), args.batch, conditioned=False)
        if not args.skip_steer:
            rows += run_model("old+steer", old, d, ("quiet", "main"), args.batch, conditioned=False,
                              steer=STEER)
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.traces, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=lambda o: o.item()) + "\n")
    np.savez_compressed(args.preds, **{f"{a}|{b}": v for (a, b), v in PREDS.items()})
    res = summarise(rows)
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1, default=lambda o: o.item()))
    for k, v in res.items():
        a = v["all"]
        print(f"{k:22s} valid {a['valid']:.3f} followed {a['followed']} ratio {a['ratio_median']} "
              f"main share {a['main_share_mean']} (choice {a['main_share_choice']}, n={a['n_choice']})")


if __name__ == "__main__":
    main()
