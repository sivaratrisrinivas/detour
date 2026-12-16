"""Shrink results/pref_eval.json to the few numbers the page shows.

    python scripts/web_results.py results/pref_eval.json web/assets/results.json
"""
import json
import sys

SYSTEMS = [  # (key in the eval, label on the page)
    ("baseline", "Shortest-path search with the same weights"),
    ("new best-of-4", "New model, best of 4 tries (this page)"),
    ("new", "New model, one try"),
    ("old+steer", "Old model, nudged while denoising"),
]


def main(src, dst):
    res = json.load(open(src))
    out = {"systems": []}
    for key, label in SYSTEMS:
        row = {"key": key, "label": label}
        for pref in ("quiet", "main"):
            a = res.get(f"{key}|{pref}", {}).get("all")
            if not a:
                break
            row[pref] = {k: a[k] for k in ("n", "valid", "followed", "n_choice", "ratio_median", "main_share_choice")}
        else:
            out["systems"].append(row)
    a = res.get("new|any", {}).get("all")
    if a:
        out["any"] = {k: a[k] for k in ("n", "valid", "ratio_median")}
    o = res.get("old|any", {}).get("all")
    if o:
        out["old_any"] = {k: o[k] for k in ("n", "valid", "ratio_median")}
    json.dump(out, open(dst, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
