"""Fetch the street ways for every area from the public Overpass API.

Runs in GitHub Actions (this repo's workflow), because the dev machine can't
reach OpenStreetMap. One query per area, spaced out, well inside Overpass's
usage policy. Output: data/osm/<key>.json.gz (raw Overpass JSON, ODbL).
"""
from __future__ import annotations

import gzip
import json
import pathlib
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from detour.areas import AREAS, check_split  # noqa: E402

# Public Overpass instances listed on the OSM wiki; we rotate when one is busy.
ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
HIGHWAYS = ("primary|secondary|tertiary|unclassified|residential|living_street|"
            "primary_link|secondary_link|tertiary_link|trunk|trunk_link")
OUT = pathlib.Path(__file__).resolve().parents[1] / "data" / "osm"


def query(bbox) -> str:
    s, w, n, e = bbox
    return (f'[out:json][timeout:90];way["highway"~"^({HIGHWAYS})$"]'
            f"({s:.6f},{w:.6f},{n:.6f},{e:.6f});out geom;")


def main() -> None:
    check_split()
    OUT.mkdir(parents=True, exist_ok=True)
    missing = []
    for i, area in enumerate(AREAS):
        dest = OUT / f"{area.key}.json.gz"
        if dest.exists():
            print("skip", area.key)
            continue
        body = urllib.parse.urlencode({"data": query(area.bbox())}).encode()
        doc = None
        for attempt in range(8):
            url = ENDPOINTS[attempt % len(ENDPOINTS)]
            req = urllib.request.Request(url, data=body,
                                         headers={"User-Agent": "detour-street-research/0.1"})
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    doc = json.load(r)
                if doc.get("remark"):          # Overpass reports timeouts here
                    raise RuntimeError(doc["remark"][:120])
                print(area.key, "from", url)
                break
            except Exception as exc:  # 429/502/504 from a busy server: try the next one
                print(area.key, "attempt", attempt, url, "failed:", exc)
                doc = None
                time.sleep(15 * (attempt // len(ENDPOINTS) + 1))
        if doc is None:
            missing.append(area.key)
            continue
        n = sum(1 for e in doc.get("elements", []) if e.get("type") == "way")
        with gzip.open(dest, "wt") as f:
            json.dump(doc, f, separators=(",", ":"))
        print(f"{area.key}: {n} ways")
        if i < len(AREAS) - 1:
            time.sleep(10)
    if missing:
        raise SystemExit(f"could not fetch: {', '.join(missing)}")


if __name__ == "__main__":
    main()
