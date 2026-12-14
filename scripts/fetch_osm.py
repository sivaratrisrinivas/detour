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

ENDPOINT = "https://overpass-api.de/api/interpreter"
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
    for i, area in enumerate(AREAS):
        dest = OUT / f"{area.key}.json.gz"
        if dest.exists():
            print("skip", area.key)
            continue
        body = urllib.parse.urlencode({"data": query(area.bbox())}).encode()
        req = urllib.request.Request(ENDPOINT, data=body,
                                     headers={"User-Agent": "detour-street-research/0.1"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    doc = json.load(r)
                break
            except Exception as exc:  # 429/504 from a busy server: back off
                print(area.key, "attempt", attempt, "failed:", exc)
                time.sleep(30 * (attempt + 1))
        else:
            raise SystemExit(f"could not fetch {area.key}")
        n = sum(1 for e in doc.get("elements", []) if e.get("type") == "way")
        with gzip.open(dest, "wt") as f:
            json.dump(doc, f, separators=(",", ":"))
        print(f"{area.key}: {n} ways")
        if i < len(AREAS) - 1:
            time.sleep(10)


if __name__ == "__main__":
    main()
