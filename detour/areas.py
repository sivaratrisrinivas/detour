"""The map areas Detour uses, and which ones are held out from training.

Each area is a square of side 2 * HALF_KM centred on a point. Training areas
are Bengaluru neighbourhoods; test areas are two other Bengaluru
neighbourhoods plus three world cities the model never sees in training.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

HALF_KM = 1.25          # half side of each square area
METRES_PER_PX = 15.0    # one image pixel is 15 m of city


@dataclass(frozen=True)
class Area:
    key: str
    name: str
    lat: float
    lon: float
    split: str  # "train" or "test"

    def bbox(self) -> tuple[float, float, float, float]:
        """(south, west, north, east) in degrees."""
        dlat = HALF_KM / 110.574
        dlon = HALF_KM / (111.320 * math.cos(math.radians(self.lat)))
        return (self.lat - dlat, self.lon - dlon, self.lat + dlat, self.lon + dlon)


AREAS: list[Area] = [
    # Bengaluru, training
    Area("blr-jayanagar", "Jayanagar, Bengaluru", 12.9250, 77.5838, "train"),
    Area("blr-koramangala", "Koramangala, Bengaluru", 12.9352, 77.6245, "train"),
    Area("blr-indiranagar", "Indiranagar, Bengaluru", 12.9719, 77.6412, "train"),
    Area("blr-basavanagudi", "Basavanagudi, Bengaluru", 12.9422, 77.5738, "train"),
    Area("blr-btm", "BTM Layout, Bengaluru", 12.9166, 77.6101, "train"),
    Area("blr-banashankari", "Banashankari, Bengaluru", 12.9255, 77.5468, "train"),
    Area("blr-vijayanagar", "Vijayanagar, Bengaluru", 12.9719, 77.5370, "train"),
    Area("blr-jpnagar", "JP Nagar, Bengaluru", 12.9063, 77.5857, "train"),
    # Bengaluru, held out
    Area("blr-malleshwaram", "Malleshwaram, Bengaluru", 13.0035, 77.5709, "test"),
    Area("blr-hsr", "HSR Layout, Bengaluru", 12.9080, 77.6474, "test"),
    # World cities, held out
    Area("paris-marais", "Le Marais, Paris", 48.8590, 2.3580, "test"),
    Area("nyc-eastvillage", "East Village, New York", 40.7265, -73.9815, "test"),
    Area("bcn-eixample", "Eixample, Barcelona", 41.3910, 2.1650, "test"),
]

BY_KEY = {a.key: a for a in AREAS}


def overlaps(a: Area, b: Area) -> bool:
    s1, w1, n1, e1 = a.bbox()
    s2, w2, n2, e2 = b.bbox()
    return not (n1 <= s2 or n2 <= s1 or e1 <= w2 or e2 <= w1)


def check_split() -> None:
    """No test area may touch any training area (no leakage of streets)."""
    train = [a for a in AREAS if a.split == "train"]
    test = [a for a in AREAS if a.split == "test"]
    for t in test:
        for tr in train:
            if overlaps(t, tr):
                raise ValueError(f"test area {t.key} overlaps training area {tr.key}")
