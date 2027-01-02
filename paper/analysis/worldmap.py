"""Country outlines for the maps: Natural Earth (public domain) 1:110m, as packaged in world-atlas 2.0.2 (license in world/)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUTLINES = Path(__file__).with_name("world") / "countries-110m.json"
ISO = {"CN": "156", "US": "840", "ID": "360", "IN": "356", "BR": "076", "TR": "792", "DE": "276", "JP": "392", "GB": "826", "IT": "380", "RU": "643", "KR": "410",
       "NG": "566", "ES": "724", "FR": "250"}
ANTARCTICA = "010"


def unwrap(lonlat: np.ndarray) -> np.ndarray:
    """Shift points past the 180th meridian, so that an outline that crosses it stays in one piece."""
    out = lonlat.astype(float).copy()
    out[:, 0] = np.degrees(np.unwrap(np.radians(out[:, 0])))
    return out


def outlines(path: Path = OUTLINES) -> list:
    """(ISO numeric code or None, [rings of longitude and latitude]) for every country, without Antarctica."""
    topo = json.loads(path.read_text())
    scale, shift = (np.array(topo["transform"][k]) for k in ("scale", "translate"))
    arcs = [np.cumsum(np.array(a), axis=0) * scale + shift for a in topo["arcs"]]

    def ring(index: list) -> np.ndarray:
        parts = [arcs[i] if i >= 0 else arcs[~i][::-1] for i in index]
        return unwrap(np.vstack([parts[0]] + [p[1:] for p in parts[1:]]))

    found = []
    for g in topo["objects"]["countries"]["geometries"]:
        polygons = [g["arcs"]] if g["type"] == "Polygon" else g["arcs"]
        if g.get("id") != ANTARCTICA:
            found.append((g.get("id"), [ring(r) for p in polygons for r in p]))
    return found


def equal_earth(lonlat: np.ndarray) -> np.ndarray:
    """Equal Earth projection (Savric, Patterson & Jenny, 2019): areas keep their relative size."""
    a1, a2, a3, a4 = 1.340264, -0.081106, 0.000893, 0.003796
    m = np.sqrt(3) / 2
    lon, lat = np.radians(np.asarray(lonlat, float)).T
    t = np.arcsin(m * np.sin(lat))
    x = lon * np.cos(t) / (m * (a1 + 3 * a2 * t**2 + t**6 * (7 * a3 + 9 * a4 * t**2)))
    return np.column_stack([x, t * (a1 + a2 * t**2 + t**6 * (a3 + a4 * t**2))])
