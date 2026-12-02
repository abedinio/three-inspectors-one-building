"""Shared paths and helpers for Three Inspectors, One Building."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
for p in (RAW, PROC, OUT, FIG):
    p.mkdir(parents=True, exist_ok=True)

# Analysis window. RentSafeTO's current evaluation method began 2023-06-01, so
# fire inspections are counted from 2023-01-01 to line up with that era.
FIRE_WINDOW_START = "2023-01-01"
TORONTO_CRS = "EPSG:2952"  # NAD83(CSRS) / MTM zone 10, metres

# Long street-type / direction words -> the abbreviations Address Points uses.
_WORDS = {
    "AVENUE": "AVE", "AV": "AVE", "STREET": "ST", "ROAD": "RD", "DRIVE": "DR",
    "CRESCENT": "CRES", "COURT": "CRT", "CT": "CRT", "BOULEVARD": "BLVD",
    "PLACE": "PL", "TERRACE": "TER", "TERR": "TER", "GARDENS": "GDNS",
    "CIRCLE": "CRCL", "CIRCUIT": "CRCT", "PARKWAY": "PKWY", "SQUARE": "SQ",
    "HEIGHTS": "HTS", "GROVE": "GRV", "GATE": "GT", "TRAIL": "TRL",
    "EAST": "E", "WEST": "W", "NORTH": "N", "SOUTH": "S",
}
_NUM_RE = re.compile(r"^\s*(\d+)\s*([A-Z])?\s*(?:-\s*(\d+)\s*([A-Z])?)?\s+(.*)$")


def norm_street(s: str) -> str:
    s = str(s).upper()
    s = s.replace("'", "").replace(".", " ").replace(",", " ")
    s = re.sub(r"\bMC\s+(?=[A-Z])", "MC", s)  # "Mc Caul" -> "MCCAUL"
    toks = [_WORDS.get(t, t) for t in s.split()]
    return " ".join(toks)


def parse_address(addr: str):
    """Split '181-183  GERRARD ST E' -> (181, 183, 'GERRARD ST E', '').

    Returns (lo, hi, street, suffix) with hi == lo for single addresses and
    suffix the house-number letter ('1 A ELM GROVE AVE' -> 'A'); None if no
    leading house number.
    """
    if addr is None or (isinstance(addr, float)):
        return None
    a = str(addr).upper().replace("–", "-").replace("—", "-")
    a = re.sub(r"\s+", " ", a).strip()
    a = re.sub(r"\s*-\s*[A-Z]$", "", a)  # trailing '- A' building letters
    m = _NUM_RE.match(a)
    if not m:
        return None
    lo = int(m.group(1))
    hi = int(m.group(3)) if m.group(3) else lo
    if hi < lo or hi - lo > 200:
        hi = lo
    return lo, hi, norm_street(m.group(5)), (m.group(2) or "")


def addr_key(addr: str) -> str | None:
    p = parse_address(addr)
    return None if p is None else f"{p[0]}{p[3]} {p[2]}"


def point_xy(geom_json: str):
    """Fire/health/AP 'geometry' column is a GeoJSON MultiPoint string."""
    try:
        c = json.loads(geom_json)["coordinates"][0]
        return float(c[0]), float(c[1])
    except Exception:  # noqa: BLE001
        return (float("nan"), float("nan"))
