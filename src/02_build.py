"""Clean, match and link the three inspection systems into one building table.

Outputs (data/processed/):
  rentsafe_latest.csv         latest 2023+ evaluation per building, joined to registration
  rentsafe_geoid_match.csv    how each RentSafeTO building was matched to Address Points
  fire_inspections_clean.csv  one row per fire inspection (InspectionThread)
  health_cases_clean.csv      one row per health investigation case x hazard
  buildings_joined.csv        THE reusable building-level table (one row per RSN)
  other_highrise.csv          fire/health GEO_IDs not in RentSafeTO (condos etc.)
Run:  python src/02_build.py
"""
import json
import re

import geopandas as gpd
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from common import (FIRE_WINDOW_START, PROC, RAW, TORONTO_CRS, addr_key,
                    norm_street, parse_address, point_xy)

stats = {}

# --------------------------------------------------------------------------
# 1. RentSafeTO: latest evaluation per building + registration
# --------------------------------------------------------------------------
ev = pd.read_csv(RAW / "rentsafe_eval.csv", na_values=["N/A", "N/A ", " N/A"], low_memory=False)
ev.columns = [c.strip() for c in ev.columns]
ev["EVALUATION COMPLETED ON"] = pd.to_datetime(ev["EVALUATION COMPLETED ON"])
stats["rentsafe_eval_rows"] = len(ev)
stats["rentsafe_year_evaluated_bad_values"] = ev.loc[ev["YEAR EVALUATED"] > 2100, "YEAR EVALUATED"].astype(str).tolist()
ev["YEAR EVALUATED"] = ev["EVALUATION COMPLETED ON"].dt.year  # fix '202510' quirk
ev = ev.sort_values(["RSN", "EVALUATION COMPLETED ON"])
ev["n_evaluations"] = ev.groupby("RSN")["RSN"].transform("size")
prev = ev.groupby("RSN")["CURRENT BUILDING EVAL SCORE"].apply(lambda s: s.iloc[-2] if len(s) > 1 else np.nan)
latest = ev.groupby("RSN").tail(1).set_index("RSN")
latest["previous_score"] = prev

reg = pd.read_csv(RAW / "rentsafe_reg.csv", low_memory=False).set_index("RSN")
stats["rentsafe_registered"] = len(reg)
stats["registered_without_2023_eval"] = int((~reg.index.isin(latest.index)).sum())


def clean_company(s):
    if pd.isna(s) or not str(s).strip():
        return np.nan
    s = re.sub(r"[.,]", " ", str(s).upper())
    s = re.sub(r"\b(INC|LTD|LIMITED|CORP|CORPORATION|CO|LLP|LP|THE)\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s in {"TCH", "TCHC", "TORONTO COMMUNITY HOUSING", "TORONTO COMMUNITY HOUSING CORP"}:
        s = "TORONTO COMMUNITY HOUSING"
    return s.title()


rs = pd.DataFrame(index=reg.index)
rs["address"] = reg["SITE_ADDRESS"].str.replace(r"\s+", " ", regex=True).str.strip()
rs["ward"] = reg["WARD"]
rs["property_type"] = reg["PROPERTY_TYPE"]
rs["year_built"] = reg["YEAR_BUILT"]
rs["storeys"] = reg["CONFIRMED_STOREYS"]
rs["units"] = reg["CONFIRMED_UNITS"]
rs["management_company"] = reg["PROP_MANAGEMENT_COMPANY_NAME"].map(clean_company)
rs["sprinklers"] = reg["SPRINKLER_SYSTEM"]
rs["cooling_room"] = reg["IS_THERE_A_COOLING_ROOM"]
rs["air_conditioning"] = reg["AIR_CONDITIONING_TYPE"]
L = latest.reindex(rs.index)
rs["ward_name"] = L["WARDNAME"]
rs["eval_date"] = L["EVALUATION COMPLETED ON"].dt.date
rs["n_evaluations"] = L["n_evaluations"]
rs["score"] = L["CURRENT BUILDING EVAL SCORE"]
rs["proactive_score"] = L["PROACTIVE BUILDING SCORE"]
rs["reactive_score"] = L["CURRENT REACTIVE SCORE"]
rs["previous_score"] = L["previous_score"]
rs["common_area_pests"] = L["COMMON AREA PESTS"]
rs["pest_control_log"] = L["PEST CONTROL LOG"]
rs["lat"] = L["LATITUDE"]
rs["lon"] = L["LONGITUDE"]
# registration units are owner-reported; fall back to evaluation's confirmed units
rs["units"] = rs["units"].where(rs["units"] > 0, L["CONFIRMED UNITS"])
rs.to_csv(PROC / "rentsafe_latest.csv")

# --------------------------------------------------------------------------
# 2. Address Points index (GEO_ID == ADDRESS_POINT_ID; verified below)
# --------------------------------------------------------------------------
ap = pd.read_csv(RAW / "address_points.csv", low_memory=False,
                 usecols=["ADDRESS_POINT_ID", "LO_NUM", "LO_NUM_SUF", "HI_NUM", "HI_NUM_SUF", "LINEAR_NAME_FULL",
                          "ADDRESS_FULL", "ADDRESS_CLASS_DESC", "geometry"])
xy = ap["geometry"].map(point_xy)
ap["lon"], ap["lat"] = xy.str[0], xy.str[1]
ap["street"] = ap["LINEAR_NAME_FULL"].map(norm_street)
ap["class_rank"] = ap["ADDRESS_CLASS_DESC"].map({"Land": 0, "Structure": 1}).fillna(2)
ap = ap.sort_values("class_rank")
def _suf(x):
    return "" if pd.isna(x) or str(x) in ("None", "") else str(x).strip().upper()


idx = {}
for apid, lo, ls, hi, hs, st in ap[["ADDRESS_POINT_ID", "LO_NUM", "LO_NUM_SUF", "HI_NUM", "HI_NUM_SUF",
                                    "street"]].itertuples(index=False):
    for n, sf in {(lo, _suf(ls)), (hi, _suf(hs))}:
        if pd.notna(n):
            idx.setdefault(f"{int(n)}{sf} {st}", []).append(int(apid))
streets_by_num = {}
for k in idx:
    n, st = k.split(" ", 1)
    streets_by_num.setdefault(n, []).append(st)
ap_lookup = ap.set_index("ADDRESS_POINT_ID")

gap = gpd.GeoDataFrame(ap[["ADDRESS_POINT_ID", "ADDRESS_FULL"]],
                       geometry=gpd.points_from_xy(ap.lon, ap.lat), crs="EPSG:4326").to_crs(TORONTO_CRS)
ap_mxy = dict(zip(gap["ADDRESS_POINT_ID"].astype(int), zip(gap.geometry.x, gap.geometry.y)))
g_rs = gpd.GeoDataFrame(rs[["lat", "lon"]].dropna(), geometry=gpd.points_from_xy(
    rs["lon"].dropna(), rs["lat"].dropna()), crs="EPSG:4326").to_crs(TORONTO_CRS)
rs_mxy = dict(zip(g_rs.index, zip(g_rs.geometry.x, g_rs.geometry.y)))
MAX_CANDIDATE_M = 250  # Toronto repeats street names across former municipalities


def _d(apid, rsn):
    if rsn not in rs_mxy or apid not in ap_mxy:
        return np.nan
    (x1, y1), (x2, y2) = rs_mxy[rsn], ap_mxy[apid]
    return float(np.hypot(x1 - x2, y1 - y2))


def pick(cands, rsn):
    """Keep candidates near the building's own coordinate; nearest first."""
    cands = list(dict.fromkeys(cands))
    if rsn not in rs_mxy:
        return cands
    near = sorted((c for c in cands if _d(c, rsn) <= MAX_CANDIDATE_M), key=lambda c: _d(c, rsn))
    return near


def range_numbers(lo, hi):
    step = 2 if (hi - lo) % 2 == 0 else 1
    return [lo] + [n for n in range(lo + step, hi + 1, step)][:25]


# --------------------------------------------------------------------------
# 3. Match RentSafeTO buildings -> Address Point(s)
# --------------------------------------------------------------------------
rows = []
for rsn, addr in rs["address"].items():
    p = parse_address(addr)
    method, primary, geoids, note = "unmatched", None, set(), ""
    if p:
        lo, hi, st, sf = p
        nums = [f"{lo}{sf}"] + [str(n) for n in range_numbers(lo, hi)[1:]]
        own = pick(idx.get(f"{lo}{sf} {st}", []), rsn)
        for n in nums:
            geoids.update(pick(idx.get(f"{n} {st}", []), rsn))
        if own:
            method, primary = "exact", own[0]
        elif geoids:
            method, primary = "exact_range", next(pick(idx[f"{n} {st}"], rsn)[0] for n in nums
                                                   if pick(idx.get(f"{n} {st}", []), rsn))
        else:
            cands = streets_by_num.get(f"{lo}{sf}", [])
            best = process.extractOne(st, cands, scorer=fuzz.ratio) if cands else None
            fz = pick(idx[f"{lo}{sf} {best[0]}"], rsn) if best and best[1] >= 88 else []
            if fz:
                method, primary = "fuzzy_street", fz[0]
                geoids.update(fz)
                note = f"{st} ~ {best[0]} ({best[1]:.0f})"
    rows.append(dict(RSN=rsn, address=addr, method=method, geoid=primary, geoids=sorted(geoids), note=note))
m = pd.DataFrame(rows).set_index("RSN")

# spatial fallback: nearest address point within 30 m of RentSafeTO coordinates
near = gpd.sjoin_nearest(g_rs, gap, how="left", distance_col="dist_m").groupby(level=0).first()
m["nearest_geoid"] = near["ADDRESS_POINT_ID"]
m["nearest_dist_m"] = near["dist_m"]
need = (m["method"] == "unmatched") & (m["nearest_dist_m"] <= 30)
m.loc[need, "method"] = "nearest_30m"
m.loc[need, "geoid"] = m.loc[need, "nearest_geoid"]
m.loc[need, "geoids"] = m.loc[need, "nearest_geoid"].map(lambda g: [int(g)])

# distance between RentSafeTO coordinate and the matched point (QA)
m["match_dist_m"] = [(_d(int(g), r) if pd.notna(g) else np.nan) for r, g in m["geoid"].items()]
m["matched_ap_address"] = m["geoid"].map(lambda g: ap_lookup["ADDRESS_FULL"].get(g) if pd.notna(g) else None)
if isinstance(m["matched_ap_address"].iloc[0], pd.Series):
    m["matched_ap_address"] = m["matched_ap_address"].map(lambda s: s.iloc[0])
m.to_csv(PROC / "rentsafe_geoid_match.csv")
stats["match_methods"] = m["method"].value_counts().to_dict()
stats["match_rate"] = float((m["method"] != "unmatched").mean())

# Linking priority for a fire/health record:
#   1. a building whose PRIMARY address point is the record's GEO_ID
#   2. a building whose own street address equals the record's address
#   3. a building whose address range covers the record's GEO_ID
#   4. a building whose address range covers the record's address
primary_to_rsn, set_to_rsn, exact_key_to_rsn, range_key_to_rsn = {}, {}, {}, {}
for rsn, row in m.iterrows():
    if pd.notna(row.geoid):
        primary_to_rsn.setdefault(int(row.geoid), rsn)
    for g in row.geoids:
        set_to_rsn.setdefault(int(g), rsn)
for rsn, addr in rs["address"].items():
    p = parse_address(addr)
    if p:
        exact_key_to_rsn.setdefault(addr_key(addr), rsn)
        for n in range_numbers(p[0], p[1]):
            range_key_to_rsn.setdefault(f"{n} {p[2]}", rsn)


def link(geoid, address):
    g = int(geoid) if pd.notna(geoid) else None
    k = addr_key(address)
    if g in primary_to_rsn:
        return primary_to_rsn[g], "geoid"
    if k in exact_key_to_rsn:
        return exact_key_to_rsn[k], "address"
    if g in set_to_rsn:
        return set_to_rsn[g], "geoid_range"
    if k in range_key_to_rsn:
        return range_key_to_rsn[k], "address_range"
    return np.nan, "none"


# Sites: RentSafeTO buildings that share an address point or an identical
# address (e.g. one complex registered as several RSNs). Fire and health
# records at a shared point can only be credited to one of them, so analysis
# also reports site-level totals and a robustness check without shared sites.
parent = {r: r for r in m.index}


def _find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


owner = {}
for rsn, row in m.iterrows():
    keys = [("g", int(g)) for g in row.geoids] + [("a", addr_key(rs.at[rsn, "address"]))]
    for k in keys:
        if k in owner:
            parent[_find(rsn)] = _find(owner[k])
        else:
            owner[k] = rsn
m["site_id"] = [_find(r) for r in m.index]


# --------------------------------------------------------------------------
# 4. Fire: one row per inspection
# --------------------------------------------------------------------------
fr = pd.read_csv(RAW / "fire_inspections.csv", low_memory=False)
stats["fire_rows"] = len(fr)
fr["open"] = pd.to_datetime(fr["INSPECTIONS_OPENDATE"], format="mixed")
fr["close"] = pd.to_datetime(fr["INSPECTIONS_CLOSEDDATE"], format="mixed")
fr["is_violation"] = fr["VIOLATION_FIRE_CODE"].notna() | fr["VIOLATION_DESCRIPTION"].notna()
fi = fr.groupby("InspectionThread").agg(
    geoid=("geoid", "first"), address=("PropertyAddress", "first"),
    property_type=("PropertyType", "first"), ward=("propertyWard", "first"),
    open=("open", "min"), close=("close", "max"),
    n_violations=("is_violation", "sum"),
    enforcement=("Enforcement_Proceedings", lambda s: (s == "Yes").any()),
    geometry=("geometry", "first"))
stats["fire_threads_multi_geoid"] = int((fr.groupby("InspectionThread")["geoid"].nunique() > 1).sum())
fi["days_to_close"] = (fi["close"] - fi["open"]).dt.total_seconds() / 86400
xy = fi["geometry"].map(point_xy)
fi["lon"], fi["lat"] = xy.str[0], xy.str[1]
fi = fi.drop(columns="geometry")
lk = [link(g, a) for g, a in zip(fi["geoid"], fi["address"])]
fi["RSN"] = [x[0] for x in lk]
fi["link_method"] = [x[1] for x in lk]
fi["in_window"] = fi["open"] >= FIRE_WINDOW_START
fi.to_csv(PROC / "fire_inspections_clean.csv")
stats["fire_inspections"] = len(fi)
stats["fire_inspections_linked_to_rentsafe"] = int(fi["RSN"].notna().sum())
stats["fire_link_methods"] = fi["link_method"].value_counts().to_dict()
stats["fire_geoid_in_address_points"] = float(fi["geoid"].dropna().astype(int).isin(set(ap.ADDRESS_POINT_ID)).mean())

# --------------------------------------------------------------------------
# 5. Health: one row per case x hazard (non-hazard admin categories dropped)
# --------------------------------------------------------------------------
hl = pd.read_csv(RAW / "health_inspections.csv")
stats["health_rows"] = len(hl)
ADMIN = {"Freedom of Information", "Education / Presentation", "Consultation"}
stats["health_admin_rows_dropped"] = int(hl["hazard_type"].isin(ADMIN).sum())
hl = hl[~hl["hazard_type"].isin(ADMIN)].copy()
hl["date"] = pd.to_datetime(hl["investigation_date"])
hl["hazard"] = hl["hazard_type"].replace({"Inquiry - Bed Bugs": "Bed Bug"})
xy = hl["geometry"].map(point_xy)
hl["lon"], hl["lat"] = xy.str[0], xy.str[1]
# fill missing GEO_IDs from the address string where possible
miss = hl["geo_id"].isna()
stats["health_rows_missing_geoid"] = int(miss.sum())
hl.loc[miss, "geo_id"] = hl.loc[miss, "address"].map(lambda a: (idx.get(addr_key(a)) or [np.nan])[0])
stats["health_missing_geoid_recovered_by_address"] = int((miss & hl["geo_id"].notna()).sum())
lk = [link(g, a) for g, a in zip(hl["geo_id"], hl["address"])]
hl["RSN"] = [x[0] for x in lk]
hl["link_method"] = [x[1] for x in lk]
hl = hl.drop(columns=["geometry", "unique_id", "_id"])
hl.to_csv(PROC / "health_cases_clean.csv", index=False)
stats["health_cases"] = int(hl["case_id"].nunique())
stats["health_cases_linked_to_rentsafe"] = int(hl.loc[hl.RSN.notna(), "case_id"].nunique())

orders = pd.read_csv(RAW / "health_orders.csv").drop(columns=["PUBLIC_HEALTH_INSPECTOR"])  # never published
orders["RSN"] = [link(g, a)[0] for g, a in zip(orders["GEO_ID"], orders["ADDRESS"])]
stats["health_orders"] = len(orders)
stats["health_orders_linked_to_rentsafe"] = int(orders["RSN"].notna().sum())

# --------------------------------------------------------------------------
# 6. Building-level table
# --------------------------------------------------------------------------
b = rs.join(m[["method", "geoid", "match_dist_m", "site_id"]].rename(columns={"method": "match_method"}))
b["n_geoids"] = m["geoids"].map(len)
b["site_n_buildings"] = b.groupby("site_id")["site_id"].transform("size")
w = fi[fi["in_window"] & fi["RSN"].notna()]
b["fire_inspections_since2023"] = w.groupby("RSN").size()
b["fire_violations_since2023"] = w.groupby("RSN")["n_violations"].sum()
b["fire_enforcement_since2023"] = w.groupby("RSN")["enforcement"].sum()
a_ = fi[fi["RSN"].notna()]
b["fire_inspections_2017on"] = a_.groupby("RSN").size()
b["fire_violations_2017on"] = a_.groupby("RSN")["n_violations"].sum()
b["fire_median_days_to_close"] = w.groupby("RSN")["days_to_close"].median().round(0)
for c in ["fire_inspections_since2023", "fire_violations_since2023", "fire_enforcement_since2023",
          "fire_inspections_2017on", "fire_violations_2017on"]:
    b[c] = b[c].fillna(0).astype(int)

hc = hl[hl["RSN"].notna()]
b["health_cases"] = hc.groupby("RSN")["case_id"].nunique()
b["health_cases_2026"] = hc[hc["date"].dt.year == 2026].groupby("RSN")["case_id"].nunique()
for hz, col in [("Bed Bug", "health_bedbug"), ("Mould", "health_mould"),
                ("Indoor Air Quality", "health_air_quality"), ("Indoor Sanitation", "health_sanitation")]:
    b[col] = hc[hc["hazard"] == hz].groupby("RSN")["case_id"].nunique()
b["health_hazard_types"] = hc.groupby("RSN")["hazard"].apply(lambda s: "; ".join(sorted(set(s))))
b["health_order_2026"] = b.index.isin(orders["RSN"].dropna())
for c in ["health_cases", "health_cases_2026", "health_bedbug", "health_mould",
          "health_air_quality", "health_sanitation"]:
    b[c] = b[c].fillna(0).astype(int)

# location: RentSafeTO coordinate, else matched address point
ap_xy = ap.drop_duplicates("ADDRESS_POINT_ID").set_index("ADDRESS_POINT_ID")[["lat", "lon"]]
b["lat"] = b["lat"].fillna(b["geoid"].map(ap_xy["lat"]))
b["lon"] = b["lon"].fillna(b["geoid"].map(ap_xy["lon"]))
gb = gpd.GeoDataFrame(b[["lat", "lon"]].dropna(), geometry=gpd.points_from_xy(
    b["lon"].dropna(), b["lat"].dropna()), crs="EPSG:4326")
nb = gpd.read_file(RAW / "neighbourhoods.geojson")[["AREA_SHORT_CODE", "AREA_NAME", "geometry"]]
j = gpd.sjoin(gb, nb, how="left", predicate="within").groupby(level=0).first()
b["neighbourhood_id"] = j["AREA_SHORT_CODE"]
b["neighbourhood"] = j["AREA_NAME"]

# ---- flags --------------------------------------------------------------
ev_ok = b["score"].notna()
LOW_SCORE = float(b.loc[ev_ok, "score"].quantile(0.10))
FIRE_HIGH = float(b.loc[ev_ok, "fire_violations_since2023"].quantile(0.90))
b["flag_rentsafe"] = ev_ok & (b["score"] <= LOW_SCORE)
b["flag_fire"] = (b["fire_violations_since2023"] >= FIRE_HIGH) | (b["fire_enforcement_since2023"] > 0)
b["flag_health"] = b["health_cases"] > 0
b["n_systems_flagging"] = b[["flag_rentsafe", "flag_fire", "flag_health"]].sum(axis=1)
stats["flag_thresholds"] = {"low_rentsafe_score_max": LOW_SCORE,
                            "fire_violations_since2023_min": FIRE_HIGH}
for c in ["fire_violations_since2023", "health_cases"]:
    b[f"site_{c}"] = b.groupby("site_id")[c].transform("sum")
stats["buildings_in_shared_sites"] = int((b["site_n_buildings"] > 1).sum())
b.index.name = "RSN"
b.sort_values("address").to_csv(PROC / "buildings_joined.csv")
stats["buildings"] = len(b)
stats["buildings_with_eval"] = int(ev_ok.sum())

# --------------------------------------------------------------------------
# 7. Buildings outside RentSafeTO (condos, co-ops, care homes, low-rise rentals)
# --------------------------------------------------------------------------
of = fi[fi["RSN"].isna() & fi["in_window"] & fi["geoid"].notna()]
oh = hl[hl["RSN"].isna() & hl["geo_id"].notna()]
o = pd.DataFrame({
    "address": pd.concat([of.groupby("geoid")["address"].first(), oh.groupby("geo_id")["address"].first()]).groupby(level=0).first(),
})
o["fire_property_type"] = of.groupby("geoid")["property_type"].first()
o["fire_inspections_since2023"] = of.groupby("geoid").size()
o["fire_violations_since2023"] = of.groupby("geoid")["n_violations"].sum()
o["health_cases"] = oh.groupby("geo_id")["case_id"].nunique()
o["health_hazard_types"] = oh.groupby("geo_id")["hazard"].apply(lambda s: "; ".join(sorted(set(s))))
o[["fire_inspections_since2023", "fire_violations_since2023", "health_cases"]] = \
    o[["fire_inspections_since2023", "fire_violations_since2023", "health_cases"]].fillna(0).astype(int)
o["lat"] = o.index.map(ap_xy["lat"]); o["lon"] = o.index.map(ap_xy["lon"])
o.index.name = "geoid"
o.to_csv(PROC / "other_highrise.csv")
stats["other_geoids"] = len(o)

(PROC / "build_stats.json").write_text(json.dumps(stats, indent=2, default=str))
print(json.dumps(stats, indent=2, default=str))
