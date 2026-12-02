"""Export compact data for the web article and static PNG figures.

Outputs:
  site/buildings.json   one record per evaluated building (for map + lookup)
  site/wards.json       simplified ward outlines
  site/summary.json     the numbers the article charts use
  outputs/figures/*.png static versions of the charts (README / notebook)
Run:  python src/04_export.py
"""
import json

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd

from common import FIG, OUT, PROC, RAW, ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SITE = ROOT / "site"
SITE.mkdir(exist_ok=True)
R = json.loads((OUT / "results.json").read_text())
b = pd.read_csv(PROC / "buildings_joined.csv", index_col="RSN")
e = b[b.score.notna() & (b.units > 0)].copy()
fi = pd.read_csv(PROC / "fire_inspections_clean.csv", parse_dates=["open"])

# ---- buildings.json: arrays-of-values keeps it small --------------------
cols = ["address", "ward_name", "neighbourhood", "property_type", "year_built", "units", "score",
        "eval_date", "fire_inspections_since2023", "fire_violations_since2023", "fire_enforcement_since2023",
        "fire_median_days_to_close", "health_cases", "health_hazard_types", "flag_rentsafe", "flag_fire",
        "flag_health", "n_systems_flagging", "lat", "lon", "management_company"]
x = e[cols].copy()
x["lat"] = x["lat"].round(5)
x["lon"] = x["lon"].round(5)
x["address"] = x["address"].str.title().str.replace(r"\b(St|Rd|Ave|Dr|Blvd|Crt|Cres|Pl) (E|W|N|S)\b",
                                                       lambda m: f"{m.group(1)} {m.group(2).upper()}", regex=True)
x["property_type"] = x["property_type"].replace({"SOCIAL HOUSING": "Social housing", "PRIVATE": "Private", "TCHC": "TCHC"})
for c in ["flag_rentsafe", "flag_fire", "flag_health"]:
    x[c] = x[c].astype(int)
x = x.replace({np.nan: None})
rows = [[None if (isinstance(v, float) and np.isnan(v)) else (int(v) if isinstance(v, (np.integer,)) else v)
         for v in r] for r in x.reset_index().itertuples(index=False)]
(SITE / "buildings.json").write_text(json.dumps({"cols": ["RSN"] + cols, "rows": rows},
                                                separators=(",", ":"), default=str))

# ---- wards.json ---------------------------------------------------------
w = gpd.read_file(RAW / "wards.geojson")[["AREA_SHORT_CODE", "AREA_NAME", "geometry"]]
w["geometry"] = w.geometry.simplify(0.0004, preserve_topology=True)
gj = json.loads(w.to_json())
for f in gj["features"]:
    g = f["geometry"]

    def rnd(c):
        return [rnd(i) for i in c] if isinstance(c[0], list) else [round(c[0], 4), round(c[1], 4)]
    g["coordinates"] = rnd(g["coordinates"])
(SITE / "wards.json").write_text(json.dumps(gj, separators=(",", ":")))

# ---- summary.json -------------------------------------------------------
fw = fi[fi.in_window & (fi.n_violations > 0)]
bins = [-1, 30, 90, 180, 365, 1e9]
labels = ["≤30 days", "31–90", "91–180", "181–365", "Over a year"]
dist = pd.cut(fw.days_to_close, bins, labels=labels).value_counts(normalize=True).reindex(labels)
S = {
    "n_buildings": R["n_buildings"], "n_units": R["n_units"], "q1": R["q1"], "q2": R["q2"],
    "q3_wards": R["q3"]["wards"], "q3_corr": R["q3"]["neighbourhood_spearman"],
    "q3_top_nbhd": R["q3"]["top_neighbourhoods_flagged_2plus"], "q4_by_type": R["q4"]["by_type"],
    "q4_by_age": R["q4"]["by_age"], "q4_score_fire_irr": R["q4"]["score_10pt_lower_fire_IRR"],
    "q4_score_health_or": R["q4"]["score_10pt_lower_health_OR"],
    "q4_mgmt": R["q4"]["management_companies_15plus"], "q5": R["q5"], "q6": R["q6"],
    "q6_days_dist": {k: round(100 * v, 1) for k, v in dist.items()},
    "other": R["condos_other"], "robust": R["robustness"], "build": R["build"], "dawes": R["dawes"],
    "three": R["three_system_buildings"],
}
(SITE / "summary.json").write_text(json.dumps(S, separators=(",", ":"), ensure_ascii=False, default=str))

# ---- static figures -------------------------------------------------------
INK, MUTED, GRID = "#1b1d22", "#6b6b6b", "#e6e6e6"
C_RS, C_FIRE, C_HEALTH = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


# 1. score band gradient
band = pd.DataFrame(R["q1"]["by_score_band"])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].bar(band.score_band, band.fire_violations_per_1000_units, color=C_FIRE, width=0.6)
ax[0].set_title("Fire Code violations per 1,000 units (2023–2026)", loc="left", fontsize=10, color=INK)
ax[1].bar(band.score_band, band.health_cases_per_1000_units, color=C_HEALTH, width=0.6)
ax[1].set_title("Health investigations per 1,000 units (2024–2026)", loc="left", fontsize=10, color=INK)
for a in ax:
    a.set_xlabel("Latest RentSafeTO score")
    a.yaxis.grid(True, color=GRID)
    a.set_axisbelow(True)
save(fig, "f1_score_band_gradient.png")

# 2. systems flagging, observed vs expected
ns = R["q1"]["n_systems"]
k = ["0", "1", "2", "3"]
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.bar(np.arange(4) - 0.18, [ns[i]["observed"] for i in k], 0.36, color=INK, label="Observed")
ax.bar(np.arange(4) + 0.18, [ns[i]["expected_if_independent"] for i in k], 0.36, color="#b9b9b9",
       label="Expected if the systems were unrelated")
ax.set_xticks(range(4), ["None", "One", "Two", "All three"])
ax.set_yscale("log")
ax.set_ylabel("Buildings (log scale)")
ax.legend(frameon=False)
ax.set_title("How many systems flag each building", loc="left", color=INK)
save(fig, "f2_systems_flagging.png")

# 3. blind spot composition
q2 = R["q2"]
flagged = q2["good_but_fire_or_health"] / (q2["share_of_all_fire_or_health_flagged_with_good_score_pct"] / 100)
fig, ax = plt.subplots(figsize=(8, 1.6))
ax.barh([0], [q2["share_of_all_fire_or_health_flagged_with_good_score_pct"]], color=C_RS)
ax.barh([0], [100 - q2["share_of_all_fire_or_health_flagged_with_good_score_pct"]],
        left=[q2["share_of_all_fire_or_health_flagged_with_good_score_pct"]], color="#cfcfcf")
ax.set_xlim(0, 100)
ax.set_yticks([])
ax.set_title(f"Of {flagged:.0f} buildings flagged by Fire or Health, share with a RentSafeTO score of 90+",
             loc="left", color=INK, fontsize=10)
save(fig, "f3_blind_spots.png")

# 4. wards
wt = pd.DataFrame(R["q3"]["wards"]).sort_values("pct_units_flagged_2plus")
fig, ax = plt.subplots(figsize=(7, 6.5))
ax.barh(wt.name, wt.pct_units_flagged_2plus, color=INK, height=0.6)
ax.set_xlabel("% of RentSafeTO units in buildings flagged by 2+ systems")
ax.xaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
save(fig, "f4_wards.png")

# 5. pests
q5 = R["q5"]
fig, ax = plt.subplots(figsize=(7, 2.2))
vals = [q5["all_buildings_common_area_pests_top_score_pct"], q5["bedbug_buildings_common_area_pests_top_score_pct"]]
ax.barh(["All evaluated buildings", f"Buildings with a bed bug\ninvestigation (n={q5['bedbug_buildings']})"],
        vals, color=[C_RS, C_HEALTH], height=0.5)
for i, v in enumerate(vals):
    ax.text(v - 1, i, f"{v:.1f}%", va="center", ha="right", color="white", fontweight="bold")
ax.set_xlim(0, 100)
ax.set_title("Share given the top 'common area pests' score (3 of 3)", loc="left", color=INK)
save(fig, "f5_pests.png")

# 6. fire days to close
fig, ax = plt.subplots(figsize=(7, 3))
ax.bar(list(S["q6_days_dist"].keys()), list(S["q6_days_dist"].values()), color=C_FIRE, width=0.6)
ax.set_ylabel("% of inspections with violations")
ax.set_title("Fire inspections with violations, opened 2023–2026: days from open to close", loc="left", color=INK)
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
save(fig, "f6_fire_days.png")

# 7. map
fig, ax = plt.subplots(figsize=(9, 6.5))
w.boundary.plot(ax=ax, color="#c9c9c9", linewidth=0.6)
ramp = {0: ("#cfcac0", 3), 1: ("#8c857a", 7), 2: ("#2d2a26", 16), 3: ("#e4002b", 40)}
for n in range(4):
    s = e[e.n_systems_flagging == n]
    ax.scatter(s.lon, s.lat, s=ramp[n][1], color=ramp[n][0], lw=0, label=f"{n} systems ({len(s):,})", zorder=2 + n)
ax.set_axis_off()
ax.legend(frameon=False, loc="lower right")
ax.set_title("RentSafeTO buildings by number of inspection systems flagging them", loc="left", color=INK)
save(fig, "f0_map.png")
print("site files:", [(p.name, p.stat().st_size) for p in SITE.iterdir()])
