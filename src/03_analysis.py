"""Answer the six research questions from the joined building table.

Outputs: outputs/results.json, outputs/tables/*.csv
Run:  python src/03_analysis.py
"""
import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats as ss

from common import FIRE_WINDOW_START, OUT, PROC, RAW

warnings.filterwarnings("ignore")
TAB = OUT / "tables"
TAB.mkdir(exist_ok=True)
R = {}

b = pd.read_csv(PROC / "buildings_joined.csv", index_col="RSN")
fi = pd.read_csv(PROC / "fire_inspections_clean.csv", parse_dates=["open", "close"])
hl = pd.read_csv(PROC / "health_cases_clean.csv", parse_dates=["date"])
other = pd.read_csv(PROC / "other_highrise.csv")
build = json.loads((PROC / "build_stats.json").read_text())
R["build"] = build

e = b[b["score"].notna() & (b["units"] > 0)].copy()  # evaluated buildings
R["n_buildings"] = int(len(e))
R["n_units"] = int(e["units"].sum())
F = ["flag_rentsafe", "flag_fire", "flag_health"]


def pct(x):
    return round(100 * float(x), 1)


# --------------------------------------------------------------------------
# Q1. Do the systems agree?
# --------------------------------------------------------------------------
q1 = {}
p = e[F].mean()
q1["flag_rates_pct"] = {k: pct(v) for k, v in p.items()}
obs = e["n_systems_flagging"].value_counts().sort_index()
# expected distribution if the three flags were independent
probs = p.values
exp = {k: 0.0 for k in range(4)}
for mask in range(8):
    on = [(mask >> i) & 1 for i in range(3)]
    pr = np.prod([probs[i] if on[i] else 1 - probs[i] for i in range(3)])
    exp[sum(on)] += pr * len(e)
q1["n_systems"] = {int(k): {"observed": int(obs.get(k, 0)), "expected_if_independent": round(exp[k], 1),
                            "units": int(e.loc[e.n_systems_flagging == k, "units"].sum())} for k in range(4)}
pairs = {}
for a, c in [("flag_rentsafe", "flag_fire"), ("flag_rentsafe", "flag_health"), ("flag_fire", "flag_health")]:
    t = pd.crosstab(e[a], e[c])
    orr, pv = ss.fisher_exact(t.values)
    pairs[f"{a}~{c}"] = {"odds_ratio": round(orr, 2), "p_value": float(f"{pv:.2g}"),
                         "both": int(t.loc[True, True]),
                         "share_of_first_also_second_pct": pct(t.loc[True, True] / t.loc[True].sum()),
                         "share_of_not_first_with_second_pct": pct(t.loc[False, True] / t.loc[False].sum())}
q1["pairwise"] = pairs
e["fire_viol_per100u"] = 100 * e["fire_violations_since2023"] / e["units"]
rho, pv = ss.spearmanr(e["score"], e["fire_viol_per100u"])
rho2, pv2 = ss.spearmanr(e["score"], e["health_cases"] / e["units"])
q1["spearman_score_vs_fire_per_unit"] = {"rho": round(rho, 3), "p": float(f"{pv:.2g}")}
q1["spearman_score_vs_health_per_unit"] = {"rho": round(rho2, 3), "p": float(f"{pv2:.2g}")}
bands = pd.cut(e["score"], [0, 75, 80, 85, 90, 95, 100], labels=["≤75", "76–80", "81–85", "86–90", "91–95", "96–100"])
g = e.groupby(bands, observed=True)
band = pd.DataFrame({
    "buildings": g.size(), "units": g["units"].sum(),
    "fire_violations_per_1000_units": 1000 * g["fire_violations_since2023"].sum() / g["units"].sum(),
    "fire_enforcement_pct_buildings": 100 * g["fire_enforcement_since2023"].apply(lambda s: (s > 0).mean()),
    "health_cases_per_1000_units": 1000 * g["health_cases"].sum() / g["units"].sum(),
    "health_any_pct_buildings": 100 * g["flag_health"].mean(),
}).round(2)
band.index.name = "score_band"
band.to_csv(TAB / "q1_by_score_band.csv")
q1["by_score_band"] = band.reset_index().to_dict("records")
R["q1"] = q1

# --------------------------------------------------------------------------
# Q2. Blind spots
# --------------------------------------------------------------------------
q2 = {}
good = e["score"] >= 90
q2["good_score_threshold"] = 90
q2["good_score_buildings"] = int(good.sum())
q2["good_but_fire_flag"] = int((good & e.flag_fire).sum())
q2["good_but_health_case"] = int((good & e.flag_health).sum())
q2["good_but_fire_or_health"] = int((good & (e.flag_fire | e.flag_health)).sum())
q2["good_but_fire_or_health_units"] = int(e.loc[good & (e.flag_fire | e.flag_health), "units"].sum())
q2["share_of_all_fire_or_health_flagged_with_good_score_pct"] = pct(
    (good & (e.flag_fire | e.flag_health)).sum() / (e.flag_fire | e.flag_health).sum())
q2["share_of_health_cases_in_good_score_buildings_pct"] = pct(e.loc[good, "health_cases"].sum() / e["health_cases"].sum())
q2["share_of_fire_enforcement_in_good_score_pct"] = pct(
    e.loc[good, "fire_enforcement_since2023"].sum() / e["fire_enforcement_since2023"].sum())
q2["low_score_no_fire_no_health"] = int((e.flag_rentsafe & ~e.flag_fire & ~e.flag_health).sum())
q2["low_score_total"] = int(e.flag_rentsafe.sum())
hz = hl[hl.RSN.notna()].merge(e[["score"]], left_on="RSN", right_index=True)
hz["good"] = hz["score"] >= 90
q2["hazard_mix_good_vs_rest"] = (pd.crosstab(hz["hazard"], hz["good"], normalize="columns") * 100).round(1) \
    .rename(columns={True: "score_90_plus", False: "score_below_90"}).to_dict()
cols = ["address", "ward_name", "property_type", "units", "score", "fire_violations_since2023",
        "fire_enforcement_since2023", "health_cases", "health_hazard_types"]
bs = e[good & (e.flag_fire | e.flag_health)].copy()
bs["why"] = np.select([bs.flag_fire & bs.flag_health, bs.flag_fire], ["fire + health", "fire"], "health")
bs.sort_values(["fire_enforcement_since2023", "health_cases", "fire_violations_since2023"], ascending=False)[
    cols + ["why"]].to_csv(TAB / "q2_blind_spots.csv")
R["q2"] = q2

# --------------------------------------------------------------------------
# Q3. Where do problems cluster? (per 1,000 units)
# --------------------------------------------------------------------------
q3 = {}


def area_rates(key, name):
    g = e.groupby(key)
    t = pd.DataFrame({
        "name": g[name].first(), "buildings": g.size(), "units": g["units"].sum(),
        "mean_score_unit_weighted": g.apply(lambda d: np.average(d["score"], weights=d["units"])),
        "fire_violations_per_1000_units": 1000 * g["fire_violations_since2023"].sum() / g["units"].sum(),
        "health_cases_per_1000_units": 1000 * g["health_cases"].sum() / g["units"].sum(),
        "pct_units_in_low_score_buildings": 100 * g.apply(lambda d: d.loc[d.flag_rentsafe, "units"].sum() / d["units"].sum()),
        "pct_units_flagged_2plus": 100 * g.apply(lambda d: d.loc[d.n_systems_flagging >= 2, "units"].sum() / d["units"].sum()),
    }).round(2)
    return t


wt = area_rates("ward", "ward_name").sort_values("pct_units_flagged_2plus", ascending=False)
wt.to_csv(TAB / "q3_wards.csv")
q3["wards"] = wt.reset_index().to_dict("records")

nt = area_rates("neighbourhood_id", "neighbourhood")
prof = pd.read_excel(RAW / "nbhd_profiles_2021.xlsx", sheet_name=0, header=None, index_col=0)
prof.index = prof.index.astype(str).str.strip()
nums = prof.loc["Neighbourhood Number"].astype(int)
renter = prof.loc["Renter"].iloc[0] if isinstance(prof.loc["Renter"], pd.DataFrame) else prof.loc["Renter"]
tenure = prof.loc["Total - Private households by tenure - 25% sample data"]
inc = prof.loc["Median total income of household in 2020 ($)"]
lim = prof.loc["Prevalence of low income based on the Low-income measure, after tax (LIM-AT) (%)"]
inc = inc.iloc[0] if isinstance(inc, pd.DataFrame) else inc
lim = lim.iloc[0] if isinstance(lim, pd.DataFrame) else lim
demo = pd.DataFrame({"renter_pct": 100 * renter.astype(float) / tenure.astype(float),
                     "median_hh_income": inc.astype(float), "low_income_pct": lim.astype(float)})
demo.index = nums.values
nt = nt.join(demo, how="left")
nt.to_csv(TAB / "q3_neighbourhoods.csv")
big = nt[nt["units"] >= 1000]
corr = {}
for y in ["mean_score_unit_weighted", "fire_violations_per_1000_units", "health_cases_per_1000_units",
          "pct_units_flagged_2plus"]:
    corr[y] = {x: round(ss.spearmanr(big[x], big[y], nan_policy="omit")[0], 2)
               for x in ["renter_pct", "median_hh_income", "low_income_pct"]}
q3["neighbourhood_spearman"] = corr
q3["neighbourhoods_used"] = int(len(big))
q3["top_neighbourhoods_flagged_2plus"] = big.sort_values("pct_units_flagged_2plus", ascending=False).head(10)[
    ["name", "buildings", "units", "pct_units_flagged_2plus", "mean_score_unit_weighted",
     "fire_violations_per_1000_units", "health_cases_per_1000_units", "median_hh_income"]].reset_index().to_dict("records")
R["q3"] = q3

# --------------------------------------------------------------------------
# Q4. What predicts problems?
# --------------------------------------------------------------------------
q4 = {}
d = e.copy()
d["age_band"] = pd.cut(d["year_built"], [0, 1959, 1969, 1979, 1999, 2100],
                       labels=["pre1960", "1960s", "1970s", "1980_99", "2000plus"]).cat.add_categories("unknown").fillna("unknown")
d["log_units"] = np.log(d["units"])
d["ptype"] = d["property_type"].str.replace(" ", "_")
d["any_fire_insp"] = d["fire_inspections_since2023"] > 0
q4_models = {}
ols = smf.ols("score ~ C(age_band, Treatment('1970s')) + log_units + C(ptype, Treatment('PRIVATE'))", d).fit(cov_type="HC1")
nb = smf.glm("fire_violations_since2023 ~ C(age_band, Treatment('1970s')) + log_units + C(ptype, Treatment('PRIVATE'))",
             d, family=sm.families.NegativeBinomial(alpha=1.0)).fit()
lg = smf.logit("flag_health ~ C(age_band, Treatment('1970s')) + log_units + C(ptype, Treatment('PRIVATE'))",
               d.assign(flag_health=d.flag_health.astype(int))).fit(disp=0)
# does the RentSafeTO score predict fire/health once size, age and type are held constant?
nb2 = smf.glm("fire_violations_since2023 ~ score + C(age_band) + log_units + C(ptype)", d,
              family=sm.families.NegativeBinomial(alpha=1.0)).fit()
lg2 = smf.logit("flag_health ~ score + C(age_band) + log_units + C(ptype)",
                d.assign(flag_health=d.flag_health.astype(int))).fit(disp=0)


def tidy(m, exp_=False):
    t = pd.DataFrame({"coef": m.params, "ci_low": m.conf_int()[0], "ci_high": m.conf_int()[1], "p": m.pvalues})
    if exp_:
        t[["coef", "ci_low", "ci_high"]] = np.exp(t[["coef", "ci_low", "ci_high"]])
    return t.round(4)


for name, mdl, ex in [("score_ols", ols, False), ("fire_violations_negbin_IRR", nb, True),
                      ("health_any_logit_OR", lg, True), ("fire_given_score_IRR", nb2, True),
                      ("health_given_score_OR", lg2, True)]:
    t = tidy(mdl, ex)
    t.to_csv(TAB / f"q4_{name}.csv")
    q4_models[name] = t.to_dict("index")
q4["models"] = q4_models
q4["score_10pt_lower_fire_IRR"] = round(float(np.exp(-10 * nb2.params["score"])), 2)
q4["score_10pt_lower_health_OR"] = round(float(np.exp(-10 * lg2.params["score"])), 2)
q4["by_type"] = e.groupby("property_type").apply(lambda x: pd.Series({
    "buildings": len(x), "units": int(x.units.sum()),
    "mean_score": round(np.average(x.score, weights=x.units), 1),
    "fire_violations_per_1000_units": round(1000 * x.fire_violations_since2023.sum() / x.units.sum(), 1),
    "health_cases_per_1000_units": round(1000 * x.health_cases.sum() / x.units.sum(), 2),
    "pct_with_fire_inspection_since2023": pct((x.fire_inspections_since2023 > 0).mean())})).to_dict("index")
d2 = d.groupby("age_band", observed=True)
q4["by_age"] = pd.DataFrame({"buildings": d2.size(), "mean_score": d2["score"].mean().round(1),
                             "fire_violations_per_1000_units": (1000 * d2.fire_violations_since2023.sum() / d2.units.sum()).round(1),
                             "health_cases_per_1000_units": (1000 * d2.health_cases.sum() / d2.units.sum()).round(2)}).to_dict("index")
# Management companies: 15+ buildings, rates per 1,000 units, raw counts shown alongside.
mc = e[e.management_company.notna()].groupby("management_company")
mt = pd.DataFrame({
    "buildings": mc.size(), "units": mc["units"].sum(),
    "mean_score_unit_weighted": mc.apply(lambda x: np.average(x.score, weights=x.units)),
    "low_score_buildings": mc["flag_rentsafe"].sum(),
    "fire_violations": mc["fire_violations_since2023"].sum(),
    "fire_violations_per_1000_units": 1000 * mc["fire_violations_since2023"].sum() / mc["units"].sum(),
    "health_cases": mc["health_cases"].sum(),
    "health_cases_per_1000_units": 1000 * mc["health_cases"].sum() / mc["units"].sum(),
}).round(1)
mt = mt[mt.buildings >= 15].sort_values("mean_score_unit_weighted")
mt.to_csv(TAB / "q4_management_companies_15plus.csv")
q4["management_companies_15plus"] = mt.reset_index().to_dict("records")
q4["mgmt_reported_pct"] = pct(e.management_company.notna().mean())
R["q4"] = q4

# --------------------------------------------------------------------------
# Q5. Pests across systems
# --------------------------------------------------------------------------
q5 = {}
e["bedbug_case"] = e["health_bedbug"] > 0
for col in ["common_area_pests", "pest_control_log"]:
    g = e.groupby(e[col].fillna(-1).astype(int))
    q5[col] = pd.DataFrame({"buildings": g.size(), "with_bedbug_case": g["bedbug_case"].sum(),
                            "pct_with_bedbug_case": (100 * g["bedbug_case"].mean()).round(2)}).to_dict("index")
bb = e[e.bedbug_case]
q5["bedbug_buildings"] = int(len(bb))
q5["bedbug_buildings_common_area_pests_top_score_pct"] = pct((bb.common_area_pests == 3).mean())
q5["bedbug_buildings_pest_log_top_score_pct"] = pct((bb.pest_control_log == 3).mean())
q5["all_buildings_common_area_pests_top_score_pct"] = pct((e.common_area_pests == 3).mean())
t = pd.crosstab(e.common_area_pests < 3, e.bedbug_case)
q5["pest_issue_vs_bedbug_odds_ratio"] = round(ss.fisher_exact(t.values)[0], 2)
q5["pest_issue_vs_bedbug_p"] = float(f"{ss.fisher_exact(t.values)[1]:.2g}")
R["q5"] = q5

# --------------------------------------------------------------------------
# Q6. How long do fire fixes take?
# --------------------------------------------------------------------------
q6 = {}
fw = fi[fi.in_window & (fi.n_violations > 0)].copy()
fw["rentsafe"] = fw.RSN.notna()
fw["year"] = fw["open"].dt.year
for k, sub in [("all_with_violations", fw), ("rentsafe_buildings", fw[fw.rentsafe]),
               ("other_buildings", fw[~fw.rentsafe])]:
    q6[k] = {"inspections": int(len(sub)), "median_days": round(float(sub.days_to_close.median()), 0),
             "p75_days": round(float(sub.days_to_close.quantile(.75)), 0),
             "p90_days": round(float(sub.days_to_close.quantile(.9)), 0),
             "pct_over_180_days": pct((sub.days_to_close > 180).mean()),
             "pct_enforcement": pct(sub.enforcement.mean())}
fa = fi[fi.n_violations > 0].copy()
fa["year"] = fa["open"].dt.year
yr = fa.groupby("year").agg(inspections=("n_violations", "size"), median_days=("days_to_close", "median"),
                            p90_days=("days_to_close", lambda s: s.quantile(.9)),
                            pct_enforcement=("enforcement", lambda s: 100 * s.mean())).round(1)
yr.to_csv(TAB / "q6_fire_by_year.csv")
q6["by_open_year"] = yr.to_dict("index")
fr = fw[fw.rentsafe].merge(e[["score"]], left_on="RSN", right_index=True)
fr["band"] = pd.cut(fr.score, [0, 75, 80, 85, 90, 95, 100], labels=["≤75", "76–80", "81–85", "86–90", "91–95", "96–100"])
q6["by_score_band"] = fr.groupby("band", observed=True).agg(
    inspections=("score", "size"), median_days=("days_to_close", "median"),
    pct_over_180_days=("days_to_close", lambda s: 100 * (s > 180).mean()),
    pct_enforcement=("enforcement", lambda s: 100 * s.mean())).round(1).to_dict("index")
fv = pd.read_csv(RAW / "fire_inspections.csv", usecols=["InspectionThread", "VIOLATION_DESCRIPTION", "INSPECTIONS_OPENDATE"])
fv = fv[fv.VIOLATION_DESCRIPTION.notna() & (fv.INSPECTIONS_OPENDATE >= FIRE_WINDOW_START)]
fv["code"] = fv.VIOLATION_DESCRIPTION.str.replace(r"^[\d\.\(\)/ ]+", "", regex=True).str.strip()
q6["top_violation_types_since2023"] = fv["code"].value_counts().head(10).to_dict()
q6["fire_closed_only_note"] = "Open cases are excluded from the published data, so recent years under-count long cases."
R["q6"] = q6

# --------------------------------------------------------------------------
# Condos and other highrises (outside RentSafeTO)
# --------------------------------------------------------------------------
c = {}
hr = fi[fi.in_window & (fi.property_type == "High Rise")]
c["highrise_geoids_inspected_since2023"] = int(hr.geoid.nunique())
c["highrise_geoids_not_rentsafe"] = int(hr[hr.RSN.isna()].geoid.nunique())
c["highrise_violations_not_rentsafe_pct"] = pct(hr[hr.RSN.isna()].n_violations.sum() / hr.n_violations.sum())
hcase = hl.drop_duplicates("case_id")
c["health_cases_total"] = int(len(hcase))
c["health_cases_outside_rentsafe"] = int(hcase.RSN.isna().sum())
c["health_cases_outside_rentsafe_pct"] = pct(hcase.RSN.isna().mean())
c["hazard_mix"] = (pd.crosstab(hl.hazard, hl.RSN.notna(), normalize="columns") * 100).round(1) \
    .rename(columns={True: "rentsafe", False: "outside_rentsafe"}).to_dict()
c["health_quarterly"] = hcase.groupby(hcase.date.dt.to_period("Q").astype(str)).size().to_dict()
c["health_investigation_types"] = hl.drop_duplicates("case_id").investigation_type.value_counts().to_dict()
c["health_status"] = hl.drop_duplicates("case_id").status_desc.value_counts().to_dict()
R["condos_other"] = c

# --------------------------------------------------------------------------
# Robustness: alternative thresholds, and excluding shared sites
# --------------------------------------------------------------------------
rob = []
for lo_q in [0.05, 0.10, 0.20]:
    for hi_q in [0.80, 0.90, 0.95]:
        x = e.copy()
        fr_ = x.score <= x.score.quantile(lo_q)
        ff_ = (x.fire_violations_since2023 >= x.fire_violations_since2023.quantile(hi_q)) | (x.fire_enforcement_since2023 > 0)
        o1 = ss.fisher_exact(pd.crosstab(fr_, ff_).values)[0]
        o2 = ss.fisher_exact(pd.crosstab(fr_, x.flag_health).values)[0]
        rob.append({"low_score_quantile": lo_q, "fire_quantile": hi_q, "OR_rentsafe_fire": round(o1, 2),
                    "OR_rentsafe_health": round(o2, 2)})
x = e[e.site_n_buildings == 1]
rob_sites = {"buildings": int(len(x)),
             "OR_rentsafe_fire": round(ss.fisher_exact(pd.crosstab(x.flag_rentsafe, x.flag_fire).values)[0], 2),
             "OR_rentsafe_health": round(ss.fisher_exact(pd.crosstab(x.flag_rentsafe, x.flag_health).values)[0], 2)}
# Size control: big buildings get more of everything. Pairwise agreement
# re-estimated with log(units) held constant.
xs = e.assign(lu=np.log(e.units), fr=e.flag_rentsafe.astype(int), ff=e.flag_fire.astype(int),
              fh=e.flag_health.astype(int))
size_ctrl = {}
for y, x_ in [("ff", "fr"), ("fh", "fr"), ("fh", "ff")]:
    mm = smf.logit(f"{y} ~ {x_} + lu", xs).fit(disp=0)
    ci = np.exp(mm.conf_int().loc[x_])
    size_ctrl[f"{y}~{x_}"] = {"OR": round(float(np.exp(mm.params[x_])), 2), "ci": [round(ci[0], 2), round(ci[1], 2)],
                              "p": float(f"{mm.pvalues[x_]:.2g}")}
R["robustness"] = {"thresholds": rob, "excluding_shared_sites": rob_sites, "size_controlled_pairwise": size_ctrl}
pd.DataFrame(rob).to_csv(TAB / "robustness_thresholds.csv", index=False)

# 500 Dawes Rd sanity check
dw = b[b.address.str.contains("500 DAWES")].iloc[0]
R["dawes"] = {k: (v.item() if hasattr(v, "item") else v) for k, v in dw[[
    "address", "units", "score", "previous_score", "fire_inspections_since2023", "fire_violations_since2023",
    "fire_enforcement_since2023", "health_cases", "health_hazard_types", "n_systems_flagging"]].items()}
R["dawes"]["score_percentile"] = pct((e.score < dw.score).mean())
R["three_system_buildings"] = e[e.n_systems_flagging == 3][["address", "ward_name", "units", "score",
                                                            "fire_violations_since2023", "fire_enforcement_since2023",
                                                            "health_cases", "health_hazard_types"]].reset_index().to_dict("records")

(OUT / "results.json").write_text(json.dumps(R, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
print(json.dumps({k: R[k] for k in ["q1", "q2", "q5", "robustness", "dawes"]}, indent=1, default=str)[:9000])
