# Three Inspectors, One Building

**Read the article: https://abedinio.github.io/three-inspectors-one-building/**  
By Mohammad Amin Abedini

**Do Toronto's three inspection systems for apartment buildings agree about which buildings have problems, and what falls through the gaps?**

Toronto inspects highrise rental buildings through three separate systems: RentSafeTO bylaw evaluations, Fire Code inspections and Toronto Public Health hazard investigations. This project joins them building by building for the first time. It is written as an answer to Council item EX29.14, *Cracking Down on Bad Landlords* (March 2026), which asks for a public database of buildings with repeated complaints and for better coordination between divisions.

Submitted to the **Toronto Open Data Awards 2026, Open Data Analysis** category.

## Findings

1. **The systems agree on average, but rarely on the same building.** Fire Code violations per 1,000 units fall from 79 in buildings scoring 75 or lower to 45 in buildings scoring 96 or higher. At the building level, the rank correlation between score and fire violations is −0.01, and 287 of the 360 lowest-scoring buildings have no fire or health flag. With size held constant, the pairwise odds ratios run from 1.6 to 2.3.
2. **Most buildings with fire or health problems score well on RentSafeTO.** 63% of the 545 buildings flagged by Fire or Public Health score 90 or higher. Those buildings hold 57% of health investigations and 49% of fire enforcement proceedings. Evaluations cover common areas, and mould and bed bugs live in units.
3. **Flags concentrate in Toronto Centre and the tower neighbourhoods.** A quarter of Toronto Centre's RentSafeTO units are in buildings flagged by two or more systems. Across neighbourhoods, the multi-flag share rises with renter share (ρ = 0.34) and falls with median income (ρ = −0.32).
4. **Size and ownership type predict a record more than the score does.** With size and age held constant, TCHC buildings have 5.4 times the odds of a health investigation that private buildings have. They are also inspected far more often: Fire visited 96% of TCHC buildings since 2023, against 61% of private ones.
5. **The common-area pest score doesn't see bed bugs.** 95.6% of buildings with a bed bug investigation had the top pest score, against 96.5% of all buildings.
6. **Half of fire cases close within 80 days; 18% take more than six months.** 1.7% go to enforcement.
7. **Half the problem sits outside RentSafeTO.** 56% of fire-inspected highrise addresses and 47% of health investigations are at condos and other buildings that RentSafeTO does not cover.

The sanity check passes: **500 Dawes Rd**, the building behind EX29.14, is flagged by all three systems.

## Outputs

| File | What it is |
|---|---|
| `site/index.html` | The article ([live site](https://abedinio.github.io/three-inspectors-one-building/)): interactive map, building lookup, six findings, methods. Deployed to GitHub Pages by `.github/workflows/pages.yml` |
| `data/processed/buildings_joined.csv` | **The reusable table.** One row per RentSafeTO building (3,611) with latest score, fire and health counts, flags and match method |
| `data/processed/fire_inspections_clean.csv` | One row per fire inspection, linked to RSN where possible |
| `data/processed/health_cases_clean.csv` | One row per health case × hazard, linked to RSN where possible |
| `data/processed/other_highrise.csv` | Fire and health addresses outside RentSafeTO (condos and others) |
| `data/processed/rentsafe_geoid_match.csv` | How each RentSafeTO building was matched to Address Points |
| `docs/match_audit_sample.csv` | Hand check of 50 matches, with a verdict and note for each |
| `outputs/results.json`, `outputs/tables/` | Every number in the article |
| `OpenDataAwards2026_Mohammad_Amin_Abedini.ipynb` | Notebook that reproduces the analysis, with outputs |

### `buildings_joined.csv` key columns

`RSN`, `address`, `ward`, `neighbourhood`, `property_type`, `year_built`, `units`, `management_company`, `score` (latest 2023+ evaluation), `common_area_pests`, `pest_control_log`, `geoid` (Address Point ID), `match_method`, `site_id` (buildings sharing an address point), `fire_inspections_since2023`, `fire_violations_since2023`, `fire_enforcement_since2023`, `fire_median_days_to_close`, `health_cases`, `health_bedbug`, `health_mould`, `health_hazard_types`, `flag_rentsafe`, `flag_fire`, `flag_health`, `n_systems_flagging`.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd src
python 01_download.py   # all data from open.toronto.ca (CKAN API)
python 02_build.py      # clean, match, link
python 03_analysis.py   # six research questions
python 04_export.py     # web data + figures
```

## Method notes

- **Linking key.** Fire `geoid` and health `geo_id` are the Address Points `ADDRESS_POINT_ID`. About 97% of records match that column.
- **RentSafeTO matching.** Addresses are standardized (street types, `181-183` ranges, `1 A` letter suffixes) and matched to Address Points. Where a street name repeats across the former municipalities, the candidate nearest the RentSafeTO coordinate wins. The fallback is the nearest point within 30 m. The match rate is 100% (3,605 exact, 5 spatial, 1 fuzzy). A 50-record hand audit found every match correct, 44 of them to the building's own point. The audit also caught a bug in the first version (a 150 Rosemount Ave matched 6.9 km away), which was fixed before analysis.
- **Fire** rows are violations. They are grouped by `InspectionThread` so that inspections and violations are counted separately. The window starts in 2023 to match the RentSafeTO evaluation method that began that year.
- **Health.** Administrative categories (FOI requests, presentations, consultations) are dropped. All 120 records with no GEO_ID were recovered by address.
- **Flags.** Bottom 10% score (≤ 81). Top 10% fire violations (≥ 15) or any enforcement. Any health investigation. Alternative thresholds are reported in `outputs/tables/robustness_thresholds.csv`.

## Limitations

- **Complaint bias.** 93% of health investigations start with a complaint, so more records can mean more complaints rather than worse conditions.
- **Health data is new.** It runs May 2024 to May 2026, with 352 of 517 cases from 2026. 93% are still "Under Investigation", and there are only 2 hazard orders.
- **Fire data publishes closed cases only.**
- **Inspector names** in the hazard orders table are dropped at load time and never published.
- **Metadata quirk.** The hazard orders table's LATITUDE and LONGITUDE descriptions are swapped (the values are correct). One evaluation has YEAR EVALUATED = `202510`.

## Data and licence

All source data comes from the [City of Toronto Open Data Portal](https://open.toronto.ca) and contains information licensed under the Open Government Licence – Toronto. This is an independent analysis, not produced or endorsed by the City of Toronto. Inspection records are not findings of fault.
