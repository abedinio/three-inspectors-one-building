"""Download every source dataset from Toronto's Open Data portal (CKAN API).

Run:  python src/01_download.py
"""
import json
import urllib.parse
import urllib.request

from common import RAW

API = "https://ckan0.cf.opendata.inter.prod-toronto.ca/api/3/action/package_show?id="

# (package id, resource name, local file name)
SOURCES = [
    ("residential-fire-inspection-results", "inspection-results - 4326.csv", "fire_inspections.csv"),
    ("apartment-building-evaluation", "Apartment Building Evaluations 2023 - current.csv", "rentsafe_eval.csv"),
    ("apartment-building-registration", "Apartment Building Registration Data.csv", "rentsafe_reg.csv"),
    ("residential-health-hazards", "Residential Health Inspections - 4326.csv", "health_inspections.csv"),
    ("residential-health-hazards", "Residential Health Hazard Orders.csv", "health_orders.csv"),
    ("address-points-municipal-toronto-one-address-repository", "Address Points - 4326.csv", "address_points.csv"),
    ("city-wards", "City Wards Data - 4326.geojson", "wards.geojson"),
    ("neighbourhoods", "Neighbourhoods - 4326.geojson", "neighbourhoods.geojson"),
    ("neighbourhood-profiles", "neighbourhood-profiles-2021-158-model", "nbhd_profiles_2021.xlsx"),
]


def main():
    log = {}
    for pkg, res_name, fname in SOURCES:
        with urllib.request.urlopen(API + urllib.parse.quote(pkg)) as r:
            meta = json.load(r)["result"]
        res = next(x for x in meta["resources"] if x["name"] == res_name)
        dest = RAW / fname
        print(f"-> {fname}  ({pkg})")
        urllib.request.urlretrieve(res["url"], dest)
        log[fname] = {"package": pkg, "resource": res_name, "url": res["url"],
                      "last_refreshed": meta.get("last_refreshed"), "bytes": dest.stat().st_size}
    (RAW / "download_log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
