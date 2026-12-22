"""
Builds the interactive results page as one self-contained HTML file.

    PYTHONPATH=. uv run python scripts/export_site_data.py [--data-only | --page-only]

Reads the analysis results through the same functions as
scripts/plot_presentation_figures.py, so the page and the presentation cannot
disagree, and writes them into site/template.html:

    site/data.json              - the numbers on the page (git-ignored)
    site/brussels-cycling.html  - the page itself (git-ignored)

Both hold results derived from Strava Metro and are not to be committed or
published before Strava has reviewed them. Only one yearly figure per street
and monthly indices per counter are exported: no segment ids, segment counts
or daily Strava values. `--data-only` skips filling the template; `--page-only`
refills it from the existing data.json, for when only the design changed.
"""
import base64
import json
import os
import pickle
import re
import subprocess
import sys
from datetime import date

import pandas as pd
from shapely.geometry import Point

import plot_presentation_figures as results
from src.geospatial_utilities import top30_strokes_iterative
from src.loading_datasets import loading_bike_counters, loading_brussels_shape

DATA_PATH = results.DATA_PATH
SITE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "site")
MIN_DAYS_PER_MONTH = 8
FORBIDDEN = re.compile(r"edge_?uid|osm_?id|strava_trips", re.I)


def ints(coords, origin):
    """Flat list of whole metres from the basemap origin, without repeated points."""
    out = []
    for x, y in coords:
        p = [round(x - origin[0]), round(y - origin[1])]
        if out[-2:] != p:
            out += p
    return out


def rings(geom, origin, tol):
    geom = geom.simplify(tol)
    return [ints(p.exterior.coords, origin) for p in getattr(geom, "geoms", [geom])]


def lines(geom, origin, tol):
    geom = geom.simplify(tol)
    return [ints(p.coords, origin) for p in getattr(geom, "geoms", [geom])]


def tidy_road(name):
    """'Quai des Charbonnages 8 - 1080 Molenbeek-Saint-Jean' -> 'Quai des Charbonnages 8'."""
    return re.split(r"\s+-\s+\d{4}\b", str(name))[0].strip()


def load_street_labels(strokes):
    with open(f"{SITE}/streets.json", encoding="utf-8") as f:
        labels = {int(k): v for k, v in json.load(f)["streets"].items()}
    problems = []
    for idx, row in strokes.iterrows():
        label = labels.get(idx)
        if label is None or not label.get("name_fr") or label.get("type") not in ("missing", "independent"):
            problems.append(f"street {idx} has no name or type")
        elif abs(label["length_m"] - row.geometry.length) > 0.05 * row.geometry.length:
            problems.append(f"street {idx} is {row.geometry.length:.0f} m, the label was written for {label['length_m']} m")
    if problems:
        sys.exit("site/streets.json does not match the analysis:\n  " + "\n  ".join(problems))
    return labels


def build_streets(strokes, edges, municipalities, origin):
    labels = load_street_labels(strokes)
    days = results.predict_stroke_daily_volumes(edges)
    estimate = days.groupby("stroke_index")["predicted"].mean()
    n_days = days["date"].nunique()
    out = []
    for idx, row in strokes.iterrows():
        inside = municipalities.intersection(row.geometry).length
        main = municipalities.loc[inside[inside > 0.25 * row.geometry.length].sort_values(ascending=False).index]
        label = labels[idx]
        out.append({
            "id": int(idx), "fr": label["name_fr"], "nl": label["name_nl"], "section": label["section"],
            "type": label["type"], "check": label.get("check"), "m": round(row.geometry.length),
            "mun": main["NAME_FRE"].tolist(),
            "strava": round(row["median_total_strava_trips"] / n_days), "est": round(estimate[idx]),
            "line": ints(row.geometry.simplify(2).coords, origin),
        })
    return sorted(out, key=lambda s: -s["est"]), days


def build_counters(origin):
    meta = pd.read_csv(f"{DATA_PATH}/bike_counters/raw/_counters_metadata.csv").set_index("device_name")
    points = loading_bike_counters().set_index("device_name").geometry
    daily = pd.read_csv(f"{DATA_PATH}/total_merged_dataset.csv", parse_dates=["date"],
                        usecols=["date", "identifier_counter", "counter_trips", "strava_trips"])
    with open(f"{DATA_PATH}/bike_counters/counter_years_to_exclude.pkl", "rb") as f:
        for counter, years in pickle.load(f).items():
            daily = daily[~((daily["identifier_counter"] == counter) & daily["date"].dt.year.isin(years))]
    mean_2024 = results.counter_daily_volumes().groupby("identifier_counter")["counter_trips"].mean()

    months = pd.period_range("2019-01", daily["date"].max().to_period("M"), freq="M")
    out = []
    for device, group in daily.groupby("identifier_counter"):
        monthly = group.groupby(group["date"].dt.to_period("M"))[["counter_trips", "strava_trips"]].agg(["mean", "count"])
        monthly = monthly[monthly[("counter_trips", "count")] >= MIN_DAYS_PER_MONTH]
        index = {}
        for col, key in (("counter_trips", "c"), ("strava_trips", "s")):
            series = monthly[(col, "mean")]
            series = (100 * series / series.mean()).reindex(months)
            index[key] = [None if pd.isna(v) else round(v) for v in series]
        out.append({
            "id": device, "fr": tidy_road(meta.loc[device, "road_fr"]), "nl": tidy_road(meta.loc[device, "road_nl"]),
            "xy": ints([points[device].coords[0]], origin), "day": round(mean_2024[device]),
            "r": round(group["counter_trips"].corr(group["strava_trips"]), 2), **index,
        })
    return sorted(out, key=lambda c: -c["day"]), [str(months[0]), str(months[-1])]


def check(data, region, origin):
    assert len(data["streets"]) == 30 and len(data["counters"]) == 18
    zone = region.geometry.iloc[0].buffer(50)
    for street in data["streets"]:
        assert street["est"] > street["strava"] > 0, street["id"]
        assert all(zone.contains(Point(x + origin[0], y + origin[1]))
                   for x, y in zip(street["line"][::2], street["line"][1::2])), street["id"]
    for counter in data["counters"]:
        assert zone.contains(Point(counter["xy"][0] + origin[0], counter["xy"][1] + origin[1])), counter["id"]
    leak = FORBIDDEN.search(json.dumps(data))
    assert leak is None, f"segment-level field in the export: {leak}"


def git_commit():
    run = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=SITE)
    return run.stdout.strip() or None


def fill_template(data, basemap):
    with open(f"{SITE}/template.html", encoding="utf-8") as f:
        html = f.read()

    def font(match):
        with open(f"{SITE}/fonts/{match[1]}", "rb") as f:
            return f"url(data:font/woff2;base64,{base64.b64encode(f.read()).decode()})"

    html = re.sub(r"url\(fonts/([\w.-]+)\)", font, html)
    for key, value in (("DATA", data), ("BASEMAP", basemap)):
        slot = f"/*{key}*/null"
        assert html.count(slot) == 1, f"template needs exactly one {slot}"
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
        html = html.replace(slot, text)
    out = f"{SITE}/brussels-cycling.html"
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"{out} ({os.path.getsize(out) / 1e6:.1f} MB)")


def main():
    with open(f"{SITE}/basemap.json", encoding="utf-8") as f:
        basemap = json.load(f)
    origin = basemap["origin"]
    if "--page-only" in sys.argv:
        with open(f"{SITE}/data.json", encoding="utf-8") as f:
            return fill_template(json.load(f), basemap)

    region, municipalities = loading_brussels_shape()
    _, infra, edges_full = results.load_inputs()
    strokes, edges = top30_strokes_iterative(edges_full, n_start=500, n_step=100, length_min=250,
                                             max_iter=50, verbose=False)
    km_missing, km_independent, km_infra = results.check_against_paper(strokes, infra)
    streets, days = build_streets(strokes, edges, municipalities, origin)
    counters, months = build_counters(origin)

    data = {
        "streets": streets, "counters": counters,
        "region": rings(region.geometry.iloc[0], origin, 6),
        "municipalities": [{"fr": m.NAME_FRE, "nl": m.NAME_DUT, "rings": rings(m.geometry, origin, 6)}
                           for m in municipalities.itertuples()],
        "network": [line for geom in infra.geometry for line in lines(geom, origin, 2)],
        "meta": {
            "from": str(days["date"].min().date()), "to": str(days["date"].max().date()), "months": months,
            "km_missing": round(km_missing, 1), "km_independent": round(km_independent, 1), "km_infra": round(km_infra),
            "exported": str(date.today()), "commit": git_commit(), "model": os.path.basename(results.CHECKPOINT),
        },
    }
    check(data, region, origin)
    with open(f"{SITE}/data.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{SITE}/data.json: {len(streets)} streets, {len(counters)} counters")
    if "--data-only" not in sys.argv:
        fill_template(data, basemap)


if __name__ == "__main__":
    main()
