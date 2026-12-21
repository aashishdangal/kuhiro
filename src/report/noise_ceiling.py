"""How low can MAE go? The label-noise floor for the photo evaluation set (D89).

A label is a station reading taken up to 5 km from the photo, sometimes a daily mean
standing in for an hour. Even a model that knew the true PM2.5 at the photo's place
and hour exactly would disagree with that label. This script estimates by how much,
from the station network itself:

* Take every pair of valley stations. One plays the photo site ("truth"), the other
  plays the labelling station, read the way the label was read: the same hour for a
  sub-daily label, or that station's local-day mean for a daily one.
* For each evaluation group, average |truth - label| over pairs in the same distance
  bin and season, at the same local hour, and with the label at a similar level
  (errors grow with PM2.5).
* The mean over groups is the floor, compared with each model's out-of-fold MAE.

**Upper vs lower.** A station pair difference contains two instruments' noise, and
a photo has none. If all of the disagreement were instrument noise, the floor would be
the pair MAE / sqrt(2). If all of it were real spatial difference, the floor would be
the pair MAE itself. Both are reported, as a range, never as one number.

    python -m src.report.noise_ceiling --config configs/noise_ceiling.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.geo import haversine_km
from src.models.pool import load_pool

DIST_EDGES = [0, 1, 2, 3, 5]
DIST_LABELS = ["<=1km", "1-2km", "2-3km", "3-5km"]
SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "pre_monsoon", 4: "pre_monsoon", 5: "pre_monsoon",
          6: "monsoon", 7: "monsoon", 8: "monsoon", 9: "monsoon", 10: "post_monsoon", 11: "post_monsoon"}
NPT = pd.Timedelta(hours=5, minutes=45)


def level_bin(pm: pd.Series | np.ndarray) -> np.ndarray:
    """Label-level bins on a log scale: <10, 10-20, 20-35, 35-55, 55-80, 80-120, 120-180, 180+."""
    return np.digitize(np.asarray(pm, dtype=float), [10, 20, 35, 55, 80, 120, 180])


def dist_bin(km: pd.Series) -> pd.Series:
    return pd.cut(km, DIST_EDGES, labels=DIST_LABELS, include_lowest=True).astype(str)


def station_pairs(stations: pd.DataFrame, max_km: float) -> pd.DataFrame:
    """Every ordered pair (site, labeller) closer than `max_km`, with its distance."""
    s = stations[["station_id", "latitude", "longitude"]].to_numpy()
    rows = []
    for i in range(len(s)):
        for j in range(len(s)):
            if i == j:
                continue
            km = haversine_km(float(s[i][1]), float(s[i][2]), float(s[j][1]), float(s[j][2]))
            if km <= max_km:
                rows.append((str(s[i][0]), str(s[j][0]), km))
    return pd.DataFrame(rows, columns=["site", "labeller", "km"])


def hourly_with_daily(hourly: pd.DataFrame, min_hours: int) -> pd.DataFrame:
    """Hourly readings plus the station's local-day mean, on days with enough hours."""
    h = hourly.copy()
    h["local"] = pd.to_datetime(h.hour_utc, utc=True).dt.tz_localize(None) + NPT
    h["date"] = h.local.dt.date
    day = h.groupby(["station_id", "date"]).pm25.agg(["mean", "count"]).reset_index()
    day = day[day["count"] >= min_hours].rename(columns={"mean": "day_mean"})[["station_id", "date", "day_mean"]]
    return h.merge(day, on=["station_id", "date"], how="left")


def pair_errors(h: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """|site hour - labeller hour| and |site hour - labeller day mean| for every paired hour."""
    site = h[["station_id", "hour_utc", "local", "pm25"]].rename(columns={"station_id": "site", "pm25": "truth"})
    lab = h[["station_id", "hour_utc", "pm25", "day_mean"]].rename(columns={"station_id": "labeller", "pm25": "label_hourly",
                                                                            "day_mean": "label_daily"})
    out = site.merge(pairs, on="site").merge(lab, on=["labeller", "hour_utc"])
    out["dist_bin"] = dist_bin(out.km)
    out["season"] = out.local.dt.month.map(SEASON)
    out["hour"] = out.local.dt.hour
    long = []
    for res, col in (("sub_daily", "label_hourly"), ("daily", "label_daily")):
        part = out.dropna(subset=[col])
        long.append(pd.DataFrame({"resolution": res, "dist_bin": part.dist_bin.to_numpy(), "season": part.season.to_numpy(),
                                  "hour": part.hour.to_numpy(), "level": level_bin(part[col]),
                                  "abs_err": (part.truth - part[col]).abs().to_numpy()}))
    return pd.concat(long, ignore_index=True)


def lookup(errors: pd.DataFrame, min_n: int) -> list[tuple[list[str], pd.DataFrame]]:
    """Mean |error| tables from most to least specific; a group uses the first with >= min_n pairs."""
    keys = [["resolution", "dist_bin", "season", "hour", "level"],
            ["resolution", "dist_bin", "season", "level"],
            ["resolution", "dist_bin", "level"]]
    out = []
    for k in keys:
        t = errors.groupby(k).abs_err.agg(["mean", "count"]).reset_index()
        out.append((k, t[t["count"] >= min_n]))
    return out


def expected_error(groups: pd.DataFrame, tables: list[tuple[list[str], pd.DataFrame]]) -> pd.DataFrame:
    g = groups.copy()
    g["floor"], g["floor_basis"] = np.nan, ""
    for depth, (k, t) in enumerate(tables):
        todo = g.floor.isna()
        if not todo.any():
            break
        m = g.loc[todo, k].merge(t, on=k, how="left")
        g.loc[todo, "floor"] = m["mean"].to_numpy()
        g.loc[todo & g.floor.notna(), "floor_basis"] = "+".join(k[1:])
    return g


def group_meta(root: Path) -> pd.DataFrame:
    """Label distance and resolution per (source, group)."""
    c = pd.read_csv(root / "processed/coverage_candidates.csv", dtype=str)
    m = c.groupby("label_group").agg(km=("nearest_km", lambda s: pd.to_numeric(s, errors="coerce").median()),
                                    res=("label_resolution", "first")).reset_index()
    m = m.rename(columns={"label_group": "group"}).assign(source="mapillary")
    lab = pd.read_csv(root / "processed/labels.csv", dtype=str)
    lab = lab[lab.pm25_ugm3.notna()]
    l = lab.groupby(["dataset", "label_group"]).agg(
        km=("station_distance_km", lambda s: pd.to_numeric(s, errors="coerce").median()),
        res=("label_resolution", "first")).reset_index()
    l = l.rename(columns={"dataset": "source", "label_group": "group"})
    return pd.concat([m, l], ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    cfg = yaml.safe_load(ap.parse_args().config.read_text())

    root = Path(cfg.get("data_root", "data"))
    stations = pd.read_csv(root / "interim/stations.csv", dtype={"station_id": str})
    excluded = set(map(str, cfg.get("excluded_stations", [])))
    st = stations[(stations.region == cfg["region"]) & ~stations.station_id.isin(excluded)]
    hourly = pd.read_csv(root / "interim/aq_hourly.csv", dtype={"station_id": str})
    hourly = hourly[hourly.station_id.isin(st.station_id) & (hourly.pm25 > 0)]
    h = hourly_with_daily(hourly, cfg["min_hours_for_day_mean"])
    pairs = station_pairs(st, max(DIST_EDGES))
    errors = pair_errors(h, pairs)
    tables = lookup(errors, cfg["min_pairs"])

    oof = pd.read_csv(cfg["oof"], dtype={"group": str})
    meta = group_meta(root)
    g = oof.merge(meta, on=["source", "group"], how="left")
    news = g.source == "news"
    g.loc[news, "km"] = cfg["news_assumed_km"]
    g.loc[news, "res"] = "daily"
    g["resolution"] = np.where(g.res.isin(["daily"]), "daily", "sub_daily")
    g["dist_bin"] = dist_bin(g.km.clip(upper=5))
    g["season"] = pd.to_datetime(g.day).dt.month.map(SEASON)
    pool = load_pool(root)
    hours = pool.groupby(["source", "group"]).local.first().dt.hour.rename("hour").reset_index()
    g = g.merge(hours, on=["source", "group"], how="left")
    g.loc[news, "hour"] = np.nan                       # news labels have a date only
    g["level"] = level_bin(g.pm25)
    g = expected_error(g, tables)

    models = cfg["models"]
    def summary(d: pd.DataFrame) -> dict:
        out = {"n_groups": int(len(d)), "floor_upper": round(float(d.floor.mean()), 2),
               "floor_lower": round(float(d.floor.mean() / np.sqrt(2)), 2)}
        for m in models:
            out[m] = round(float((d[m] - d.pm25).abs().mean()), 2)
        return out

    res = {"all": summary(g)}
    res["by_tier"] = {t: summary(d) for t, d in g.groupby("tier")}
    res["by_source"] = {s: summary(d) for s, d in g.groupby("source")}
    res["by_resolution"] = {s: summary(d) for s, d in g.groupby("resolution")}
    res["by_dist_bin"] = {s: summary(d) for s, d in g.groupby("dist_bin")}
    res["by_season"] = {s: summary(d) for s, d in g.groupby("season")}
    res["unmatched_groups"] = int(g.floor.isna().sum())
    res["floor_basis"] = g.floor_basis.value_counts().to_dict()
    pair_table = errors.groupby(["resolution", "dist_bin"]).abs_err.agg(["mean", "median", "count"]).round(2)
    res["pair_mae_by_distance"] = {f"{a}|{b}": r.to_dict() for (a, b), r in pair_table.iterrows()}
    res["n_stations"], res["n_pairs"] = int(len(st)), int(len(pairs))
    res["n_station_pairs_by_bin"] = pairs.assign(b=dist_bin(pairs.km)).b.value_counts().div(2).astype(int).to_dict()

    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "noise_ceiling.json").write_text(json.dumps(res, indent=2, default=str))
    g.to_csv(out / "group_floor.csv", index=False)

    print(f"stations {res['n_stations']}  ordered pairs <=5 km {res['n_pairs']}  per bin {res['n_station_pairs_by_bin']}")
    print("\npair |error| by distance (ug/m3):")
    print(pair_table.to_string())
    print(f"\nunmatched groups: {res['unmatched_groups']}   basis: {res['floor_basis']}")
    head = f"{'subset':26s} {'n':>4s} {'floor (lo-up)':>14s} " + " ".join(f"{m[:14]:>14s}" for m in models)
    print("\n" + head)
    def row(name, s):
        print(f"{name:26s} {s['n_groups']:4d} {s['floor_lower']:6.1f}-{s['floor_upper']:<6.1f} " +
              " ".join(f"{s[m]:14.2f}" for m in models))
    row("ALL", res["all"])
    for k in ("by_tier", "by_resolution", "by_source", "by_dist_bin", "by_season"):
        for name, s in res[k].items():
            row(f"{k[3:]}={name}", s)


if __name__ == "__main__":
    main()
