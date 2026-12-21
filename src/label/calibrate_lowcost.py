"""Fit a correction from low-cost PM2.5 sensors to official monitors (D112).

D111 found the AirGradient (GD Labs) low-cost sensors reading ~1.4x the official monitors within
3 km, with no general humidity dependence. The user chose to KEEP the labels and add a corrected
column, calibrated against ALL official monitors together. This module fits that correction once
and writes it to a small JSON file; src.label.match_all reads the file and adds `pm25_ugm3_cal`.

Method:
  * Pairs: every low-cost station within `max_km` of an official monitor (AirNow on OpenAQ, DoENV
    hourly), same UTC hour, both above `min_pm25`, inside the Kathmandu Valley box (the terai pairs
    sit under a different aerosol and humidity regime and are reported, not fitted).
  * Model: official = k * low^b, i.e. log(official) = log k + b log(low).
  * Fit: orthogonal (total least squares) regression in log space. Both instruments are noisy, so an
    ordinary least-squares fit of official on low would flatten the slope (regression dilution).
  * Weights: every official reference monitor carries EQUAL total weight, then every pair equal weight
    within its reference, so the Embassy's 26k hours cannot decide the answer alone.
  * A reference needs `min_reference_hours` paired hours to be fitted: with equal weighting, a monitor
    with a few hundred hours from one odd pair would otherwise get the Embassy's say (Kirtipur, D112).
  * Reported, not hidden: the fit per reference monitor and per year, so its stability can be judged.

The calibration uses station data only, never a photo label. It is two global numbers, so its use
across cross-validation folds is not a meaningful leak; that is stated, not assumed (D112).

Run:  python -m src.label.calibrate_lowcost --config configs/calibrate_lowcost.yaml
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.label.station_hours import km, load_readings, load_stations


def tls_loglog(low: np.ndarray, off: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Weighted orthogonal regression of log(off) on log(low). Returns (k, b)."""
    x, y = np.log(low), np.log(off)
    w = w / w.sum()
    mx, my = (w * x).sum(), (w * y).sum()
    cov = np.cov(np.vstack([x - mx, y - my]), aweights=w, bias=True)
    vals, vecs = np.linalg.eigh(cov)
    vx, vy = vecs[:, np.argmax(vals)]
    b = vy / vx
    return float(np.exp(my - b * mx)), float(b)


def apply(pm25: float, k: float, b: float) -> float:
    return k * pm25 ** b


def build_pairs(cfg: dict) -> pd.DataFrame:
    """Same-hour low-cost/official pairs within max_km, with the labeller's exclusions (D113 fix)."""
    stations = load_stations()
    readings = load_readings()
    readings = readings[readings.pm25 > cfg["min_pm25"]]
    by = {k: g.set_index("hour").pm25 for k, g in readings.groupby("station_id")}
    official, low = stations[stations.station_type == "official"], stations[stations.station_type == "lowcost"]
    w, s, e, n = cfg["kathmandu_valley_bbox"]
    out = []
    for _, L in low.iterrows():
        for _, O in official.iterrows():
            d = km(L.latitude, L.longitude, O.latitude, O.longitude)
            if d > cfg["max_km"] or L.station_id not in by or O.station_id not in by:
                continue
            m = pd.concat([by[L.station_id].rename("low"), by[O.station_id].rename("off")], axis=1, join="inner")
            if len(m) < cfg["min_pair_hours"]:
                continue
            valley = (w <= L.longitude <= e) and (s <= L.latitude <= n)
            m = m.reset_index().rename(columns={"hour": "hour_utc"})
            m["hour_utc"] = m.hour_utc.dt.strftime("%Y-%m-%dT%H:00:00Z")
            out.append(m.assign(low_id=L.station_id, ref=O.station_id, km=round(d, 2), valley=valley))
    return pd.concat(out, ignore_index=True)


def equal_reference_weights(p: pd.DataFrame) -> np.ndarray:
    return (1.0 / p.groupby("ref").ref.transform("size")).to_numpy()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("configs/calibrate_lowcost.yaml"))
    cfg = yaml.safe_load(ap.parse_args().config.read_text(encoding="utf-8"))
    p = build_pairs(cfg)
    v = p[p.valley].copy()
    hours = v.groupby("ref").size()
    thin = sorted(hours[hours < cfg["min_reference_hours"]].index)
    if thin:
        print(f"  references with < {cfg['min_reference_hours']} paired hours, reported but not fitted: "
              + ", ".join(f"{r} ({hours[r]} h)" for r in thin))
    v = v[~v.ref.isin(thin)].copy()
    k, b = tls_loglog(v.low.to_numpy(), v.off.to_numpy(), equal_reference_weights(v))
    per_ref = {r: dict(zip(("k", "b"), tls_loglog(g.low.to_numpy(), g.off.to_numpy(), np.ones(len(g)))),
                       hours=len(g), median_ratio_low_over_off=round(float((g.low / g.off).median()), 3))
               for r, g in v.groupby("ref")}
    v["year"] = v.hour_utc.str[:4]
    per_year = {y: dict(zip(("k", "b"), tls_loglog(g.low.to_numpy(), g.off.to_numpy(), equal_reference_weights(g))),
                        hours=len(g)) for y, g in v.groupby("year") if len(g) >= 500}
    resid = np.log(v.off) - np.log(apply(v.low, k, b))
    result = {
        "model": "official = k * lowcost ** b  (orthogonal regression in log space, equal weight per reference)",
        "k": round(k, 4), "b": round(b, 4),
        "fitted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "valley_pairs": int(v.groupby(["low_id", "ref"]).ngroups), "valley_hours": len(v),
        "references": sorted(v.ref.unique()),
        "examples": {str(x): round(apply(x, k, b), 1) for x in (25, 50, 100, 150, 250)},
        "median_abs_log_residual": round(float(np.median(np.abs(resid))), 3),
        "per_reference": {r: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in d.items()}
                          for r, d in per_ref.items()},
        "per_year": {y: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in d.items()}
                     for y, d in per_year.items()},
        "thin_references_not_fitted": {r: int(hours[r]) for r in thin},
        "terai_pairs_not_fitted": int(p[~p.valley].groupby(["low_id", "ref"]).ngroups),
        "config": cfg,
    }
    out = Path(cfg["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"official = {k:.3f} * lowcost^{b:.3f}   ({result['valley_pairs']} valley pairs, {len(v)} hours, "
          f"{len(result['references'])} official references, equal weight)")
    print("  low-cost reading -> corrected:", result["examples"])
    print("  per reference:")
    for r, d in per_ref.items():
        print(f"    {r:24s} k {d['k']:.2f} b {d['b']:.3f}  ratio {d['median_ratio_low_over_off']:.2f}  {d['hours']} h"
              f"  -> 100 maps to {apply(100, d['k'], d['b']):.0f}")
    print("  per year:", {y: f"100->{apply(100, d['k'], d['b']):.0f} ({d['hours']} h)" for y, d in per_year.items()})
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
