"""Three figures for the weather-only baseline, drawn from its out-of-fold predictions.

They are deliberately plain: no style sheet, no colour map that would mean anything by
itself. Each answers one question a reader of the paper would ask - does it track the
truth, where does it fail, and does it fail in the season the project exists for.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display on this machine; write files, never open a window
import matplotlib.pyplot as plt  # noqa: E402

SEASON_ORDER = ["winter", "pre-monsoon", "monsoon", "post-monsoon"]
TIER_MARKERS = {"A": "o", "B": "s", "C": "^", "L": "x"}


def read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def predicted_vs_actual(rows: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 6))
    for tier, marker in TIER_MARKERS.items():
        subset = [r for r in rows if r["tier"] == tier]
        if not subset:
            continue
        ax.scatter([float(r["pm25_actual"]) for r in subset],
                   [float(r["pm25_weather_only"]) for r in subset],
                   s=26, marker=marker, alpha=0.65, label=f"tier {tier} (n={len(subset)})")
    limit = max(float(r["pm25_actual"]) for r in rows) * 1.05
    ax.plot([0, limit], [0, limit], color="black", linewidth=1, linestyle="--",
            label="perfect")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("measured PM2.5 (ug/m3)")
    ax.set_ylabel("predicted PM2.5 (ug/m3), weather only")
    ax.set_title("Weather-only baseline, out-of-fold\nthe spread at high PM2.5 is the story")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def error_by_humidity(rows: list[dict], out: Path) -> None:
    buckets = ["<60", "60-80", "80-90", ">90"]

    def bucket(rh: float) -> str:
        return "<60" if rh < 60 else ("60-80" if rh < 80 else ("80-90" if rh < 90 else ">90"))

    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[bucket(float(row["relative_humidity_2m"]))].append(
            abs(float(row["pm25_weather_only"]) - float(row["pm25_actual"])))
    present = [b for b in buckets if grouped[b]]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.boxplot([grouped[b] for b in present], tick_labels=[f"{b}\nn={len(grouped[b])}"
                                                           for b in present])
    ax.set_xlabel("relative humidity (%)")
    ax.set_ylabel("absolute error (ug/m3)")
    ax.set_title("Error by humidity\nhumidity is negatively correlated with PM2.5 here (D56)")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def error_by_season(rows: list[dict], out: Path) -> None:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[row["season"]].append(
            abs(float(row["pm25_weather_only"]) - float(row["pm25_actual"])))
    present = [s for s in SEASON_ORDER if grouped[s]]
    means = [sum(grouped[s]) / len(grouped[s]) for s in present]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars = ax.bar(range(len(present)), means, color="#4a6fa5")
    # Winter is the season the project exists for and the season it has least of, so it
    # is marked rather than left for the reader to notice.
    for index, season in enumerate(present):
        if season == "winter":
            bars[index].set_color("#b5452f")
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels([f"{s}\nn={len(grouped[s])}" for s in present], fontsize=9)
    ax.set_ylabel("mean absolute error (ug/m3)")
    ax.set_title("Error by season\nworst in winter - the season the project is about")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> int:
    out_dir = Path("experiments/20261210-weather-only-baseline")
    rows = read(out_dir / "predictions.csv")
    predicted_vs_actual(rows, out_dir / "predicted_vs_actual.png")
    error_by_humidity(rows, out_dir / "error_by_humidity.png")
    error_by_season(rows, out_dir / "error_by_season.png")
    print(f"Wrote 3 figures to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def season_learning_curve(path: Path, out: Path) -> None:
    """Error against in-season training days, for each season that has enough of them."""
    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for season, curve in data["curves"].items():
        points = curve.get("points") or []
        if len(points) < 3:
            continue
        x = [p["train_days_in_season"] for p in points]
        y = [p["mae_ugm3_mean"] for p in points]
        err = [p["mae_ugm3_stdev"] for p in points]
        ax.errorbar(x, y, yerr=err, marker="o", capsize=3, linewidth=1.6,
                    label=f"{season} (n={curve['total_groups']})")
    ax.set_xlabel("days of that season in the training set")
    ax.set_ylabel("mean absolute error on held-out days of that season (ug/m3)")
    ax.set_title("Every in-season day buys accuracy, and 16 days is not yet enough\n"
                 "winter currently has 7 days in total")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
