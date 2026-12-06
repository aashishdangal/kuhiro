"""Copy the station log from the `aqi-logger` repo into data/raw/aqms/ as a snapshot.

The logger repo is a separate, deliberately dumb collector: a GitHub Action
appends one row per station every 30 minutes to `data/station_log.csv` and
pushes it. That file keeps growing, so a run of our pipeline must record
*which version of it* produced a label. We therefore copy it in under a dated
name and never read the logger's live working copy during labelling.

Snapshots land in `data/raw/aqms/station_log_<fetch date>.csv`, which is
append-only like everything else in data/raw/: an existing snapshot is never
overwritten.

Usage:
    python -m src.ingest.fetch_station_log                  # clone from GitHub
    python -m src.ingest.fetch_station_log --from <path>    # copy a local clone
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

LOGGER_REPO = "https://github.com/aashishdangal/aqi-logger.git"
LOGGER_CSV_IN_REPO = Path("data/station_log.csv")
SNAPSHOT_DIR = Path("data/raw/aqms")

# The columns the logger writes, as of 2026-12-06. Checked on every fetch so a
# silent change to the logger's schema cannot flow unnoticed into our labels.
EXPECTED_COLUMNS: list[str] = [
    "fetch_time_utc",
    "station_id",
    "station",
    "latitude",
    "longitude",
    "source",
    "station_reading_time",
    "timezone",
    "pm25_aqi",
    "pm10_aqi",
    "temperature",
    "humidity",
]


def check_columns(csv_path: Path) -> None:
    """Raise if the station log's header is not the schema we expect."""
    with csv_path.open(newline="", encoding="utf-8") as f:
        header = next(csv.reader(f))
    if header != EXPECTED_COLUMNS:
        raise RuntimeError(
            "station_log.csv header changed.\n"
            f"  expected: {EXPECTED_COLUMNS}\n"
            f"  found:    {header}\n"
            "Update EXPECTED_COLUMNS and the cleaning code together, and add a log.md entry."
        )


def clone_logger(destination: Path) -> Path:
    """Shallow-clone the logger repo and return the path to its station log."""
    subprocess.run(
        ["git", "clone", "--depth", "1", "--quiet", LOGGER_REPO, str(destination)],
        check=True,
    )
    return destination / LOGGER_CSV_IN_REPO


def snapshot_path(fetched_at: datetime, snapshot_dir: Path = SNAPSHOT_DIR) -> Path:
    """Return the dated path a snapshot taken at this time should be written to."""
    return snapshot_dir / f"station_log_{fetched_at:%Y-%m-%d}.csv"


def fetch(local_clone: Path | None = None, snapshot_dir: Path = SNAPSHOT_DIR) -> Path:
    """Place a dated copy of the station log in data/raw/aqms/ and return its path.

    If today's snapshot already exists it is kept and returned untouched:
    data/raw/ is append-only.
    """
    fetched_at = datetime.now(timezone.utc)
    target = snapshot_path(fetched_at, snapshot_dir)
    if target.exists():
        print(f"{target} already exists; keeping it (data/raw is append-only).")
        return target

    with tempfile.TemporaryDirectory() as tmp:
        if local_clone is None:
            source = clone_logger(Path(tmp) / "aqi-logger")
        else:
            source = Path(local_clone)
            if source.is_dir():
                source = source / LOGGER_CSV_IN_REPO
        if not source.exists():
            raise FileNotFoundError(f"no station log at {source}")
        check_columns(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    with target.open(encoding="utf-8") as f:
        rows = sum(1 for _ in f) - 1
    print(f"Wrote {target} ({rows} rows).")
    return target


def latest_snapshot(snapshot_dir: Path = SNAPSHOT_DIR) -> Path:
    """Return the most recent snapshot on disk, by filename date."""
    snapshots = sorted(snapshot_dir.glob("station_log_*.csv"))
    if not snapshots:
        raise FileNotFoundError(
            f"no station log snapshot in {snapshot_dir}; "
            "run python -m src.ingest.fetch_station_log first"
        )
    return snapshots[-1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from",
        dest="local_clone",
        type=Path,
        default=None,
        help="path to an existing aqi-logger clone (or directly to station_log.csv)",
    )
    args = parser.parse_args()
    fetch(args.local_clone)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
