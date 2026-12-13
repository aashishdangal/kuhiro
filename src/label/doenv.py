"""Read the Department of Environment's AQMS workbooks into a tidy daily table.

DoENV publishes five XLSX files (2016-2020, 2021, 2022, 2023, 2024) at
https://doenv.gov.np/category/air-quality-statistics/ . They are the only
PM2.5 source found that covers Nepal outside the Kathmandu valley before the
low-cost network began in 2025, which is what makes a held-out-city test
possible at all (log.md D45).

**These are daily means, not hourly.** Measured against our own hourly table,
using a day's mean in place of the actual hour costs ~15 ug/m3 MAE, ~16 at the
afternoon hours Mapillary mostly photographs, against a median valley label of
28. Anything labelled from here carries that noise floor and must say so.

Three layout traps, each of which silently produced zeros on a first attempt:

* **2016-2020** has one sheet per station holding four stacked blocks
  (`PM1 daily`, `PM2.5`, `PH10`, `TSP`), and inside a block the five years sit
  *side by side* as repeated `Date, Value` column pairs. The PM2.5 block header
  is a bare `PM2.5` with no "daily".
* **The date is not always the first column.** The 2021 `Biratnagar` sheet
  carries an extra row-number column, so assuming column 0 drops that whole
  station without error.
* **Dates are datetimes in some files and strings in others** (2022-2024). A
  `hasattr(value, "year")` test alone discards every row of the string files.
* **Slash dates are day-first in some sheets and month-first in others** (D88).
  The 2024 Mahendranagar sheet and five 2025 sheets write `1/13/2025`. A fixed
  d/m-first rule put 144 of Mahendranagar's 2024 days in the wrong month, with
  no error. Each sheet's order is now decided by its own unambiguous dates (any
  part over 12), and a sheet that proves both orders is refused.

Counts from this module reproduce the `Days_of_Measurement` column of DoENV's
own 2016-2020 annual report (Ratnapark 336 in 2017, Dhulikhel 279, Lumbini 309,
Bhaktapur 125), which is how the parse is known to be right.
"""

from __future__ import annotations

import csv
import datetime
import re
from pathlib import Path
from typing import Any, Iterator

DAILY_COLUMNS = ["station_name", "date_local", "pm25", "source_file"]

#: Sheets that hold prose, not measurements.
SKIP_SHEETS = {"about"}

#: Spelling variants of one physical place, and the three Pokhara sites, which
#: are separate stations but all in Pokhara. Keys are lowercased sheet names.
CANONICAL = {
    "nepalgaunj": "Nepalgunj",
    "sankhapark": "Shankhapark",
    "pulchwok": "Pulchowk",
    "bhaisipati": "Bhaisepati",
    "bhaktapur": "Bhaktapur",
    "simara": "Simara",
    "bhimdatta": "Mahendranagar",
    "deukhuri, dang": "Dang",
    "gbs_pokharapm1": "GBS Pokhara",
    "gbs pkh": "GBS Pokhara",
    "dhm pokharapm1": "DHM Pokhara",
    "pu pokhara": "PU Pokhara",
    "pu pkh": "PU Pokhara",
}

_PM25 = re.compile(r"pm\s*2[.\s]?5( daily)?$")
_OTHER_BLOCK = re.compile(r"(pm\s*(1|10)|tsp)( daily)?$")
_DATE_FORMATS = ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d")
_MONTH_FIRST = ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%m/%d/%Y", "%Y/%m/%d")
_DAY_FIRST = ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y", "%Y/%m/%d")
_SLASH = re.compile(r"(\d{1,2})/(\d{1,2})/\d{4}")


def canonical_name(sheet: str) -> str:
    """One name per physical station, so spellings do not split a station."""
    return CANONICAL.get(sheet.strip().lower(), sheet.strip())


def slash_formats(values: list[Any], where: str = "") -> tuple[str, ...]:
    """The date formats for one sheet, given every date cell in it.

    A part over 12 can only be the day, so it proves the order. With no proof
    either way, a sheet's slash dates are all ambiguous (3/4 is 3 April or
    4 March), and day-first is kept as the stated default. No current sheet is
    in that state: every slash sheet holds at least one date proving its order.
    """
    day_first = month_first = 0
    for value in values:
        match = _SLASH.fullmatch(value.strip()) if isinstance(value, str) else None
        if match:
            day_first += int(match.group(1)) > 12
            month_first += int(match.group(2)) > 12
    if day_first and month_first:
        raise ValueError(f"{where}: slash dates prove both d/m and m/d order "
                         f"({day_first} vs {month_first}); fix by hand, do not guess")
    return _MONTH_FIRST if month_first else _DAY_FIRST


def as_date(value: Any, formats: tuple[str, ...] = _DATE_FORMATS) -> datetime.date | None:
    """A date from either a real datetime or one of DoENV's string formats."""
    if isinstance(value, datetime.datetime):
        return value.date()
    if isinstance(value, datetime.date):
        return value
    if isinstance(value, str):
        for fmt in formats:
            try:
                return datetime.datetime.strptime(value.strip(), fmt).date()
            except ValueError:
                continue
    return None


def as_pm25(value: Any) -> float | None:
    """A PM2.5 number, or None. Negatives are rejected as missing-data codes."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number < 0:        # NaN, or a -999-style code
        return None
    return number


def _header_columns(rows: list[tuple]) -> tuple[int, int, int] | None:
    """Find (date column, pm25 column, first data row) from the header row."""
    for index, row in enumerate(rows[:10]):
        date_col = pm_col = None
        for position, cell in enumerate(row or ()):
            if cell is None:
                continue
            text = str(cell).strip().lower()
            if text == "date":
                date_col = position
            elif _PM25.fullmatch(text):
                pm_col = position
        if date_col is not None and pm_col is not None:
            return date_col, pm_col, index + 1
    return None


def read_blocked_sheet(rows: list[tuple], station: str, source: str) -> Iterator[dict]:
    """The 2016-2020 layout: a `PM2.5` block of side-by-side year columns."""
    formats = slash_formats([cell for row in rows for cell in (row or ())], f"{source}:{station}")
    inside = False
    for row in rows:
        first = str(row[0]).strip().lower() if row and row[0] is not None else ""
        if _PM25.fullmatch(first):
            inside = True
            continue
        if _OTHER_BLOCK.fullmatch(first):
            inside = False
            continue
        if not inside:
            continue
        for position in range(0, len(row) - 1, 2):
            day = as_date(row[position], formats)
            value = as_pm25(row[position + 1])
            if day is not None and value is not None:
                yield {"station_name": station, "date_local": day.isoformat(),
                       "pm25": f"{value:.2f}", "source_file": source}


def read_column_sheet(rows: list[tuple], station: str, source: str) -> Iterator[dict]:
    """The 2021-2024 layout: a `date` column and a `PM2.5` column."""
    found = _header_columns(rows)
    if found is None:
        return
    date_col, pm_col, start = found
    formats = slash_formats([row[date_col] for row in rows[start:] if row and len(row) > date_col],
                            f"{source}:{station}")
    for row in rows[start:]:
        if not row or len(row) <= max(date_col, pm_col):
            continue
        day = as_date(row[date_col], formats)
        value = as_pm25(row[pm_col])
        if day is not None and value is not None:
            yield {"station_name": station, "date_local": day.isoformat(),
                   "pm25": f"{value:.2f}", "source_file": source}


def read_workbook(path: Path) -> list[dict]:
    """Every PM2.5 daily mean in one workbook, whichever layout it uses."""
    import openpyxl

    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out: list[dict] = []
    try:
        for sheet in book.sheetnames:
            if sheet.strip().lower() in SKIP_SHEETS:
                continue
            rows = list(book[sheet].iter_rows(values_only=True))
            station = canonical_name(sheet)
            # The blocked layout announces itself with a bare PM2.5 row; the
            # column layout has a `date` header. Try the one that matches.
            if _header_columns(rows) is not None:
                out.extend(read_column_sheet(rows, station, path.name))
            else:
                out.extend(read_blocked_sheet(rows, station, path.name))
    finally:
        book.close()
    return out


def read_all(directory: Path) -> list[dict]:
    """Every workbook in `directory`, deduplicated on (station, date).

    A station can appear in two workbooks where their years overlap; the first
    file read wins, and files are read in name order so the result is stable.
    """
    seen: set[tuple[str, str]] = set()
    out: list[dict] = []
    for path in sorted(directory.glob("*.xlsx")):
        for row in read_workbook(path):
            key = (row["station_name"], row["date_local"])
            if key in seen:
                continue
            seen.add(key)
            out.append(row)
    return sorted(out, key=lambda r: (r["station_name"], r["date_local"]))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw/aqms/doenv"))
    parser.add_argument("--out", type=Path, default=Path("data/interim/aq_daily.csv"))
    args = parser.parse_args()

    rows = read_all(args.source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DAILY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    stations = sorted({r["station_name"] for r in rows})
    years = sorted({r["date_local"][:4] for r in rows})
    print(f"Wrote {args.out}: {len(rows)} station-days, "
          f"{len(stations)} stations, {years[0]}-{years[-1]}")
    print("\nDAILY means, not hourly. Using a day's mean for a photo's hour "
          "costs ~15 ug/m3 MAE (log.md D45).")


if __name__ == "__main__":
    main()
