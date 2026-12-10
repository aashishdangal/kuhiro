"""Tests for the generated data-overview page."""

from pathlib import Path

import pytest

from src.report.overview import bar, excluded_station_ids, read


def test_bar_is_proportional():
    assert bar(10, 10, 10) == "█" * 10
    assert bar(5, 10, 10) == "█" * 5 + "·" * 5
    assert bar(0, 10, 10) == "·" * 10


def test_anything_above_zero_gets_at_least_one_block():
    """The project's single tier-A label rounded to an empty bar and read as 'none'."""
    assert bar(1, 64, 20).startswith("█")
    assert bar(0, 64, 20) == "·" * 20


def test_bar_of_an_empty_dataset_is_empty_not_a_crash():
    assert bar(0, 0, 10) == ""


def test_bar_width_is_always_respected():
    for value in range(0, 65):
        assert len(bar(value, 64, 20)) == 20


def test_excluded_station_ids_reads_the_live_config():
    ids = excluded_station_ids()
    # Sundarighat, excluded in D58 on validation evidence
    assert "6094668" in ids
    # the brick-kiln cluster, excluded by hand in D51
    assert "6484977" in ids


def test_excluded_station_ids_without_a_config(tmp_path: Path):
    assert excluded_station_ids(tmp_path / "absent.yaml") == set()


def test_read_of_a_missing_file_is_empty(tmp_path: Path):
    assert read(tmp_path / "nope.csv") == []


def test_the_generated_page_exists_and_says_it_is_generated():
    page = Path("docs/data_overview.md")
    if not page.exists():
        pytest.skip("run python -m src.report.overview first")
    text = page.read_text(encoding="utf-8")
    assert "This page is generated" in text
    assert "python -m src.report.overview" in text
    # it must summarise, never dump rows: no photo ids on the page
    assert "own_" not in text
