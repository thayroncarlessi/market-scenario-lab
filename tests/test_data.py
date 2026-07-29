from pathlib import Path

import pandas as pd
import pytest

from market_scenario_lab.data.bcb import fetch_sgs
from market_scenario_lab.data.official_csv import load_official_index_csv


def test_fetch_sgs_parses_brazilian_decimal_values() -> None:
    payload = (
        b'[{"data":"02/01/2026","valor":"0,055"},'
        b'{"data":"05/01/2026","valor":"0,056"}]'
    )
    requested_urls: list[str] = []

    def loader(url: str) -> bytes:
        requested_urls.append(url)
        return payload

    series = fetch_sgs(12, start="2026-01-01", end="2026-01-06", loader=loader)
    assert series.tolist() == [0.055, 0.056]
    assert series.index[0] == pd.Timestamp("2026-01-02")
    assert "bcdata.sgs.12" in requested_urls[0]


def test_official_csv_validation(tmp_path: Path) -> None:
    path = tmp_path / "official.csv"
    path.write_text("Data;Indice\n02/01/2026;1.234,50\n05/01/2026;1.240,00\n")
    series = load_official_index_csv(
        path,
        date_column="Data",
        value_column="Indice",
    )
    assert series.tolist() == [1234.5, 1240.0]
    assert series.index.is_monotonic_increasing


def test_official_csv_rejects_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "duplicates.csv"
    path.write_text("Data;Indice\n02/01/2026;100,0\n02/01/2026;101,0\n")
    with pytest.raises(ValueError, match="unique"):
        load_official_index_csv(path, date_column="Data", value_column="Indice")
