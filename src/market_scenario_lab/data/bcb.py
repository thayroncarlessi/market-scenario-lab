"""Banco Central do Brasil SGS adapter with bounded date chunks."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date, datetime, timedelta
from urllib.request import urlopen

import pandas as pd

BCB_SERIES = {
    "cdi_daily_percent": 12,
    "ipca_monthly_percent": 433,
}

BytesLoader = Callable[[str], bytes]


def _default_loader(url: str) -> bytes:
    with urlopen(url, timeout=30) as response:  # noqa: S310 - fixed official host
        return response.read()


def _parse_date(value: date | str) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(value)


def fetch_sgs(
    code: int,
    *,
    start: date | str,
    end: date | str,
    loader: BytesLoader = _default_loader,
) -> pd.Series:
    """Fetch one SGS series, splitting long daily histories into bounded chunks."""

    if isinstance(code, bool) or not isinstance(code, int) or code <= 0:
        raise ValueError("code must be a positive integer")
    start_date = _parse_date(start)
    end_date = _parse_date(end)
    if start_date > end_date:
        raise ValueError("start must not be after end")

    records: list[tuple[pd.Timestamp, float]] = []
    chunk_start = start_date
    while chunk_start <= end_date:
        chunk_end = min(chunk_start + timedelta(days=3650), end_date)
        query_start = chunk_start.strftime("%d/%m/%Y")
        query_end = chunk_end.strftime("%d/%m/%Y")
        url = (
            f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados"
            f"?formato=json&dataInicial={query_start}&dataFinal={query_end}"
        )
        payload = json.loads(loader(url).decode("utf-8"))
        if not isinstance(payload, list):
            raise ValueError("unexpected SGS response")
        for item in payload:
            try:
                item_date = datetime.strptime(item["data"], "%d/%m/%Y")
                item_value = float(str(item["valor"]).replace(",", "."))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("invalid SGS observation") from exc
            records.append((pd.Timestamp(item_date), item_value))
        chunk_start = chunk_end + timedelta(days=1)

    if not records:
        raise ValueError(f"SGS series {code} returned no observations")
    frame = pd.DataFrame(records, columns=["date", "value"])
    frame = frame.drop_duplicates("date", keep="last").sort_values("date")
    series = frame.set_index("date")["value"].astype(float)
    series.name = f"sgs_{code}"
    return series


def build_bcb_macro_indices(
    *,
    start: date | str,
    end: date | str,
    loader: BytesLoader = _default_loader,
) -> pd.DataFrame:
    """Build cumulative CDI and IPCA indices normalized to 100."""

    cdi_rate = fetch_sgs(
        BCB_SERIES["cdi_daily_percent"],
        start=start,
        end=end,
        loader=loader,
    )
    ipca_rate = fetch_sgs(
        BCB_SERIES["ipca_monthly_percent"],
        start=start,
        end=end,
        loader=loader,
    )
    cdi_index = 100.0 * (1.0 + cdi_rate / 100.0).cumprod()
    ipca_index = 100.0 * (1.0 + ipca_rate / 100.0).cumprod()
    return pd.concat(
        {
            "cdi_daily_percent": cdi_rate,
            "cdi_index": cdi_index,
            "ipca_monthly_percent": ipca_rate,
            "ipca_index": ipca_index,
        },
        axis=1,
    ).sort_index()
