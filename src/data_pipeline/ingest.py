"""Stage 1 - ingest.

Two ways to obtain the raw data, both returning a DataFrame in the *exact*
upstream schema (see :data:`config.RAW_COLUMNS`):

* :func:`generate_sample` - a deterministic, clearly-labelled SYNTHETIC sample
  modelled on the real foot-traffic patterns (commuter peaks, weekend leisure,
  per-sensor base volumes). This is what gets committed so the repo runs offline.
* :func:`download_remote` - fetches the real dataset from the City of Melbourne
  Socrata API. Optional, network-only, and never exercised by the test suite.

The generator deliberately injects a few realistic *data-quality defects*
(nulls, a duplicate, a negative count, a stray whitespace label) so the
transform/validate stages have something genuine to clean.
"""

from __future__ import annotations

import calendar
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

# A small, real set of City of Melbourne sensor locations. Each carries a
# "profile" that shapes its daily curve and a base hourly volume.
#   - commuter: sharp 8am/5pm peaks, quiet weekends (station precincts)
#   - retail:   broad midday plateau, busy weekends (malls / markets)
#   - leisure:  afternoon/evening lean, busiest at weekends (riverside / nightlife)
_SENSORS: tuple[tuple[int, str, str, int], ...] = (
    (1, "Bourke Street Mall (North)", "retail", 900),
    (2, "Bourke Street Mall (South)", "retail", 820),
    (3, "Flinders Street Station Underpass", "commuter", 1500),
    (4, "Melbourne Central", "retail", 1100),
    (5, "Town Hall (West)", "commuter", 1300),
    (6, "Princes Bridge", "leisure", 700),
    (7, "Flagstaff Station", "commuter", 600),
    (8, "Southern Cross Station", "commuter", 1050),
    (9, "Collins Place (South)", "commuter", 480),
    (10, "Birrarung Marr", "leisure", 320),
    (11, "State Library", "retail", 540),
    (12, "Queen Victoria Market", "retail", 760),
)

# Hour-of-day shape (0-23) per profile, expressed as multipliers of the base.
_WEEKDAY_SHAPE: dict[str, list[float]] = {
    "commuter": [
        0.02, 0.01, 0.01, 0.01, 0.02, 0.08, 0.30, 0.85, 1.60, 1.10, 0.70, 0.75,
        0.90, 0.80, 0.70, 0.80, 1.10, 1.70, 1.05, 0.55, 0.35, 0.22, 0.12, 0.05,
    ],
    "retail": [
        0.03, 0.02, 0.01, 0.01, 0.02, 0.05, 0.12, 0.30, 0.55, 0.80, 1.05, 1.25,
        1.40, 1.35, 1.25, 1.20, 1.20, 1.15, 0.95, 0.70, 0.50, 0.35, 0.18, 0.08,
    ],
    "leisure": [
        0.06, 0.04, 0.03, 0.02, 0.02, 0.03, 0.06, 0.12, 0.25, 0.45, 0.70, 0.95,
        1.10, 1.15, 1.10, 1.05, 1.10, 1.25, 1.40, 1.35, 1.10, 0.80, 0.45, 0.20,
    ],
}
_WEEKEND_SHAPE: dict[str, list[float]] = {
    "commuter": [
        0.05, 0.03, 0.02, 0.02, 0.02, 0.03, 0.06, 0.12, 0.25, 0.45, 0.70, 0.90,
        1.00, 1.00, 0.95, 0.90, 0.85, 0.80, 0.70, 0.55, 0.40, 0.30, 0.18, 0.09,
    ],
    "retail": [
        0.04, 0.02, 0.01, 0.01, 0.01, 0.03, 0.06, 0.12, 0.28, 0.60, 1.00, 1.40,
        1.65, 1.70, 1.60, 1.45, 1.30, 1.10, 0.85, 0.60, 0.42, 0.28, 0.15, 0.07,
    ],
    "leisure": [
        0.12, 0.08, 0.05, 0.03, 0.02, 0.03, 0.05, 0.10, 0.20, 0.40, 0.70, 1.00,
        1.25, 1.35, 1.35, 1.30, 1.30, 1.40, 1.55, 1.60, 1.45, 1.15, 0.70, 0.35,
    ],
}

# Day-of-week volume multipliers (Mon=0 .. Sun=6) per profile.
_DOW_MULT: dict[str, list[float]] = {
    "commuter": [1.00, 1.02, 1.03, 1.05, 1.10, 0.45, 0.35],
    "retail": [0.85, 0.85, 0.90, 0.95, 1.10, 1.30, 1.15],
    "leisure": [0.80, 0.80, 0.85, 0.95, 1.20, 1.45, 1.30],
}


def _seasonal_multiplier(day_of_year: int) -> float:
    """Mild annual seasonality: a Southern-Hemisphere summer bump in Jan/Feb."""
    # Peak near day 20 (late January), trough near mid-year.
    return 1.0 + 0.12 * math.cos(2 * math.pi * (day_of_year - 20) / 365.0)


def generate_sample(
    *,
    start: str = "2023-01-01",
    days: int = 70,
    seed: int = 7,
) -> pd.DataFrame:
    """Generate a deterministic SYNTHETIC sample in the upstream schema.

    Args:
        start: First calendar day (inclusive), ``YYYY-MM-DD``.
        days: Number of consecutive days to generate (24 rows/sensor/day).
        seed: RNG seed; identical inputs always yield identical output.

    Returns:
        A DataFrame with exactly :data:`config.RAW_COLUMNS`, including a handful
        of intentional data-quality defects to exercise the cleaning stage.
    """
    if days < 1:
        raise ValueError("days must be >= 1")

    rng = np.random.default_rng(seed)
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    rows: list[dict[str, object]] = []
    next_id = 1

    for day_offset in range(days):
        current = start_dt + timedelta(days=day_offset)
        dow = current.weekday()  # Mon=0 .. Sun=6
        is_weekend = dow >= 5
        season = _seasonal_multiplier(current.timetuple().tm_yday)

        for sensor_id, sensor_name, profile, base in _SENSORS:
            shape = (_WEEKEND_SHAPE if is_weekend else _WEEKDAY_SHAPE)[profile]
            dow_mult = _DOW_MULT[profile][dow]

            for hour in range(24):
                expected = base * shape[hour] * dow_mult * season
                # Poisson draw captures the count nature + natural variance.
                count = int(rng.poisson(max(expected, 0.05)))
                ts = current.replace(hour=hour)
                rows.append(
                    {
                        "ID": next_id,
                        "Date_Time": ts.strftime(config.RAW_DATETIME_FORMAT),
                        "Year": ts.year,
                        "Month": calendar.month_name[ts.month],
                        "Mdate": ts.day,
                        "Day": calendar.day_name[ts.weekday()],
                        "Time": hour,
                        "Sensor_ID": sensor_id,
                        "Sensor_Name": sensor_name,
                        "Hourly_Counts": count,
                    }
                )
                next_id += 1

    frame = pd.DataFrame(rows, columns=list(config.RAW_COLUMNS))
    return _inject_defects(frame, rng)


def _inject_defects(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Add a few realistic upstream defects the cleaning stage must handle."""
    frame = frame.copy()
    n = len(frame)

    # 1) Missing counts (sensor dropouts) -> NaN in Hourly_Counts.
    frame["Hourly_Counts"] = frame["Hourly_Counts"].astype("float64")
    null_idx = rng.choice(n, size=max(3, n // 500), replace=False)
    frame.loc[null_idx, "Hourly_Counts"] = np.nan

    # 2) One impossible negative reading (sensor fault).
    frame.loc[frame.index[10], "Hourly_Counts"] = -5.0

    # 3) Stray whitespace / casing on a label (messy text from upstream).
    frame.loc[frame.index[20], "Sensor_Name"] = "  Melbourne Central  "

    # 4) A true duplicate row (same sensor + timestamp re-published).
    dup = frame.iloc[[30]].copy()
    frame = pd.concat([frame, dup], ignore_index=True)

    return frame


def download_remote(*, limit: int = 50_000, timeout: int = 30) -> pd.DataFrame:
    """Fetch the real dataset from the City of Melbourne Socrata API.

    Optional convenience for live runs. Not used by tests or CI (which stay
    fully offline). Requires the standard library only.

    Args:
        limit: Max rows to request (Socrata ``$limit``).
        timeout: Socket timeout in seconds.

    Returns:
        Raw DataFrame as published upstream.
    """
    import io
    import urllib.request

    url = f"{config.SOCRATA_ENDPOINT}?$limit={limit}"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        payload = resp.read().decode("utf-8")
    return pd.read_csv(io.StringIO(payload))


def write_sample(path: Path | None = None, **kwargs) -> int:
    """Generate the sample and persist it to ``path`` as CSV.

    Args:
        path: Destination CSV (defaults to :data:`config.RAW_SAMPLE_PATH`).
        **kwargs: Forwarded to :func:`generate_sample`.

    Returns:
        The number of rows written.
    """
    path = path or config.RAW_SAMPLE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = generate_sample(**kwargs)
    frame.to_csv(path, index=False)
    return len(frame)


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Load a previously-written raw CSV sample from disk."""
    return pd.read_csv(path or config.RAW_SAMPLE_PATH)


__all__ = ["download_remote", "generate_sample", "load_raw", "write_sample"]
