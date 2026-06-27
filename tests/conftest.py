"""Shared pytest fixtures.

All fixtures are network-free and deterministic. ``raw_sample`` exercises the
real synthetic generator; ``messy_raw`` is a tiny hand-built frame with one of
every defect so the cleaning contract can be asserted exactly.
"""

from __future__ import annotations

import pandas as pd
import pytest

from data_pipeline import config, ingest, transform


@pytest.fixture(scope="session")
def raw_sample() -> pd.DataFrame:
    """A small but realistic synthetic raw frame (a few days, all sensors)."""
    return ingest.generate_sample(start="2023-03-06", days=14, seed=42)


@pytest.fixture(scope="session")
def clean_sample(raw_sample: pd.DataFrame) -> pd.DataFrame:
    """The cleaned counterpart of :func:`raw_sample`."""
    return transform.clean(raw_sample)


@pytest.fixture
def messy_raw() -> pd.DataFrame:
    """A 6-row raw frame containing one of every defect the cleaner must fix.

    Rows:
      0  valid weekday morning reading
      1  valid weekend reading
      2  NULL hourly_counts          -> dropped
      3  negative hourly_counts      -> dropped
      4  untrimmed sensor name       -> trimmed (kept)
      5  exact duplicate of row 0    -> de-duplicated
    """
    rows = [
        # id 1: Monday 2023-03-06 08:00, sensor 3 (valid)
        (1, "March 06, 2023 08:00:00 AM", 2023, "March", 6, "Monday", 8, 3,
         "Flinders Street Station Underpass", 1500),
        # id 2: Saturday 2023-03-11 13:00, sensor 1 (valid weekend)
        (2, "March 11, 2023 01:00:00 PM", 2023, "March", 11, "Saturday", 13, 1,
         "Bourke Street Mall (North)", 1200),
        # id 3: NULL count -> dropped
        (3, "March 06, 2023 09:00:00 AM", 2023, "March", 6, "Monday", 9, 3,
         "Flinders Street Station Underpass", None),
        # id 4: negative count -> dropped
        (4, "March 06, 2023 10:00:00 AM", 2023, "March", 6, "Monday", 10, 3,
         "Flinders Street Station Underpass", -7),
        # id 5: untrimmed name -> trimmed, kept
        (5, "March 06, 2023 11:00:00 AM", 2023, "March", 6, "Monday", 11, 4,
         "  Melbourne Central  ", 640),
        # id 6: exact duplicate of id 1 (sensor 3 @ 08:00) -> de-duplicated
        (6, "March 06, 2023 08:00:00 AM", 2023, "March", 6, "Monday", 8, 3,
         "Flinders Street Station Underpass", 1500),
    ]
    return pd.DataFrame(rows, columns=list(config.RAW_COLUMNS))
