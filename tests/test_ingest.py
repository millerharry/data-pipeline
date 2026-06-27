"""Tests for the ingest stage (synthetic sample generation)."""

from __future__ import annotations

import pandas as pd

from data_pipeline import config, ingest


def test_sample_has_exact_upstream_schema(raw_sample: pd.DataFrame) -> None:
    assert list(raw_sample.columns) == list(config.RAW_COLUMNS)


def test_sample_row_count_matches_days_sensors_hours() -> None:
    df = ingest.generate_sample(start="2023-01-01", days=3, seed=1)
    n_sensors = 12
    # 3 days x 12 sensors x 24 hours, plus one injected duplicate row.
    assert len(df) == 3 * n_sensors * 24 + 1


def test_generation_is_deterministic() -> None:
    a = ingest.generate_sample(start="2023-01-01", days=5, seed=99)
    b = ingest.generate_sample(start="2023-01-01", days=5, seed=99)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_changes_counts() -> None:
    a = ingest.generate_sample(start="2023-01-01", days=5, seed=1)
    b = ingest.generate_sample(start="2023-01-01", days=5, seed=2)
    assert not a["Hourly_Counts"].equals(b["Hourly_Counts"])


def test_datetime_string_matches_declared_format(raw_sample: pd.DataFrame) -> None:
    parsed = pd.to_datetime(
        raw_sample["Date_Time"], format=config.RAW_DATETIME_FORMAT, errors="coerce"
    )
    assert parsed.notna().all()


def test_injected_defects_present(raw_sample: pd.DataFrame) -> None:
    # The generator deliberately seeds defects for the cleaner to handle.
    assert raw_sample["Hourly_Counts"].isna().any(), "expected NaN dropouts"
    assert (raw_sample["Hourly_Counts"] < 0).any(), "expected a negative reading"
    assert raw_sample.duplicated(subset=["Sensor_ID", "Date_Time"]).any()
    assert raw_sample["Sensor_Name"].str.startswith(" ").any(), "expected stray space"


def test_write_and_load_roundtrip(tmp_path) -> None:
    out = tmp_path / "raw.csv"
    n = ingest.write_sample(path=out, start="2023-01-01", days=2, seed=5)
    assert out.exists()
    loaded = ingest.load_raw(path=out)
    assert len(loaded) == n
    assert list(loaded.columns) == list(config.RAW_COLUMNS)


def test_zero_days_rejected() -> None:
    import pytest

    with pytest.raises(ValueError, match="days must be >= 1"):
        ingest.generate_sample(days=0)
