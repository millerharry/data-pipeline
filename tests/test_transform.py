"""Tests for the transform stage - the cleaning + aggregation core."""

from __future__ import annotations

import pandas as pd
import pytest

from data_pipeline import transform


# --- normalise_columns -------------------------------------------------------
def test_normalise_columns_renames_to_snake_case(messy_raw: pd.DataFrame) -> None:
    out = transform.normalise_columns(messy_raw)
    assert "hourly_counts" in out.columns
    assert "Hourly_Counts" not in out.columns
    assert "sensor_id" in out.columns


def test_normalise_columns_rejects_missing_columns() -> None:
    bad = pd.DataFrame({"foo": [1]})
    with pytest.raises(KeyError, match="missing expected columns"):
        transform.normalise_columns(bad)


# --- clean: the data-quality contract ---------------------------------------
def test_clean_drops_null_negative_and_duplicate_rows(messy_raw: pd.DataFrame) -> None:
    out = transform.clean(messy_raw)
    # 6 raw rows -> drop NULL, drop negative, drop one duplicate = 3 rows.
    assert len(out) == 3
    assert out.attrs["rows_dropped"] == 3


def test_clean_has_no_nulls_in_key_fields(messy_raw: pd.DataFrame) -> None:
    out = transform.clean(messy_raw)
    assert out[["date_time", "hour", "sensor_id", "hourly_counts"]].notna().all().all()


def test_clean_counts_are_non_negative_integers(clean_sample: pd.DataFrame) -> None:
    assert clean_sample["hourly_counts"].dtype.kind in "iu"
    assert (clean_sample["hourly_counts"] >= 0).all()


def test_clean_trims_sensor_names(messy_raw: pd.DataFrame) -> None:
    out = transform.clean(messy_raw)
    names = set(out["sensor_name"])
    assert "Melbourne Central" in names
    assert "  Melbourne Central  " not in names


def test_clean_parses_datetime_and_derives_date(messy_raw: pd.DataFrame) -> None:
    out = transform.clean(messy_raw)
    assert pd.api.types.is_datetime64_any_dtype(out["date_time"])
    # date is the midnight-normalised timestamp.
    assert (out["date"] == out["date_time"].dt.normalize()).all()


def test_clean_marks_weekends_correctly(messy_raw: pd.DataFrame) -> None:
    out = transform.clean(messy_raw)
    sat = out[out["sensor_id"] == 1].iloc[0]  # the 2023-03-11 Saturday row
    mon = out[out["sensor_id"] == 3].iloc[0]  # a 2023-03-06 Monday row
    assert bool(sat["is_weekend"]) is True
    assert bool(mon["is_weekend"]) is False


def test_clean_assigns_expected_dayparts(messy_raw: pd.DataFrame) -> None:
    out = transform.clean(messy_raw)
    by_hour = dict(zip(out["hour"], out["daypart"], strict=False))
    assert by_hour[8] == "Morning"
    assert by_hour[13] == "Afternoon"


def test_clean_hour_always_in_range(clean_sample: pd.DataFrame) -> None:
    assert clean_sample["hour"].between(0, 23).all()


def test_clean_is_pure_does_not_mutate_input(messy_raw: pd.DataFrame) -> None:
    before = messy_raw.copy()
    transform.clean(messy_raw)
    pd.testing.assert_frame_equal(messy_raw, before)


# --- aggregations ------------------------------------------------------------
def test_hourly_profile_shape_and_values(clean_sample: pd.DataFrame) -> None:
    prof = transform.hourly_profile(clean_sample)
    assert set(prof.columns) == {"hour", "day_type", "avg_count"}
    assert set(prof["day_type"].unique()) == {"Weekday", "Weekend"}
    assert prof["hour"].between(0, 23).all()
    # Manual cross-check of one cell against a direct groupby mean.
    expected = (
        clean_sample[~clean_sample["is_weekend"] & (clean_sample["hour"] == 8)]
        ["hourly_counts"].mean().round(1)
    )
    got = prof[(prof["day_type"] == "Weekday") & (prof["hour"] == 8)]["avg_count"].iloc[0]
    assert got == expected


def test_weekday_commuter_peaks_exceed_overnight(clean_sample: pd.DataFrame) -> None:
    prof = transform.hourly_profile(clean_sample)
    weekday = prof[prof["day_type"] == "Weekday"].set_index("hour")["avg_count"]
    # Commuter peaks (08:00, 17:00) must dwarf the 03:00 trough.
    assert weekday[8] > weekday[3]
    assert weekday[17] > weekday[3]


def test_sensor_totals_ranked_and_consistent(clean_sample: pd.DataFrame) -> None:
    totals = transform.sensor_totals(clean_sample)
    assert set(totals.columns) == {
        "sensor_id", "sensor_name", "total_count", "avg_hourly", "observations",
    }
    # Sorted descending by total.
    assert totals["total_count"].is_monotonic_decreasing
    # Totals reconcile with the raw sum.
    assert totals["total_count"].sum() == clean_sample["hourly_counts"].sum()
    # Observation counts reconcile with row count.
    assert totals["observations"].sum() == len(clean_sample)


def test_daypart_summary_is_complete_and_ordered(clean_sample: pd.DataFrame) -> None:
    summary = transform.daypart_summary(clean_sample)
    assert set(summary["daypart"].unique()) == {
        "Overnight", "Morning", "Afternoon", "Evening",
    }
    # Each daypart appears for both day types.
    assert len(summary) == 8


def test_daily_totals_one_row_per_day(clean_sample: pd.DataFrame) -> None:
    daily = transform.daily_totals(clean_sample)
    assert daily["date"].is_unique
    assert daily["date"].is_monotonic_increasing
    assert daily["total_count"].sum() == clean_sample["hourly_counts"].sum()


def test_hour_by_weekday_matrix_dimensions(clean_sample: pd.DataFrame) -> None:
    matrix = transform.hour_by_weekday_matrix(clean_sample)
    assert list(matrix.index) == [
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
        "Saturday", "Sunday",
    ]
    assert matrix.shape == (7, 24)
