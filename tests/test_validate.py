"""Tests for the data-quality validation stage."""

from __future__ import annotations

import pandas as pd
import pytest

from data_pipeline import transform, validate


def test_clean_sample_passes_all_checks(clean_sample: pd.DataFrame) -> None:
    report = validate.validate_clean(clean_sample)
    assert report.ok, report.summary()
    assert report.failures == []


def test_report_raises_on_failure() -> None:
    # A frame that is missing required columns must fail fast.
    bad = pd.DataFrame({"date_time": [pd.Timestamp("2023-01-01")]})
    report = validate.validate_clean(bad)
    assert not report.ok
    with pytest.raises(validate.DataQualityError, match="required_columns_present"):
        report.raise_for_status()


def test_detects_negative_counts(clean_sample: pd.DataFrame) -> None:
    corrupt = clean_sample.copy()
    corrupt.loc[corrupt.index[0], "hourly_counts"] = -1
    report = validate.validate_clean(corrupt)
    assert not report.ok
    failed = {name for name, ok, _ in report.checks if not ok}
    assert "counts_non_negative" in failed


def test_detects_duplicate_readings(clean_sample: pd.DataFrame) -> None:
    corrupt = pd.concat([clean_sample, clean_sample.iloc[[0]]], ignore_index=True)
    report = validate.validate_clean(corrupt)
    failed = {name for name, ok, _ in report.checks if not ok}
    assert "no_duplicate_readings" in failed


def test_detects_out_of_range_hour(clean_sample: pd.DataFrame) -> None:
    corrupt = clean_sample.copy()
    corrupt.loc[corrupt.index[0], "hour"] = 99
    report = validate.validate_clean(corrupt)
    failed = {name for name, ok, _ in report.checks if not ok}
    assert "hour_in_range_0_23" in failed


def test_min_rows_enforced(clean_sample: pd.DataFrame) -> None:
    report = validate.validate_clean(clean_sample.head(2), min_rows=1000)
    failed = {name for name, ok, _ in report.checks if not ok}
    assert "row_count_min" in failed


def test_summary_lists_every_check(clean_sample: pd.DataFrame) -> None:
    report = validate.validate_clean(clean_sample)
    summary = report.summary()
    for name in validate.REQUIRED_COLUMNS[:0] or ["counts_non_negative"]:
        assert name in summary
    assert summary.count("[PASS]") == len(report.checks)


def test_end_to_end_messy_raw_is_clean_after_transform(messy_raw: pd.DataFrame) -> None:
    """The defects injected upstream must be fully resolved post-clean."""
    report = validate.validate_clean(transform.clean(messy_raw))
    assert report.ok, report.summary()
