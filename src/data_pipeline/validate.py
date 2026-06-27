"""Data-quality validation.

A small, dependency-free contract checker that runs *after* cleaning. It returns
a structured :class:`ValidationReport` rather than only raising, so callers can
log every check; :meth:`ValidationReport.raise_for_status` turns hard failures
into an error to fail the pipeline fast.

The checks encode the invariants the rest of the pipeline relies on: required
columns present, no nulls in key fields, counts non-negative, hours in 0-23,
no duplicate (sensor, timestamp) readings, and a sane row count.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "date_time", "date", "hour", "daypart", "is_weekend",
    "sensor_id", "sensor_name", "hourly_counts",
)


@dataclass
class ValidationReport:
    """Outcome of running the data-quality checks."""

    checks: list[tuple[str, bool, str]] = field(default_factory=list)

    def add(self, name: str, passed: bool, detail: str = "") -> None:
        """Record a single named check."""
        self.checks.append((name, passed, detail))

    @property
    def ok(self) -> bool:
        """True iff every recorded check passed."""
        return all(passed for _, passed, _ in self.checks)

    @property
    def failures(self) -> list[tuple[str, bool, str]]:
        """The subset of checks that failed."""
        return [c for c in self.checks if not c[1]]

    def raise_for_status(self) -> None:
        """Raise :class:`DataQualityError` if any check failed."""
        if not self.ok:
            lines = "\n".join(f"  - {name}: {detail}" for name, _, detail in self.failures)
            raise DataQualityError(f"data-quality validation failed:\n{lines}")

    def summary(self) -> str:
        """Human-readable one-line-per-check summary."""
        lines = []
        for name, passed, detail in self.checks:
            status = "PASS" if passed else "FAIL"
            suffix = f" - {detail}" if detail else ""
            lines.append(f"[{status}] {name}{suffix}")
        return "\n".join(lines)


class DataQualityError(RuntimeError):
    """Raised when the cleaned dataset violates a hard data-quality invariant."""


def validate_clean(df: pd.DataFrame, *, min_rows: int = 1) -> ValidationReport:
    """Validate a *cleaned* DataFrame and return a :class:`ValidationReport`.

    Args:
        df: The cleaned frame produced by :func:`transform.clean`.
        min_rows: Minimum acceptable row count.
    """
    report = ValidationReport()

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    report.add("required_columns_present", not missing,
               f"missing: {missing}" if missing else "all present")
    if missing:
        # Remaining checks assume the schema; bail out early but cleanly.
        return report

    report.add("row_count_min", len(df) >= min_rows, f"{len(df)} rows (min {min_rows})")

    key_nulls = int(df[["date_time", "hour", "sensor_id", "hourly_counts"]].isna().sum().sum())
    report.add("no_nulls_in_key_fields", key_nulls == 0, f"{key_nulls} null(s)")

    neg = int((df["hourly_counts"] < 0).sum())
    report.add("counts_non_negative", neg == 0, f"{neg} negative value(s)")

    bad_hours = int((~df["hour"].between(0, 23)).sum())
    report.add("hour_in_range_0_23", bad_hours == 0, f"{bad_hours} out-of-range")

    dupes = int(df.duplicated(subset=["sensor_id", "date_time"]).sum())
    report.add("no_duplicate_readings", dupes == 0, f"{dupes} duplicate (sensor, time) row(s)")

    integral = df["hourly_counts"].dtype.kind in "iu"
    report.add("counts_are_integer", integral, f"dtype={df['hourly_counts'].dtype}")

    return report


__all__ = ["REQUIRED_COLUMNS", "DataQualityError", "ValidationReport", "validate_clean"]
