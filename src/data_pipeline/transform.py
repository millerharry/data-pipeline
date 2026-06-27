"""Stage 2 - transform (the tested core).

Pure, deterministic functions that turn the messy raw frame into a tidy,
analysis-ready table and then into a handful of aggregations. Every function
here is side-effect free (no I/O) so it is trivial to unit-test.

Cleaning contract (``clean``):
  * normalise column names to ``snake_case``
  * parse ``Date_Time`` into a real timestamp and derive ``date``
  * coerce ``hourly_counts`` to a non-null integer, dropping invalid rows
    (nulls and negatives - sensor faults/dropouts)
  * trim/normalise sensor-name whitespace
  * drop exact duplicate (sensor, timestamp) readings, keeping the first
  * enforce the hour range 0-23
  * derive analysis features: ``is_weekend``, ``daypart``
"""

from __future__ import annotations

import pandas as pd

from . import config

# Canonical snake_case names used everywhere downstream.
COLUMN_RENAME: dict[str, str] = {
    "ID": "id",
    "Date_Time": "date_time",
    "Year": "year",
    "Month": "month",
    "Mdate": "mday",
    "Day": "day",
    "Time": "hour",
    "Sensor_ID": "sensor_id",
    "Sensor_Name": "sensor_name",
    "Hourly_Counts": "hourly_counts",
}

# Coarse parts of day, used for the daypart aggregation. (start_hour, end_hour)
# half-open ranges covering 0-23 with no gaps/overlaps.
_DAYPARTS: tuple[tuple[str, int, int], ...] = (
    ("Overnight", 0, 6),
    ("Morning", 6, 12),
    ("Afternoon", 12, 18),
    ("Evening", 18, 24),
)


def normalise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename upstream CamelCase columns to canonical ``snake_case``."""
    missing = [c for c in config.RAW_COLUMNS if c not in frame.columns]
    if missing:
        raise KeyError(f"raw frame missing expected columns: {missing}")
    return frame.rename(columns=COLUMN_RENAME)


def _daypart_for_hour(hour: int) -> str:
    for name, start, end in _DAYPARTS:
        if start <= hour < end:
            return name
    raise ValueError(f"hour out of range: {hour}")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw frame into a tidy, analysis-ready table.

    Args:
        raw: DataFrame in the upstream schema (:data:`config.RAW_COLUMNS`).

    Returns:
        A new, validated DataFrame sorted by ``(sensor_id, date_time)`` with
        canonical columns plus derived ``date``, ``is_weekend`` and ``daypart``.
    """
    df = normalise_columns(raw).copy()

    # --- types -------------------------------------------------------------
    df["date_time"] = pd.to_datetime(
        df["date_time"], format=config.RAW_DATETIME_FORMAT, errors="coerce"
    )
    df["hourly_counts"] = pd.to_numeric(df["hourly_counts"], errors="coerce")
    df["hour"] = pd.to_numeric(df["hour"], errors="coerce").astype("Int64")
    df["sensor_id"] = pd.to_numeric(df["sensor_id"], errors="coerce").astype("Int64")
    df["sensor_name"] = df["sensor_name"].astype("string").str.strip()

    # --- drop invalid rows -------------------------------------------------
    before = len(df)
    df = df.dropna(subset=["date_time", "hour", "sensor_id", "hourly_counts"])
    df = df[df["hourly_counts"] >= 0]            # negatives are sensor faults
    df = df[df["hour"].between(0, 23)]           # enforce valid hour range
    df = df.drop_duplicates(subset=["sensor_id", "date_time"], keep="first")

    # --- finalise dtypes ---------------------------------------------------
    df["hourly_counts"] = df["hourly_counts"].round().astype("int64")
    df["hour"] = df["hour"].astype("int64")
    df["sensor_id"] = df["sensor_id"].astype("int64")

    # --- derived features --------------------------------------------------
    df["date"] = df["date_time"].dt.normalize()
    df["is_weekend"] = df["date_time"].dt.dayofweek >= 5
    df["daypart"] = df["hour"].map(_daypart_for_hour).astype("string")

    dropped = before - len(df)
    df.attrs["rows_dropped"] = int(dropped)

    ordered = [
        "id", "date_time", "date", "year", "month", "mday", "day",
        "hour", "daypart", "is_weekend", "sensor_id", "sensor_name",
        "hourly_counts",
    ]
    return df[ordered].sort_values(["sensor_id", "date_time"]).reset_index(drop=True)


# --- aggregations ------------------------------------------------------------
def hourly_profile(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Average pedestrian count per hour-of-day, split weekday vs weekend.

    Returns:
        Tidy frame ``[hour, day_type, avg_count]`` (48 rows: 24h x 2 types).
    """
    grp = clean_df.copy()
    grp["day_type"] = grp["is_weekend"].map({True: "Weekend", False: "Weekday"})
    out = (
        grp.groupby(["hour", "day_type"], as_index=False)["hourly_counts"]
        .mean()
        .rename(columns={"hourly_counts": "avg_count"})
    )
    out["avg_count"] = out["avg_count"].round(1)
    return out.sort_values(["day_type", "hour"]).reset_index(drop=True)


def sensor_totals(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Total and average foot-traffic per sensor, ranked busiest first.

    Returns:
        Frame ``[sensor_id, sensor_name, total_count, avg_hourly, observations]``.
    """
    out = (
        clean_df.groupby(["sensor_id", "sensor_name"], as_index=False)
        .agg(
            total_count=("hourly_counts", "sum"),
            avg_hourly=("hourly_counts", "mean"),
            observations=("hourly_counts", "size"),
        )
    )
    out["avg_hourly"] = out["avg_hourly"].round(1)
    return out.sort_values("total_count", ascending=False).reset_index(drop=True)


def daypart_summary(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Average count per daypart, split weekday vs weekend.

    Returns:
        Frame ``[daypart, day_type, avg_count]`` ordered chronologically.
    """
    grp = clean_df.copy()
    grp["day_type"] = grp["is_weekend"].map({True: "Weekend", False: "Weekday"})
    out = (
        grp.groupby(["daypart", "day_type"], as_index=False)["hourly_counts"]
        .mean()
        .rename(columns={"hourly_counts": "avg_count"})
    )
    out["avg_count"] = out["avg_count"].round(1)
    order = {name: i for i, (name, _, _) in enumerate(_DAYPARTS)}
    out["_order"] = out["daypart"].map(order)
    return (
        out.sort_values(["_order", "day_type"])
        .drop(columns="_order")
        .reset_index(drop=True)
    )


def daily_totals(clean_df: pd.DataFrame) -> pd.DataFrame:
    """City-wide pedestrian total per calendar day.

    Returns:
        Frame ``[date, total_count, is_weekend]`` ordered by date.
    """
    out = (
        clean_df.groupby("date", as_index=False)
        .agg(
            total_count=("hourly_counts", "sum"),
            is_weekend=("is_weekend", "first"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    return out


def hour_by_weekday_matrix(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Average count pivoted as day-of-week (rows) x hour (cols) for a heatmap.

    Returns:
        Wide frame indexed Mon..Sun with 24 hourly columns.
    """
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
             "Saturday", "Sunday"]
    pivot = clean_df.pivot_table(
        index="day", columns="hour", values="hourly_counts", aggfunc="mean"
    )
    pivot = pivot.reindex(order).round(1)
    pivot.index.name = "day"
    return pivot


__all__ = [
    "COLUMN_RENAME",
    "clean",
    "daily_totals",
    "daypart_summary",
    "hour_by_weekday_matrix",
    "hourly_profile",
    "normalise_columns",
    "sensor_totals",
]
