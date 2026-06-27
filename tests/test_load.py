"""Tests for the DuckDB load stage."""

from __future__ import annotations

import pandas as pd

from data_pipeline import load


def test_build_database_creates_expected_tables(clean_sample: pd.DataFrame, tmp_path) -> None:
    db = tmp_path / "ped.duckdb"
    load.build_database(clean_sample, db_path=db, parquet_path=None)
    names = set(load.table_names(db))
    assert {
        "pedestrian_counts",
        "agg_hourly_profile",
        "agg_sensor_totals",
        "agg_daypart_summary",
        "agg_daily_totals",
    } <= names


def test_fact_table_roundtrips_row_count(clean_sample: pd.DataFrame, tmp_path) -> None:
    db = tmp_path / "ped.duckdb"
    load.build_database(clean_sample, db_path=db, parquet_path=None)
    got = load.query("SELECT COUNT(*) AS n FROM pedestrian_counts", db)
    assert int(got["n"].iloc[0]) == len(clean_sample)


def test_aggregate_total_matches_source(clean_sample: pd.DataFrame, tmp_path) -> None:
    db = tmp_path / "ped.duckdb"
    load.build_database(clean_sample, db_path=db, parquet_path=None)
    total = load.query("SELECT SUM(total_count) AS t FROM agg_sensor_totals", db)
    assert int(total["t"].iloc[0]) == int(clean_sample["hourly_counts"].sum())


def test_parquet_export_written(clean_sample: pd.DataFrame, tmp_path) -> None:
    db = tmp_path / "ped.duckdb"
    pq = tmp_path / "clean.parquet"
    load.build_database(clean_sample, db_path=db, parquet_path=pq)
    assert pq.exists() and pq.stat().st_size > 0


def test_query_is_read_only_safe(clean_sample: pd.DataFrame, tmp_path) -> None:
    db = tmp_path / "ped.duckdb"
    load.build_database(clean_sample, db_path=db, parquet_path=None)
    # Two independent read-only connections should both succeed.
    a = load.query("SELECT MAX(hourly_counts) AS m FROM pedestrian_counts", db)
    b = load.query("SELECT MIN(hourly_counts) AS m FROM pedestrian_counts", db)
    assert int(a["m"].iloc[0]) >= int(b["m"].iloc[0])


def test_busiest_observations_view(clean_sample: pd.DataFrame, tmp_path) -> None:
    db = tmp_path / "ped.duckdb"
    load.build_database(clean_sample, db_path=db, parquet_path=None)
    top = load.query("SELECT * FROM busiest_observations LIMIT 1", db)
    assert "sensor_name" in top.columns
    assert int(top["hourly_counts"].iloc[0]) == int(clean_sample["hourly_counts"].max())
