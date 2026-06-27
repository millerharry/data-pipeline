"""Stage 3 - load.

Persist the cleaned fact table and the pre-computed aggregations into a single
DuckDB database file. DuckDB is a great fit here: it is an embedded, zero-config
analytical engine, so the repo needs no running database server yet downstream
consumers (the notebook, BI tools, ``analyze.py``) get fast SQL over columnar
storage.

The fact table is written from the cleaned DataFrame; the aggregate tables are
defined as SQL so the database is self-describing and reproducible.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from . import config, transform

FACT_TABLE = "pedestrian_counts"

# Sentinel so callers can distinguish "use the default Parquet path" (the
# sentinel) from "skip the Parquet export entirely" (explicit ``None``).
_DEFAULT_PARQUET = object()


def build_database(
    clean_df: pd.DataFrame,
    db_path: Path | None = None,
    parquet_path: Path | None = _DEFAULT_PARQUET,  # type: ignore[assignment]
) -> Path:
    """Load the cleaned frame and derived aggregates into a DuckDB file.

    Creates the fact table ``pedestrian_counts`` plus aggregate tables
    (``agg_hourly_profile``, ``agg_sensor_totals``, ``agg_daypart_summary``,
    ``agg_daily_totals``). The file is overwritten on each run so the build is
    deterministic and reproducible. When ``parquet_path`` is given, the fact
    table is also exported to Parquet via DuckDB (no extra Python deps needed).

    Args:
        clean_df: Cleaned frame from :func:`transform.clean`.
        db_path: Destination ``.duckdb`` file.
        parquet_path: Optional Parquet export of the fact table.

    Returns:
        The path to the written database.
    """
    db_path = db_path or config.DUCKDB_PATH
    if parquet_path is _DEFAULT_PARQUET:
        parquet_path = config.CLEAN_PARQUET_PATH

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    aggregates = {
        "agg_hourly_profile": transform.hourly_profile(clean_df),
        "agg_sensor_totals": transform.sensor_totals(clean_df),
        "agg_daypart_summary": transform.daypart_summary(clean_df),
        "agg_daily_totals": transform.daily_totals(clean_df),
    }

    con = duckdb.connect(str(db_path))
    try:
        con.register("_clean_df", clean_df)
        con.execute(f"CREATE TABLE {FACT_TABLE} AS SELECT * FROM _clean_df")
        con.unregister("_clean_df")

        for name, frame in aggregates.items():
            con.register("_agg_df", frame)
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM _agg_df")
            con.unregister("_agg_df")

        # A convenience view: the single busiest sensor-hour on record.
        con.execute(
            f"""
            CREATE VIEW busiest_observations AS
            SELECT sensor_name, date_time, hourly_counts
            FROM {FACT_TABLE}
            ORDER BY hourly_counts DESC
            """
        )

        if parquet_path is not None:
            parquet_path.parent.mkdir(parents=True, exist_ok=True)
            con.execute(
                f"COPY {FACT_TABLE} TO '{parquet_path}' (FORMAT PARQUET)"
            )
    finally:
        con.close()

    return db_path


def query(sql: str, db_path: Path | None = None) -> pd.DataFrame:
    """Run a read-only SQL query against the DuckDB file and return a DataFrame."""
    con = duckdb.connect(str(db_path or config.DUCKDB_PATH), read_only=True)
    try:
        return con.execute(sql).fetch_df()
    finally:
        con.close()


def table_names(db_path: Path | None = None) -> list[str]:
    """Return the sorted list of tables and views in the database."""
    con = duckdb.connect(str(db_path or config.DUCKDB_PATH), read_only=True)
    try:
        rows = con.execute(
            "SELECT table_name FROM information_schema.tables ORDER BY table_name"
        ).fetchall()
        return [r[0] for r in rows]
    finally:
        con.close()


__all__ = ["FACT_TABLE", "build_database", "query", "table_names"]
