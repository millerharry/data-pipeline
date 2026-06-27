"""Central configuration: filesystem paths and dataset schema constants.

Keeping paths and the *true* upstream schema in one place means every stage of
the pipeline (ingest/transform/load/analyze) agrees on column names and on where
artefacts live, which keeps the rest of the code free of magic strings.
"""

from __future__ import annotations

from pathlib import Path

# --- Filesystem layout -------------------------------------------------------
# Resolve everything relative to the repository root so the pipeline runs the
# same way from the Makefile, a notebook, or pytest regardless of CWD.
PACKAGE_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = PACKAGE_DIR.parent.parent

DATA_DIR: Path = REPO_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
REPORTS_DIR: Path = REPO_ROOT / "reports"

RAW_SAMPLE_PATH: Path = RAW_DIR / "pedestrian_counts_sample.csv"
CLEAN_PARQUET_PATH: Path = PROCESSED_DIR / "pedestrian_counts_clean.parquet"
DUCKDB_PATH: Path = PROCESSED_DIR / "pedestrian.duckdb"

# --- Upstream dataset --------------------------------------------------------
# City of Melbourne "Pedestrian Counting System - Monthly (counts per hour)".
# Auth-free Socrata endpoint. Only used by the optional `--source remote` path;
# the committed sample lets everything run fully offline.
SOCRATA_RESOURCE_ID: str = "b2ak-trbp"
SOCRATA_ENDPOINT: str = (
    f"https://data.melbourne.vic.gov.au/resource/{SOCRATA_RESOURCE_ID}.csv"
)

# Exact column names as published upstream (CamelCase with underscores).
RAW_COLUMNS: tuple[str, ...] = (
    "ID",
    "Date_Time",
    "Year",
    "Month",
    "Mdate",
    "Day",
    "Time",
    "Sensor_ID",
    "Sensor_Name",
    "Hourly_Counts",
)

# Upstream renders timestamps like "November 01, 2009 12:00:00 AM".
RAW_DATETIME_FORMAT: str = "%B %d, %Y %I:%M:%S %p"

__all__ = [
    "CLEAN_PARQUET_PATH",
    "DATA_DIR",
    "DUCKDB_PATH",
    "PROCESSED_DIR",
    "RAW_COLUMNS",
    "RAW_DATETIME_FORMAT",
    "RAW_DIR",
    "RAW_SAMPLE_PATH",
    "REPORTS_DIR",
    "REPO_ROOT",
    "SOCRATA_ENDPOINT",
    "SOCRATA_RESOURCE_ID",
]
