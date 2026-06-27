"""Melbourne pedestrian foot-traffic data pipeline.

A small, reproducible ETL + analysis pipeline built around the City of
Melbourne's *Pedestrian Counting System* open dataset:

    ingest -> transform/clean -> validate -> load (DuckDB) -> analyze (charts)

The package is import-safe and side-effect free: importing it does no I/O.
"""

from __future__ import annotations

__version__ = "0.1.0"
__author__ = "Harry Miller"

__all__ = ["__author__", "__version__"]
