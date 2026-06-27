"""Pipeline orchestration + CLI.

Wires the four stages together into a single reproducible run:

    ingest -> transform/clean -> validate -> load (DuckDB) -> analyze (charts)

Run the whole thing with ``python -m data_pipeline.pipeline`` (or ``make
pipeline``). Individual stages are exposed as subcommands for debugging.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import analyze, config, ingest, load, transform, validate


def _log(msg: str) -> None:
    print(f"[data-pipeline] {msg}", file=sys.stderr)


def run_ingest(source: str = "sample", *, regenerate: bool = False) -> pd.DataFrame:
    """Obtain the raw frame from the committed sample or the remote API."""
    if source == "remote":
        _log("ingest: downloading from City of Melbourne Socrata API ...")
        return ingest.download_remote()

    if regenerate or not config.RAW_SAMPLE_PATH.exists():
        n = ingest.write_sample()
        _log(f"ingest: wrote synthetic sample ({n} rows) -> "
             f"{_display_path(config.RAW_SAMPLE_PATH)}")
    raw = ingest.load_raw()
    _log(f"ingest: loaded {len(raw)} raw rows")
    return raw


def run(source: str = "sample", *, regenerate: bool = False) -> dict[str, object]:
    """Execute the full pipeline end to end.

    Returns a small dict of run metadata (row counts, artefact paths) that is
    handy for tests and for printing a final summary.
    """
    raw = run_ingest(source, regenerate=regenerate)

    clean_df = transform.clean(raw)
    _log(
        f"transform: cleaned to {len(clean_df)} rows "
        f"(dropped {clean_df.attrs.get('rows_dropped', 0)})"
    )

    report = validate.validate_clean(clean_df)
    _log("validate:\n" + _indent(report.summary()))
    report.raise_for_status()

    db_path = load.build_database(clean_df)
    _log(f"load: built DuckDB warehouse -> {_display_path(db_path)} "
         f"({len(load.table_names(db_path))} tables/views)")
    _log(f"load: exported clean fact table -> {config.CLEAN_PARQUET_PATH.name}")

    charts = analyze.generate_all(db_path)
    _log("analyze: wrote charts -> " + ", ".join(p.name for p in charts))

    return {
        "raw_rows": len(raw),
        "clean_rows": len(clean_df),
        "rows_dropped": clean_df.attrs.get("rows_dropped", 0),
        "validation_ok": report.ok,
        "db_path": db_path,
        "charts": charts,
    }


def _indent(text: str, prefix: str = "    ") -> str:
    return "\n".join(prefix + line for line in text.splitlines())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="data-pipeline",
        description="Melbourne pedestrian foot-traffic pipeline (ingest->transform->load->report).",
    )
    parser.add_argument(
        "--source",
        choices=("sample", "remote"),
        default="sample",
        help="'sample' uses the committed offline data; 'remote' hits the live API.",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate the synthetic sample CSV before running.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        result = run(args.source, regenerate=args.regenerate)
    except validate.DataQualityError as exc:
        _log(f"FAILED: {exc}")
        return 1

    print(
        "\nPipeline complete:\n"
        f"  raw rows      : {result['raw_rows']}\n"
        f"  clean rows    : {result['clean_rows']} "
        f"(dropped {result['rows_dropped']})\n"
        f"  validation    : {'PASS' if result['validation_ok'] else 'FAIL'}\n"
        f"  warehouse     : {_display_path(Path(result['db_path']))}\n"
        f"  charts        : {_display_path(config.REPORTS_DIR)}"
    )
    return 0


def _display_path(path: Path) -> str:
    """Render ``path`` relative to the repo root when possible, else absolute."""
    try:
        return str(path.relative_to(config.REPO_ROOT))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
