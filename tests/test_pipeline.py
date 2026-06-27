"""End-to-end pipeline tests.

These run the whole ingest -> transform -> validate -> load -> analyze flow with
all artefact paths redirected into a temp dir, so the suite stays hermetic and
never touches the committed sample/reports. No network is used.
"""

from __future__ import annotations

import pytest

from data_pipeline import config, pipeline


@pytest.fixture
def redirect_paths(monkeypatch, tmp_path):
    """Point every pipeline artefact path at an isolated temp directory."""
    monkeypatch.setattr(config, "RAW_SAMPLE_PATH", tmp_path / "raw.csv")
    monkeypatch.setattr(config, "DUCKDB_PATH", tmp_path / "ped.duckdb")
    monkeypatch.setattr(config, "CLEAN_PARQUET_PATH", tmp_path / "clean.parquet")
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    return tmp_path


def test_full_run_produces_all_artefacts(redirect_paths) -> None:
    result = pipeline.run(source="sample")

    assert result["validation_ok"] is True
    assert result["clean_rows"] > 0
    assert result["clean_rows"] == result["raw_rows"] - result["rows_dropped"]

    # Warehouse + parquet + 3 charts all exist.
    assert (redirect_paths / "ped.duckdb").exists()
    assert (redirect_paths / "clean.parquet").exists()
    charts = list((redirect_paths / "reports").glob("*.png"))
    assert {c.name for c in charts} == {
        "hourly_profile.png",
        "top_sensors.png",
        "weekday_hour_heatmap.png",
    }


def test_run_is_reproducible(redirect_paths) -> None:
    first = pipeline.run(source="sample")
    second = pipeline.run(source="sample", regenerate=True)
    assert first["clean_rows"] == second["clean_rows"]
    assert first["rows_dropped"] == second["rows_dropped"]


def test_cli_main_returns_zero(redirect_paths, capsys) -> None:
    code = pipeline.main(["--source", "sample"])
    assert code == 0
    out = capsys.readouterr().out
    assert "Pipeline complete" in out


def test_cli_parser_defaults() -> None:
    args = pipeline.build_parser().parse_args([])
    assert args.source == "sample"
    assert args.regenerate is False
