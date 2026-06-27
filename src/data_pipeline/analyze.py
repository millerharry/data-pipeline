"""Stage 4 - analyze / report.

Reads the aggregate tables back out of the DuckDB warehouse and renders three
clear, self-contained charts to ``reports/``.

Charts are built with Matplotlib's **object-oriented** ``Figure`` API and an
explicit Agg canvas rather than the global ``pyplot`` state machine. That keeps
the module headless-safe (CI, servers, ``make pipeline``) *without* mutating any
global backend - so importing this module never interferes with a notebook's
inline plotting.

Charts produced:
  1. ``hourly_profile.png``       - avg foot-traffic by hour, weekday vs weekend
  2. ``top_sensors.png``          - the 10 busiest sensor locations
  3. ``weekday_hour_heatmap.png`` - avg counts across day-of-week x hour
"""

from __future__ import annotations

from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from . import config, load

_WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                  "Saturday", "Sunday"]
_TEAL = "#2a9d8f"
_SAVE_DPI = 110


def _new_figure(width: float, height: float) -> tuple[Figure, Axes]:
    """Create a standalone Figure + Axes backed by an Agg canvas."""
    fig = Figure(figsize=(width, height), dpi=_SAVE_DPI)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    return fig, ax


def _finalise(ax: Axes) -> None:
    """Apply consistent, minimal chart styling to an axis."""
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=_SAVE_DPI, bbox_inches="tight")
    return path


def plot_hourly_profile(db_path: Path | None = None,
                        out_dir: Path | None = None) -> Path:
    """Line chart: average pedestrians per hour, weekday vs weekend."""
    out_dir = out_dir or config.REPORTS_DIR
    df = load.query("SELECT * FROM agg_hourly_profile", db_path)
    fig, ax = _new_figure(9, 5)
    for day_type, sub in df.groupby("day_type"):
        sub = sub.sort_values("hour")
        ax.plot(sub["hour"], sub["avg_count"], marker="o", markersize=4, label=day_type)
    ax.set_title("Melbourne foot-traffic by hour of day", fontweight="bold")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Average pedestrians / hour")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(title="Day type")
    _finalise(ax)
    return _save(fig, out_dir / "hourly_profile.png")


def plot_top_sensors(db_path: Path | None = None,
                    out_dir: Path | None = None, top_n: int = 10) -> Path:
    """Horizontal bar chart: busiest sensor locations by total foot-traffic."""
    out_dir = out_dir or config.REPORTS_DIR
    df = load.query(
        f"SELECT sensor_name, total_count FROM agg_sensor_totals "
        f"ORDER BY total_count DESC LIMIT {top_n}",
        db_path,
    )
    df = df.iloc[::-1]  # largest at top after barh
    fig, ax = _new_figure(9, 5.5)
    ax.barh(df["sensor_name"], df["total_count"] / 1_000, color=_TEAL)
    ax.set_title(f"Top {top_n} busiest pedestrian sensors", fontweight="bold")
    ax.set_xlabel("Total pedestrians (thousands)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return _save(fig, out_dir / "top_sensors.png")


def plot_weekday_hour_heatmap(db_path: Path | None = None,
                             out_dir: Path | None = None) -> Path:
    """Heatmap: average counts across day-of-week (rows) x hour (cols)."""
    out_dir = out_dir or config.REPORTS_DIR
    df = load.query(
        f"""
        SELECT day, hour, AVG(hourly_counts) AS avg_count
        FROM {load.FACT_TABLE}
        GROUP BY day, hour
        """,
        db_path,
    )
    pivot = (
        df.pivot(index="day", columns="hour", values="avg_count")
        .reindex(_WEEKDAY_ORDER)
    )

    fig, ax = _new_figure(11, 4.5)
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="magma", origin="upper")
    ax.set_title("Average foot-traffic: day of week x hour", fontweight="bold")
    ax.set_xlabel("Hour of day")
    ax.set_yticks(range(len(_WEEKDAY_ORDER)), _WEEKDAY_ORDER)
    ax.set_xticks(range(0, 24, 2), [str(h) for h in range(0, 24, 2)])
    fig.colorbar(im, ax=ax, label="Avg pedestrians / hour", shrink=0.85)
    fig.tight_layout()
    return _save(fig, out_dir / "weekday_hour_heatmap.png")


def generate_all(db_path: Path | None = None,
                out_dir: Path | None = None) -> list[Path]:
    """Render every chart and return the list of written file paths."""
    out_dir = out_dir or config.REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_hourly_profile(db_path, out_dir),
        plot_top_sensors(db_path, out_dir),
        plot_weekday_hour_heatmap(db_path, out_dir),
    ]


__all__ = [
    "generate_all",
    "plot_hourly_profile",
    "plot_top_sensors",
    "plot_weekday_hour_heatmap",
]
