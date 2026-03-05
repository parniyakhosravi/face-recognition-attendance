"""
reporter.py

Generates daily attendance reports (CSV + console) and
matplotlib-based attendance visualizations.
"""

from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

from attendance_logger import AttendanceLogger

REPORTS_DIR = Path("reports")


def _ensure_reports_dir() -> Path:
    REPORTS_DIR.mkdir(exist_ok=True)
    return REPORTS_DIR


def generate_daily_report(
    logger: AttendanceLogger,
    target_date: date | None = None,
) -> Path:
    target = target_date or date.today()
    summary = logger.daily_summary(target)

    _ensure_reports_dir()
    report_path = REPORTS_DIR / f"attendance_{target.isoformat()}.csv"
    summary.to_csv(report_path, index=False)

    print(f"\n{'─' * 50}")
    print(f"  Daily Attendance Report — {target.isoformat()}")
    print(f"{'─' * 50}")

    if summary.empty:
        print("  No attendance recorded for this date.")
    else:
        print(f"  Total present: {len(summary)}\n")
        for _, row in summary.iterrows():
            print(f"  {row['name']:<25} {row['time']}")

    print(f"{'─' * 50}")
    print(f"  Saved → {report_path}\n")
    return report_path


def plot_attendance_trend(
    logger: AttendanceLogger,
    days: int = 30,
    output_path: Path | None = None,
) -> Path:
    _ensure_reports_dir()
    save_path = output_path or REPORTS_DIR / "attendance_trend.png"

    daily = logger.daily_counts(days=days)

    fig, ax = plt.subplots(figsize=(12, 5))

    if daily.empty:
        ax.text(0.5, 0.5, "No data available", ha="center", va="center",
                transform=ax.transAxes, fontsize=14, color="gray")
    else:
        dates = pd.to_datetime(daily["date"])
        counts = daily["count"].values

        ax.bar(dates, counts, color="#4C72B0", width=0.6, alpha=0.85, zorder=2)
        ax.plot(dates, counts, color="#DD8452", linewidth=1.8,
                marker="o", markersize=5, zorder=3)

        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, days // 10)))
        fig.autofmt_xdate(rotation=35)

        ax.set_ylim(0, max(counts) + 2)
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=1)

    ax.set_title(f"Attendance Trend — Last {days} Days", fontsize=14, pad=12)
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("People Present", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Trend chart saved → {save_path}")
    return save_path


def plot_per_person_stats(
    logger: AttendanceLogger,
    days: int = 30,
    output_path: Path | None = None,
) -> Path:
    _ensure_reports_dir()
    save_path = output_path or REPORTS_DIR / "attendance_per_person.png"

    stats = logger.attendance_stats(days=days)

    fig, ax = plt.subplots(figsize=(10, max(4, len(stats) * 0.6 + 2)))

    if stats.empty:
        ax.text(0.5, 0.5, "No data available", ha="center", va="center",
                transform=ax.transAxes, fontsize=14, color="gray")
    else:
        colors = plt.cm.Blues(  # type: ignore[attr-defined]
            [0.4 + 0.5 * (i / max(len(stats) - 1, 1))
             for i in range(len(stats))]
        )
        bars = ax.barh(
            stats["name"], stats["days_present"],
            color=colors, edgecolor="white", height=0.6,
        )
        ax.bar_label(bars, padding=4, fontsize=9)
        ax.set_xlim(0, stats["days_present"].max() + 3)
        ax.invert_yaxis()
        ax.grid(axis="x", linestyle="--", alpha=0.5)

    ax.set_title(f"Attendance per Person — Last {days} Days", fontsize=14, pad=12)
    ax.set_xlabel("Days Present", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Per-person chart saved → {save_path}")
    return save_path
