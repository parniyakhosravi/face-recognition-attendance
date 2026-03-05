"""
attendance_logger.py

Handles all CSV read/write operations for the attendance system.
Enforces one record per person per day and exposes aggregation
utilities for reporting and visualization.
"""

import csv
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd


ATTENDANCE_FILE = Path("attendance.csv")
CSV_FIELDNAMES = ["name", "date", "time", "status"]


class AttendanceLogger:
    def __init__(self, csv_path: Path = ATTENDANCE_FILE) -> None:
        self._path = csv_path
        self._marked_today: set[str] = set()
        self._ensure_file()

    def _ensure_file(self) -> None:
        if not self._path.exists():
            with open(self._path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
                writer.writeheader()

    def _today_str(self) -> str:
        return date.today().isoformat()

    def _now_str(self) -> str:
        return datetime.now().strftime("%H:%M:%S")

    def mark(self, name: str) -> bool:
        """
        Record attendance for `name` if not already marked today.
        Returns True if a new record was written, False if duplicate.
        """
        if name in self._marked_today:
            return False

        today = self._today_str()

        # Guard against duplicate across process restarts
        if self._already_marked(name, today):
            self._marked_today.add(name)
            return False

        with open(self._path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
            writer.writerow({
                "name": name,
                "date": today,
                "time": self._now_str(),
                "status": "present",
            })

        self._marked_today.add(name)
        return True

    def _already_marked(self, name: str, today: str) -> bool:
        try:
            df = pd.read_csv(self._path)
            if df.empty:
                return False
            return not df[(df["name"] == name) & (df["date"] == today)].empty
        except Exception:
            return False

    def load_dataframe(self) -> pd.DataFrame:
        df = pd.read_csv(self._path)
        if df.empty:
            return df
        df["date"] = pd.to_datetime(df["date"]).dt.date
        return df

    def daily_summary(self, target_date: date | None = None) -> pd.DataFrame:
        target = target_date or date.today()
        df = self.load_dataframe()
        if df.empty:
            return pd.DataFrame(columns=CSV_FIELDNAMES)
        return df[df["date"] == target].sort_values("time")

    def attendance_stats(self, days: int = 30) -> pd.DataFrame:
        """Returns per-person attendance count over the last `days` days."""
        df = self.load_dataframe()
        if df.empty:
            return pd.DataFrame(columns=["name", "days_present"])
        cutoff = date.today() - timedelta(days=days)
        recent = df[df["date"] >= cutoff]
        return (
            recent.groupby("name")
            .size()
            .reset_index(name="days_present")
            .sort_values("days_present", ascending=False)
        )

    def daily_counts(self, days: int = 30) -> pd.DataFrame:
        """Returns per-day total attendance count over the last `days` days."""
        df = self.load_dataframe()
        if df.empty:
            return pd.DataFrame(columns=["date", "count"])
        cutoff = date.today() - timedelta(days=days)
        recent = df[df["date"] >= cutoff]
        return (
            recent.groupby("date")
            .size()
            .reset_index(name="count")
            .sort_values("date")
        )
