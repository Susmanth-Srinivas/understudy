"""Small helpers shared by the jobs: date ranges, CLI arguments and reports."""

import argparse
import json
import os
from datetime import date, timedelta

from pipeline import config


def date_range(start: str, days: int) -> list[str]:
    """Return `days` dates as YYYY-MM-DD strings, starting at `start`."""
    first = date.fromisoformat(start)
    return [(first + timedelta(days=i)).isoformat() for i in range(days)]


def parse_date_args() -> list[str]:
    """Read --start and --days from the command line and return the dates."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True, help="first day, YYYY-MM-DD")
    parser.add_argument("--days", type=int, default=1)
    args = parser.parse_args()
    return date_range(args.start, args.days)


def write_report(name: str, report: dict) -> None:
    """Save a job's row counts as JSON so every number can be traced to a run."""
    os.makedirs(config.REPORT_DIR, exist_ok=True)
    path = os.path.join(config.REPORT_DIR, f"{name}.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"{name} report: {json.dumps(report)}")
