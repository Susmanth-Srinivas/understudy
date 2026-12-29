"""Download GH Archive hourly files for a range of days.

GH Archive publishes one gzipped JSON file per hour with every public GitHub
event. Files are saved as RAW_DIR/<date>/<date>-<hour>.json.gz.

Usage: python -m pipeline.download --start 2026-12-01 --days 7
"""

import os
import urllib.request

from pipeline import config
from pipeline.dates import parse_date_args, write_report


def download_day(day: str) -> int:
    """Download the 24 hourly files for one day. Returns how many were new."""
    day_dir = os.path.join(config.RAW_DIR, day)
    os.makedirs(day_dir, exist_ok=True)

    new_files = 0
    for hour in range(24):
        name = f"{day}-{hour}.json.gz"
        target = os.path.join(day_dir, name)
        if os.path.exists(target):
            continue  # already downloaded, so a rerun costs nothing

        # Download to a temp name first so a failed download never leaves a
        # half written file that Spark would later try to read.
        temp = target + ".part"
        urllib.request.urlretrieve(f"{config.GHARCHIVE_URL}/{name}", temp)
        os.rename(temp, target)
        new_files += 1
    return new_files


def main() -> None:
    days = parse_date_args()
    new_files = 0
    for day in days:
        new_files += download_day(day)
        print(f"{day}: done")

    total_bytes = 0
    for day in days:
        day_dir = os.path.join(config.RAW_DIR, day)
        for name in os.listdir(day_dir):
            total_bytes += os.path.getsize(os.path.join(day_dir, name))

    write_report(
        "download",
        {
            "days": days,
            "new_files": new_files,
            "total_files": len(days) * 24,
            "total_megabytes": round(total_bytes / 1_000_000, 1),
        },
    )


if __name__ == "__main__":
    main()
