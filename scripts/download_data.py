"""Download the UCI HHAR archive, extract it, and build clean Parquet files."""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data_loader import clean_all_sensors, dataset_summary, ensure_directories, extract_archives

URL = "https://archive.ics.uci.edu/static/public/344/heterogeneity+activity+recognition.zip"


def download(url: str = URL, destination: Path | None = None, force: bool = False) -> Path:
    ensure_directories()
    destination = destination or config.RAW_DIR / "hhar.zip"
    if destination.exists() and destination.stat().st_size > 100_000_000 and not force:
        print(f"[download] already present: {destination} ({destination.stat().st_size / 1e6:.1f} MB)")
        return destination

    print(f"[download] {url}")
    with urllib.request.urlopen(url) as response, open(destination, "wb") as fh:
        total = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        while True:
            chunk = response.read(8 * 1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = 100 * downloaded / total
                print(f"\r[download] {pct:5.1f}%  {downloaded / 1e6:.0f}/{total / 1e6:.0f} MB", end="")
            else:
                print(f"\r[download] {downloaded / 1e6:.0f} MB", end="")
    print()
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Re-download and re-extract")
    parser.add_argument("--skip-clean", action="store_true", help="Only download and extract")
    args = parser.parse_args()

    zip_path = download(force=args.force)
    extract_archives(zip_path, overwrite=args.force)
    print("[download] extraction complete")

    if not args.skip_clean:
        clean_all_sensors(overwrite=args.force)
        summary = dataset_summary()
        config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
        summary.to_csv(config.TABLE_DIR / "dataset_summary.csv", index=False)
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
