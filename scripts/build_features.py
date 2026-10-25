"""Build window-level features for HHAR."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data_loader import available_users, clean_all_sensors, ensure_directories, extract_archives
from src.features import build_all_features, feature_columns, save_raw_accel_windows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", nargs="*", default=None, help="Optional list of users (e.g. a b c)")
    parser.add_argument("--skip-clean", action="store_true", help="Reuse cleaned Parquet files")
    parser.add_argument("--no-raw-samples", action="store_true", help="Skip raw rotation windows")
    parser.add_argument("--raw-sample-users", nargs="*", default=None)
    args = parser.parse_args()

    ensure_directories()
    if not args.skip_clean:
        if not list(config.EXTRACT_DIR.rglob("Phones_accelerometer.csv")):
            extract_archives()
        clean_all_sensors()

    users = args.users
    frame = build_all_features(users=users)
    if frame.empty:
        raise SystemExit("No features were produced.")

    cols = feature_columns(frame)
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.TABLE_DIR / "feature_columns.json", "w") as fh:
        json.dump(cols, fh, indent=2)

    if not args.no_raw_samples:
        sample_users = args.raw_sample_users or available_users()
        save_raw_accel_windows(sample_users, n_per_user=250)

    print(f"[features] done: {len(frame):,} windows, {len(cols)} features")
    print(frame.groupby(["scope", "label"]).size().to_string())


if __name__ == "__main__":
    main()
