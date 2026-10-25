"""Download, extraction, and memory-safe loading helpers for HHAR.

The raw CSVs contain tens of millions of rows. We use DuckDB to scan them
out-of-core and write compact Parquet files, then pandas for the much smaller
per-user feature-engineering step.
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import duckdb
import pandas as pd

from src import config


def ensure_directories() -> None:
    """Create every directory the pipeline writes to."""
    for path in (
        config.RAW_DIR,
        config.EXTRACT_DIR,
        config.PROCESSED_DIR,
        config.CLEAN_DIR,
        config.TMP_DIR,
        config.MODEL_DIR,
        config.FIGURE_DIR,
        config.TABLE_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def extract_archives(zip_path: Path | None = None, overwrite: bool = False) -> Path:
    """Extract the outer UCI zip and its nested activity-recognition zip.

    The UCI download contains two nested archives: the activity-recognition
    data and a separate "still" orientation experiment. We only need the
    former for this project.
    """
    ensure_directories()
    zip_path = Path(zip_path or config.RAW_DIR / "hhar.zip")
    if not zip_path.exists():
        raise FileNotFoundError(
            f"Could not find {zip_path}. Download it with scripts/download_data.py first."
        )

    activity_csvs = list(config.EXTRACT_DIR.rglob("Phones_accelerometer.csv"))
    if activity_csvs and not overwrite:
        return activity_csvs[0].parent

    with zipfile.ZipFile(zip_path) as outer:
        outer.extractall(config.RAW_DIR)
        nested = [
            config.RAW_DIR / name
            for name in outer.namelist()
            if name.lower().endswith("activity recognition exp.zip")
        ]
        if not nested:
            # Some mirrors unzip the CSVs directly.
            nested = [p for p in config.RAW_DIR.rglob("*.zip") if "activity" in p.name.lower()]

    if not nested:
        raise FileNotFoundError("No 'Activity recognition exp.zip' found inside the download.")

    config.EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    for inner_zip in nested:
        with zipfile.ZipFile(inner_zip) as inner:
            inner.extractall(config.EXTRACT_DIR)

    found = list(config.EXTRACT_DIR.rglob("Phones_accelerometer.csv"))
    if not found:
        raise FileNotFoundError("Extraction finished, but the HHAR CSVs were not found.")
    return found[0].parent


def find_csv(filename: str) -> Path:
    """Find an extracted CSV by filename, tolerating nested folders."""
    for root in (config.EXTRACT_DIR, config.RAW_DIR):
        if root.exists():
            matches = sorted(root.rglob(filename))
            if matches:
                return matches[0]
    raise FileNotFoundError(
        f"{filename} was not found under {config.EXTRACT_DIR}. Run extract_archives() first."
    )


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Create a DuckDB connection configured for a low-memory machine."""
    config.TMP_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:", read_only=read_only)
    con.execute("SET memory_limit='3GB'")
    con.execute(f"SET temp_directory='{config.TMP_DIR.as_posix()}'")
    con.execute("SET threads=8")
    con.execute("SET preserve_insertion_order=false")
    return con


# Activity labels in HHAR are inconsistent across mirrors (spaces, case, etc.).
_ACTIVITY_SQL = """
CASE
    WHEN raw_gt IN ('stairsup', 'stairs up', 'stairs_up', 'upstairs', 'up stairs') THEN 'stairsup'
    WHEN raw_gt IN ('stairsdown', 'stairs down', 'stairs_down', 'downstairs', 'down stairs') THEN 'stairsdown'
    WHEN raw_gt IN ('biking', 'bike', 'cycling') THEN 'biking'
    WHEN raw_gt IN ('sitting', 'sit') THEN 'sitting'
    WHEN raw_gt IN ('standing', 'stand') THEN 'standing'
    WHEN raw_gt IN ('walking', 'walk') THEN 'walking'
    ELSE NULL
END
"""

_DEVICE_FAMILY_SQL = """
CASE
    WHEN lower(device) LIKE 'nexus4%' THEN 'nexus4'
    WHEN lower(device) LIKE 's3mini%' OR lower(device) LIKE '%s3 mini%' THEN 's3mini'
    WHEN lower(device) LIKE 's3%' THEN 's3'
    WHEN lower(device) LIKE 'samsungold%' OR lower(device) LIKE '%s+%' THEN 'samsungold'
    WHEN lower(device) LIKE '%gear%' THEN 'gear'
    WHEN lower(device) LIKE '%watch%' THEN 'lg_watch'
    ELSE 'other'
END
"""


def _sql_quote(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def clean_sensor_file(sensor_key: str, overwrite: bool = False) -> Path:
    """Convert one raw HHAR CSV into a normalised Parquet file.

    The output is sorted by group and time so downstream per-user queries and
    session splitting are deterministic. Only the six activities are kept; the
    HHAR ``null`` class is deliberately excluded from supervised learning.
    """
    spec = config.SENSOR_SPECS[sensor_key]
    csv_path = find_csv(spec["filename"])
    out_path = config.CLEAN_DIR / f"{sensor_key}.parquet"
    if out_path.exists() and not overwrite:
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    csv_literal = _sql_quote(csv_path)
    out_literal = _sql_quote(out_path)
    scope = spec["scope"]
    sensor = spec["sensor"]

    query = f"""
    COPY (
        WITH raw AS (
            SELECT
                TRY_CAST("Index" AS BIGINT) AS sample_index,
                COALESCE(TRY_CAST("Arrival_Time" AS BIGINT), TRY_CAST(TRY_CAST("Arrival_Time" AS DOUBLE) AS BIGINT)) AS arrival_time,
                COALESCE(TRY_CAST("Creation_Time" AS BIGINT), TRY_CAST(TRY_CAST("Creation_Time" AS DOUBLE) AS BIGINT)) AS creation_time,
                TRY_CAST(x AS DOUBLE) AS x,
                TRY_CAST(y AS DOUBLE) AS y,
                TRY_CAST(z AS DOUBLE) AS z,
                CAST("User" AS VARCHAR) AS user,
                CAST("Model" AS VARCHAR) AS model,
                CAST("Device" AS VARCHAR) AS device,
                lower(trim(CAST(gt AS VARCHAR))) AS raw_gt
            FROM read_csv_auto(
                {csv_literal},
                header = true,
                sample_size = 200000,
                ignore_errors = true
            )
        ),
        normalised AS (
            SELECT
                sample_index,
                arrival_time,
                creation_time,
                x, y, z,
                user,
                model,
                device,
                {_ACTIVITY_SQL} AS activity,
                {_DEVICE_FAMILY_SQL} AS device_family,
                {_sql_quote(scope)} AS scope,
                {_sql_quote(sensor)} AS sensor
            FROM raw
            WHERE creation_time IS NOT NULL
              AND x IS NOT NULL
              AND y IS NOT NULL
              AND z IS NOT NULL
        )
        SELECT
            *,
            CASE WHEN activity IN ('biking', 'walking', 'stairsup', 'stairsdown')
                 THEN 'active' ELSE 'sedentary' END AS label,
            CASE WHEN activity IN ('biking', 'walking', 'stairsup', 'stairsdown')
                 THEN 1 ELSE 0 END AS label_int
        FROM normalised
        WHERE activity IS NOT NULL
        ORDER BY user, model, device, activity, creation_time
    ) TO {out_literal} (
        FORMAT PARQUET,
        COMPRESSION ZSTD,
        ROW_GROUP_SIZE 100000,
        OVERWRITE_OR_IGNORE
    );
    """
    con = connect()
    try:
        con.execute("SET preserve_insertion_order=true")
        con.execute(query)
    finally:
        con.close()
    return out_path


def clean_all_sensors(overwrite: bool = False) -> dict[str, Path]:
    """Clean all four HHAR sensor files."""
    outputs = {}
    for key in config.SENSOR_SPECS:
        print(f"[data] cleaning {key} ...", flush=True)
        outputs[key] = clean_sensor_file(key, overwrite=overwrite)
        print(f"[data] wrote {outputs[key]}", flush=True)
    return outputs


def clean_glob(sensor_key: str) -> str:
    return (config.CLEAN_DIR / f"{sensor_key}.parquet").as_posix()


def query_df(sql: str, params: list | None = None) -> pd.DataFrame:
    """Run a read-only SQL query and return a pandas DataFrame."""
    con = connect()
    try:
        return con.execute(sql, params or []).fetchdf()
    finally:
        con.close()


def read_user_sensor_data(sensor_key: str, user: str) -> pd.DataFrame:
    """Read one user's cleaned sensor data, sorted by device and time."""
    path = config.CLEAN_DIR / f"{sensor_key}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Run clean_sensor_file first.")
    con = connect()
    try:
        return con.execute(
            f"""
            SELECT *
            FROM read_parquet({_sql_quote(path)})
            WHERE user = ?
            ORDER BY model, device, activity, creation_time
            """,
            [user],
        ).fetchdf()
    finally:
        con.close()


def available_users() -> list[str]:
    """Return the sorted list of users in the cleaned phone accelerometer file."""
    path = config.CLEAN_DIR / "phone_accel.parquet"
    df = query_df(
        f"SELECT DISTINCT user FROM read_parquet({_sql_quote(path)}) ORDER BY user"
    )
    return df["user"].astype(str).tolist()


def dataset_summary() -> pd.DataFrame:
    """Row counts and basic metadata for the cleaned sensor files."""
    rows = []
    for key in config.SENSOR_SPECS:
        path = config.CLEAN_DIR / f"{key}.parquet"
        if not path.exists():
            continue
        df = query_df(
            f"""
            SELECT
                {_sql_quote(key)} AS sensor_key,
                COUNT(*) AS rows,
                COUNT(DISTINCT user) AS users,
                COUNT(DISTINCT device) AS devices,
                COUNT(DISTINCT activity) AS activities,
                MIN(creation_time) AS min_time_ns,
                MAX(creation_time) AS max_time_ns
            FROM read_parquet({_sql_quote(path)})
            """
        )
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def copy_if_missing(src: Path, dst: Path) -> None:
    """Small convenience used by the download script."""
    if not dst.exists():
        shutil.copy2(src, dst)
