"""Phase 1 exploratory analysis: dataset shape, balance, coverage, signals."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data_loader import _sql_quote, connect, dataset_summary, find_csv


def _read(sql: str) -> pd.DataFrame:
    con = connect()
    try:
        return con.execute(sql).fetchdf()
    finally:
        con.close()


def main() -> None:
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    if not (config.CLEAN_DIR / "phone_accel.parquet").exists():
        raise SystemExit("Clean Parquet files not found. Run scripts/download_data.py first.")

    # ------------------------------------------------------------------
    # Row counts, labels, and missingness
    # ------------------------------------------------------------------
    class_parts = []
    for key in config.SENSOR_SPECS:
        path = config.CLEAN_DIR / f"{key}.parquet"
        if not path.exists():
            continue
        df = _read(
            f"""
            SELECT scope, sensor, activity, label, COUNT(*) AS rows
            FROM read_parquet({_sql_quote(path)})
            GROUP BY 1, 2, 3, 4
            """
        )
        df["sensor_key"] = key
        class_parts.append(df)
    class_counts = pd.concat(class_parts, ignore_index=True)
    class_counts.to_csv(config.TABLE_DIR / "class_counts.csv", index=False)
    dataset_summary().to_csv(config.TABLE_DIR / "dataset_summary.csv", index=False)

    raw_path = find_csv("Phones_accelerometer.csv")
    raw_summary = _read(
        f"""
        SELECT
            COUNT(*) AS raw_rows,
            COUNT(*) FILTER (WHERE x IS NULL OR y IS NULL OR z IS NULL) AS missing_xyz,
            COUNT(*) FILTER (WHERE gt IS NULL OR lower(trim(CAST(gt AS VARCHAR))) IN ('null', '')) AS null_label_rows,
            COUNT(DISTINCT "User") AS users,
            COUNT(DISTINCT "Device") AS devices
        FROM read_csv_auto({_sql_quote(raw_path)}, header=true, ignore_errors=true)
        """
    )
    raw_labels = _read(
        f"""
        SELECT lower(trim(CAST(gt AS VARCHAR))) AS gt, COUNT(*) AS rows
        FROM read_csv_auto({_sql_quote(raw_path)}, header=true, ignore_errors=true)
        GROUP BY 1
        ORDER BY rows DESC
        """
    )
    raw_summary.to_csv(config.TABLE_DIR / "raw_phone_accel_summary.csv", index=False)
    raw_labels.to_csv(config.TABLE_DIR / "raw_phone_accel_label_counts.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    order = ["sitting", "standing", "walking", "stairsup", "stairsdown", "biking"]
    phone = class_counts[
        (class_counts["scope"] == "phone") & (class_counts["sensor_key"] == "phone_accel")
    ].groupby("activity", as_index=False)["rows"].sum()
    phone["activity"] = pd.Categorical(phone["activity"], categories=order, ordered=True)
    phone = phone.sort_values("activity")
    colors = ["#4C72B0" if a in ("sitting", "standing") else "#DD8452" for a in phone["activity"].astype(str)]
    ax.bar(phone["activity"].astype(str), phone["rows"], color=colors)
    ax.set_ylabel("cleaned raw samples")
    ax.set_title("Activity coverage in the cleaned phone data")
    ax.tick_params(axis="x", rotation=20)
    for i, value in enumerate(phone["rows"]):
        ax.text(i, value, f"{value/1e6:.1f}M" if value > 1e6 else f"{value/1e3:.0f}k", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "class_balance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # User x device coverage
    # ------------------------------------------------------------------
    coverage = _read(
        f"""
        SELECT user, device_family, device, COUNT(*) AS rows
        FROM read_parquet({_sql_quote(config.CLEAN_DIR / 'phone_accel.parquet')})
        GROUP BY 1, 2, 3
        """
    )
    coverage.to_csv(config.TABLE_DIR / "user_device_coverage.csv", index=False)
    pivot = coverage.pivot_table(index="user", columns="device_family", values="rows", aggfunc="sum", fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(
        np.log10(pivot.replace(0, np.nan)),
        annot=pivot.map(lambda v: f"{v/1e3:.0f}k" if v else "0"),
        fmt="",
        cmap="viridis",
        cbar_kws={"label": "log10(rows)"},
        ax=ax,
    )
    ax.set_title("Phone coverage by user and device family")
    ax.set_xlabel("device family")
    ax.set_ylabel("user")
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "user_device_coverage.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Sampling intervals (sampled for speed)
    # ------------------------------------------------------------------
    sampling_parts = []
    for key in config.SENSOR_SPECS:
        path = config.CLEAN_DIR / f"{key}.parquet"
        if not path.exists():
            continue
        df = _read(
            f"""
            WITH s AS (
                SELECT device, creation_time
                FROM read_parquet({_sql_quote(path)})
                USING SAMPLE 500000 ROWS
            ),
            d AS (
                SELECT device, creation_time - lag(creation_time) OVER (PARTITION BY device ORDER BY creation_time) AS dt
                FROM s
            )
            SELECT device,
                   median(dt) / 1000.0 AS median_us,
                   quantile_cont(dt, 0.95) / 1000.0 AS p95_us,
                   COUNT(*) AS samples
            FROM d WHERE dt > 0
            GROUP BY 1
            """
        )
        df["sensor_key"] = key
        sampling_parts.append(df)
    sampling = pd.concat(sampling_parts, ignore_index=True)
    sampling.to_csv(config.TABLE_DIR / "sampling_intervals.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.barplot(data=sampling, x="device", y="median_us", hue="sensor_key", ax=ax)
    ax.set_ylabel("median sampling interval (microseconds)")
    ax.set_title("Sampling intervals differ across devices and sensors")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "sampling_intervals.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Signal magnitude by activity
    # ------------------------------------------------------------------
    mag_sample = _read(
        f"""
        SELECT activity, sqrt(x*x + y*y + z*z) AS magnitude
        FROM read_parquet({_sql_quote(config.CLEAN_DIR / 'phone_accel.parquet')})
        USING SAMPLE 200000 ROWS
        """
    )
    fig, ax = plt.subplots(figsize=(10, 4.5))
    order_present = [a for a in order if a in set(mag_sample["activity"])]
    sns.boxplot(data=mag_sample, x="activity", y="magnitude", order=order_present, ax=ax, showfliers=False)
    ax.set_title("Phone accelerometer magnitude by activity")
    ax.set_ylabel("|a| (m/s²)")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "magnitude_by_activity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Example waveform
    # ------------------------------------------------------------------
    example = _read(
        f"""
        SELECT creation_time, x, y, z
        FROM read_parquet({_sql_quote(config.CLEAN_DIR / 'phone_accel.parquet')})
        WHERE user = 'a' AND activity = 'walking'
        ORDER BY creation_time
        LIMIT 600
        """
    )
    if len(example) > 10:
        t = (example["creation_time"] - example["creation_time"].iloc[0]) / 1e9
        fig, ax = plt.subplots(figsize=(10, 4))
        for axis in ("x", "y", "z"):
            ax.plot(t, example[axis], label=axis, linewidth=0.9)
        ax.set_xlabel("seconds from window start")
        ax.set_ylabel("acceleration (m/s²)")
        ax.set_title("Example phone accelerometer waveform (user a, walking)")
        ax.legend(ncol=3)
        fig.tight_layout()
        fig.savefig(config.FIGURE_DIR / "example_waveform.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    print("EDA summary")
    print(raw_summary.to_string(index=False))
    print("\nRaw label counts")
    print(raw_labels.to_string(index=False))
    print("\nSampling intervals (microseconds)")
    print(sampling.to_string(index=False))
    print(f"\nFigures written to {config.FIGURE_DIR}")


if __name__ == "__main__":
    main()
