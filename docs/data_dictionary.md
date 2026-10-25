# Data Dictionary

## Raw HHAR files

| Column | Type | Meaning |
|---|---|---|
| `Index` | integer | Row index inside the original recording |
| `Arrival_Time` | integer | Phone/watch receive time in milliseconds |
| `Creation_Time` | integer | Sensor creation time in nanoseconds |
| `x`, `y`, `z` | float | Accelerometer (m/s²) or gyroscope (rad/s) axis values |
| `User` | string | Participant identifier (`a`–`i`) |
| `Model` | string | Device family (`nexus4`, `s3`, `s3mini`, `samsungold`, `gear`, `lgwatch`) |
| `Device` | string | Physical device identifier (e.g. `nexus4_1`) |
| `gt` | string | Ground-truth activity: `bike`, `sit`, `stand`, `walk`, `stairsup`, `stairsdown`, `null` |

The six real activities are normalised to lower-case full names:

| Raw label | Normalised |
|---|---|
| `bike` | `biking` |
| `sit` | `sitting` |
| `stand` | `standing` |
| `walk` | `walking` |
| `stairsup` | `stairsup` |
| `stairsdown` | `stairsdown` |

`null` rows are excluded from supervised learning.

## Cleaned Parquet files

Each file is written to `data/processed/clean/<sensor_key>.parquet`:

| Column | Meaning |
|---|---|
| `sample_index` | Original row index |
| `arrival_time` | Receive time |
| `creation_time` | Sensor timestamp in nanoseconds |
| `x`, `y`, `z` | Sensor axes |
| `user` | Participant |
| `model` | Device family |
| `device` | Physical device |
| `activity` | Normalised six-class activity |
| `device_family` | Group used for device holdout |
| `scope` | `phone` or `watch` |
| `sensor` | `accelerometer` or `gyroscope` |
| `label` | `active` or `sedentary` |
| `label_int` | 0 = sedentary, 1 = active |

## Feature table

`data/processed/features_all.parquet` has one row per 5-second window and 147 columns:

- 14 metadata columns,
- 5 gyroscope quality columns,
- 128 model features (64 accelerometer, 64 gyroscope).

### Metadata

| Column | Meaning |
|---|---|
| `user`, `model`, `device`, `device_family`, `scope` | Group identifiers |
| `activity`, `label` | Six-class and binary targets |
| `window_start_ns` | Absolute window anchor in nanoseconds |
| `session_number` | Session index within a recording (not a model feature) |
| `n_samples_acc`, `n_samples_gyro` | Samples in the window |
| `duration_acc`, `duration_gyro` | Window duration in seconds |
| `median_dt_acc`, `median_dt_gyro` | Median sampling interval |
| `max_gap_acc`, `max_gap_gyro` | Largest gap inside the window |
| `missing_ratio_acc`, `missing_ratio_gyro` | Estimated missing-sample fraction |

### Feature naming

Features follow:

```text
{acc|gyro}_{x|y|z|mag}_{statistic}
```

Examples:

- `acc_x_mean` — mean accelerometer x
- `acc_mag_std` — standard deviation of acceleration magnitude
- `gyro_y_iqr` — interquartile range of gyroscope y
- `acc_mag_rollmean_max` — maximum causal 1-second rolling mean of magnitude
- `gyro_x_spec_entropy` — spectral entropy of gyroscope x

Feature groups:

| Group | Examples | Purpose |
|---|---|---|
| Basic statistics | mean, std, min, max, median, IQR, RMS | Overall motion level and spread |
| Zero-crossing rate | `zcr` | Oscillation frequency proxy |
| Signal magnitude area | `sma` | Total movement intensity |
| Correlations | `corr_xy`, `corr_xz`, `corr_yz` | Axis coupling / orientation information |
| Causal rolling | `rollmean_*`, `rollstd_*` | Short-term dynamics without future leakage |
| Spectral | `dom_freq`, `spec_energy`, `spec_entropy` | Periodicity and signal complexity |

## Target definition

| Binary state | Activities |
|---|---|
| `sedentary` (0) | sitting, standing |
| `active` (1) | walking, stairs up, stairs down, biking |

The positive class is **active** in all precision/recall/F1/ROC/PR metrics.
