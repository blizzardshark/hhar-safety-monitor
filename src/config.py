"""Project-wide constants and paths.

Keeping these values in one place means the notebooks and command-line scripts
cannot silently disagree about window sizes, labels, or output locations.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
EXTRACT_DIR = RAW_DIR / "activity"
PROCESSED_DIR = DATA_DIR / "processed"
CLEAN_DIR = PROCESSED_DIR / "clean"
TMP_DIR = DATA_DIR / "tmp"

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
TABLE_DIR = REPORT_DIR / "tables"

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

SENSOR_SPECS = {
    "phone_accel": {
        "filename": "Phones_accelerometer.csv",
        "scope": "phone",
        "sensor": "accelerometer",
        "prefix": "acc",
    },
    "phone_gyro": {
        "filename": "Phones_gyroscope.csv",
        "scope": "phone",
        "sensor": "gyroscope",
        "prefix": "gyro",
    },
    "watch_accel": {
        "filename": "Watch_accelerometer.csv",
        "scope": "watch",
        "sensor": "accelerometer",
        "prefix": "acc",
    },
    "watch_gyro": {
        "filename": "Watch_gyroscope.csv",
        "scope": "watch",
        "sensor": "gyroscope",
        "prefix": "gyro",
    },
}

# HHAR activity labels. They are normalised to these six names during loading.
ACTIVITIES = ["biking", "sitting", "standing", "walking", "stairsup", "stairsdown"]

ACTIVITY_TO_STATE = {
    "biking": "active",
    "walking": "active",
    "stairsup": "active",
    "stairsdown": "active",
    "sitting": "sedentary",
    "standing": "sedentary",
}

STATE_TO_INT = {"sedentary": 0, "active": 1}

# ---------------------------------------------------------------------------
# Windowing / feature extraction
# ---------------------------------------------------------------------------

WINDOW_SECONDS = 5.0
WINDOW_STEP_SECONDS = 2.5
MIN_SAMPLES_PER_WINDOW = 50
MIN_WINDOW_DURATION_SECONDS = 2.0
SESSION_GAP_SECONDS = 2.0

# Spectral features are computed on a uniform grid because phone and watch
# sampling rates differ across devices.
SPECTRAL_RESAMPLE_HZ = 50.0

# ---------------------------------------------------------------------------
# Modelling
# ---------------------------------------------------------------------------

TEST_USER_FRACTION = 0.25
N_CV_SPLITS = 3

METADATA_COLUMNS = [
    "user",
    "model",
    "device",
    "device_family",
    "scope",
    "activity",
    "label",
    "window_start_ns",
    "n_samples_acc",
    "n_samples_gyro",
    "duration_acc",
    "duration_gyro",
    "median_dt_acc",
    "median_dt_gyro",
    "max_gap_acc",
    "max_gap_gyro",
    "missing_ratio_acc",
    "missing_ratio_gyro",
]

# These prefixes are excluded from the model feature matrix.
NON_FEATURE_PREFIXES = ("n_samples_", "duration_", "median_dt_", "max_gap_", "missing_ratio_")
