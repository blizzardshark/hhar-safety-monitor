# Placement-Agnostic Safety Monitor

**Author:** Mayank Acharya

Human activity recognition (HAR) with the [UCI HHAR dataset](https://doi.org/10.24432/C5689X). The goal is to classify **active vs. sedentary** states robustly when the user, device, sensor orientation, or available sensors change.

Most HAR tutorials report very high accuracy after a random train/test split. That split leaks information: windows from the same person and recording appear in both sets. This project treats **generalisation as the main result**, not an afterthought.

> **Status:** Complete — reproducible pipeline, robustness matrix, uncertainty analysis, SHAP explanations, reliability checks, and guided notebook/app demos.

## Start here

| If you want to… | Go to |
|---|---|
| See the headline result | [Results](#results) |
| Check reliability and thresholds | [Reliability checks](#reliability-checks-post-hoc) |
| Follow a guided walkthrough | [`notebooks/05_portfolio_demo.ipynb`](notebooks/05_portfolio_demo.ipynb) |
| Try the interactive app | [Interactive demo](#interactive-demo) |
| Understand the pipeline | [`docs/architecture.md`](docs/architecture.md) |
| Prepare to discuss the project | [`docs/interview_guide.md`](docs/interview_guide.md) |
| Check the schema | [`docs/data_dictionary.md`](docs/data_dictionary.md) |
| Reproduce the analysis | [Reproduce](#reproduce) |
| See the intended use and limits | [`reports/model_card.md`](reports/model_card.md) |

---

## Why this project exists

A phone can move from a pocket to a bag, a watch can replace a phone, and sensors drop out. A monitor that only works on the device and placement seen during training is not useful in elder-care or patient-monitoring settings.

HHAR does not contain explicit pocket/purse labels. This project therefore defines placement robustness operationally:

- **unseen users** — group-aware holdout,
- **unseen hardware** — leave-one-device-family-out,
- **different body placement** — train on phones, test on watches,
- **missing sensors** — gyroscope masked at inference,
- **intermittent dropouts** — random feature masking,
- **orientation change** — random 3D rotations of raw accelerometer windows,
- **orientation-invariant ablation** — magnitude/SMA-only model.

The resulting **robustness matrix** is the centrepiece of the project.

---

## Results

### Primary evaluation

The primary model is a Random Forest trained on **17,905 phone windows** from users `a, c, d, e, g, i` and evaluated once on **8,446 windows** from unseen users `b, f, h`. The positive class is `active`.

| Model | Balanced accuracy | Active recall | Sedentary recall | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Dummy majority | 0.500 | 1.000 | 0.000 | 0.500 | 0.671 |
| Decision Tree | 0.9969 | 0.9974 | 0.9964 | 0.9977 | 0.9981 |
| **Random Forest** | **0.9970** | **0.9979** | **0.9960** | **0.9990** | **0.9993** |

The Random Forest made **23 errors in 8,446 windows**: 12 active windows were missed and 11 sedentary windows raised a false alarm. The bootstrap 95% confidence interval for balanced accuracy is **0.9955–0.9982**. Per-user balanced accuracy ranged from 0.9952 to 0.9990.

### Generalisation under shift

The table below is the main result. Each row changes one thing at inference or in the training domain.

| Scenario | n | Balanced accuracy | Active recall | Sedentary recall | What changed |
|---|---:|---:|---:|---:|---|
| Unseen users | 8,446 | 0.9970 | 0.9979 | 0.9960 | Users `b`, `f`, `h` held out |
| Random window split | 6,588 | 0.9990 | 0.9988 | 0.9991 | **Leaky baseline**; same users in train and test |
| Unseen `nexus4` | 9,887 | 0.9992 | 0.9986 | 0.9997 | Whole phone family held out |
| Unseen `s3` | 10,653 | 0.9990 | 0.9991 | 0.9989 | Whole phone family held out |
| Unseen `s3mini` | 5,811 | 0.9990 | 0.9989 | 0.9990 | Whole phone family held out |
| **Phone → watch** | 5,748 | **0.5866** | 0.9977 | **0.1754** | Train on phones, test on watches |
| Gyroscope unavailable | 8,446 | 0.9967 | 0.9981 | 0.9953 | All gyro features masked |
| 30% feature dropout | 8,446 | 0.9602 | 0.9984 | 0.9220 | Random feature values masked per window |
| Magnitude-only, unseen users | 8,446 | 0.9973 | 0.9979 | 0.9968 | Orientation-invariant magnitude/SMA features only |
| **Magnitude-only, phone → watch** | 5,748 | **0.9578** | 0.9972 | 0.9183 | Same ablation, phone-to-watch transfer |

**The headline is not the 0.997.** In-domain performance is close to saturated, and the leaky random split is only 0.002 higher than the grouped split. The meaningful failure appears when the device changes: full-feature phone-to-watch transfer collapses to **0.587** balanced accuracy because the model has learned axis-specific patterns tied to the phone’s coordinate frame. Keeping only magnitude and signal-magnitude-area features recovers **0.958** — evidence that the transfer failure is largely an orientation/placement problem rather than an activity-recognition problem.

### Orientation stress test

| Scenario | n | Balanced accuracy | Active recall | Sedentary recall |
|---|---:|---:|---:|---:|
| Original windows | 490 | 0.9953 | 0.9970 | 0.9935 |
| Randomly rotated windows | 490 | **0.7955** | 1.0000 | 0.5909 |
| Magnitude-only, original | 490 | 0.9920 | 0.9970 | 0.9870 |
| Magnitude-only, rotated | 490 | **0.9920** | 0.9970 | 0.9870 |

A random 3D rotation of the accelerometer axes drops the full model by about **20 percentage points**, while the magnitude-only model is unchanged. The same conclusion appears from two independent tests: axis-aware features are useful in-domain but make the model placement-sensitive.

![Robustness matrix](reports/figures/robustness_matrix.png)

### Where the errors are

| Activity | Windows | Error rate |
|---|---:|---:|
| biking | 1,480 | 0.81% |
| standing | 1,287 | 0.70% |
| sitting | 1,494 | 0.13% |
| walking | 1,641 | 0.00% |
| stairs up | 1,349 | 0.00% |
| stairs down | 1,195 | 0.00% |

Most residual errors are biking and standing windows. Full tables are in `reports/tables/per_activity_errors.csv` and `reports/tables/per_user_confidence_intervals.csv`.

### Reliability checks (post hoc)

These analyses use the saved held-out predictions. They do not retrain the model or change the primary results.

**Threshold trade-off.** The default 0.5 threshold gives 12 false negatives and 11 false positives (23 errors). Selecting a threshold is a product decision:

| Threshold | False negatives | False positives | Total errors | Balanced accuracy |
|---:|---:|---:|---:|---:|
| 0.50 (default) | 12 | 11 | 23 | 0.9970 |
| 0.65 (one low-error setting) | 12 | 7 | **19** | 0.9977 |
| 0.95 (best balanced accuracy) | 17 | 3 | 20 | **0.9980** |

A higher threshold reduces false alarms but misses more active windows. If a missed active window is more costly than a false alarm, 0.95 is not the right default simply because its balanced accuracy is slightly higher. Thresholds 0.65, 0.70, 0.80, and 0.85 each give 19 errors as well; the table shows one representative. At the other extreme, 0.05 gives only 8 false negatives but 190 false positives. This is a descriptive sweep on the test set; choosing a production threshold here would overfit. It should be selected on a separate validation set.

**Temporal smoothing.** A past-only trailing average over consecutive windows was tested within each user/device/activity/session:

| Method | Windows | Errors | Balanced accuracy |
|---|---:|---:|---:|
| Single window | 1 | 23 | 0.9970 |
| Trailing mean | 3 | 15 | 0.9982 |
| Trailing mean | 5 | 7 | 0.9992 |
| Trailing mean | 7 | 2 | 0.9996 |
| Trailing vote | 3 | 17 | 0.9979 |
| Trailing vote | 5 | 11 | 0.9988 |
| Trailing vote | 7 | 3 | 0.9995 |

This is **exploratory** and not used by the app or model. It also groups by the true activity and session metadata, which makes it an offline diagnostic rather than a deployable policy; a real system would have to infer session boundaries. A 7-window trailing estimate adds roughly **15–20 seconds** of history, can blur activity transitions, and was measured on the same small test set. It needs validation on separate users and transition periods before it could be adopted.

**Calibration.** The saved probabilities have Brier score **0.0025**, log loss **0.0408**, and expected calibration error **0.0021**. However, the probabilities are very concentrated at the extremes: 2,406 windows are exactly `0.0` and 5,437 are exactly `1.0`. About 99.4% of windows fall in the first or last probability bin, so the low ECE mostly describes those extremes; the middle bins contain only a handful of windows and are not a stable calibration estimate. The ranking is strong, but a displayed 100% should be treated as a model score, not literal certainty.

![Threshold trade-off](reports/figures/reliability_thresholds.png)
![Temporal smoothing](reports/figures/reliability_smoothing.png)
![Calibration](reports/figures/reliability_calibration.png)

The full outputs are in `reports/tables/reliability_thresholds.csv`, `reliability_smoothing.csv`, `reliability_calibration.csv`, and `reliability_calibration_bins.csv`.

> **Scope caveat:** the test set contains only three held-out users, and 50%-overlapping windows are correlated. These reliability estimates are useful for the portfolio analysis but are narrower and more optimistic than independent clinical observations would be. The phone-to-watch limitation remains: full-feature transfer is still 0.587 balanced accuracy, and smoothing does not fix device-frame shift.

### What SHAP says

The strongest global features are `acc_mag_iqr`, `acc_x_rollstd_mean`, `acc_mag_rollstd_mean`, and `acc_z_iqr`. The model relies on both orientation-invariant motion intensity and axis-specific dynamics. That is exactly the trade-off exposed by the transfer and rotation tests.

![SHAP summary](reports/figures/shap_summary.png)

The figures and local explanations are in `reports/figures/`; the full ranking is in `reports/tables/shap_feature_importance.csv`.

> **Interpretation guardrail:** these scores are high because HHAR contains scripted activities and 50%-overlapping windows. They demonstrate a rigorous evaluation workflow, not clinical deployment readiness.

---

## Interactive demo

There are two ways to explore one prediction rather than only the aggregate results.

### Guided notebook

[`notebooks/05_portfolio_demo.ipynb`](notebooks/05_portfolio_demo.ipynb) is the shortest walkthrough. It selects a held-out walking window, shows the raw signal, runs the saved model, and explains the prediction with SHAP. It also shows the two misclassified windows in the saved raw-signal sample and ends with the robustness matrix.

The notebook is committed with its outputs, so it can be read directly without running anything.

### Streamlit app

The app provides the same interaction with filtering, a window selector, and a robustness tab:

```bash
python -m pip install -r requirements-app.txt
streamlit run app.py
```

Or, if the environment is already set up:

```bash
make app
```

The app runs on your machine at `http://localhost:8501`.

> **Why local-only?** The repository intentionally does not commit model binaries, raw data, or processed features. The app reads those local artifacts and does not retrain. A hosted public version would require a separate, reviewed demo bundle or external asset hosting.

Both demos use the same helpers in [`src/demo.py`](src/demo.py), so they cannot silently disagree about predictions or explanations.

---

## Dataset

| Property | Value |
|---|---|
| Source | UCI Machine Learning Repository, dataset 344 |
| Activity | 9 users, 12 devices, 6 activities + `null` |
| Sensors | Phone/watch accelerometer and gyroscope |
| Raw size | ~44 million rows, ~822 MB compressed |
| License | CC BY 4.0 |

The `null` activity is excluded from supervised learning. The full column-level schema is in [`docs/data_dictionary.md`](docs/data_dictionary.md). The six activities are mapped to two safety states:

| State | Activities |
|---|---|
| Sedentary | sitting, standing |
| Active | walking, stairs up, stairs down, biking |

---

## Method

### 1. Memory-safe ingestion

The raw CSVs are scanned with DuckDB and converted to Parquet. This keeps the pipeline usable on a machine with ~5 GB RAM while preserving all rows.

### 2. Time-based windowing

Phones and watches sample at different rates, so windows are defined in **seconds**, not rows:

- 5-second windows,
- 2.5-second step (50% overlap),
- windows never cross recording gaps,
- minimum sample and duration thresholds.

### 3. Features

For each accelerometer/gyroscope window:

- per-axis and magnitude statistics,
- RMS, IQR, zero-crossing rate, signal magnitude area,
- cross-axis correlations,
- **causal** rolling means and rolling standard deviations,
- spectral features on a uniform 50 Hz grid.

Rolling features are causal (past-only), matching what a real-time monitor can compute.

### 4. Missing data

- windows with too few samples are dropped,
- median imputation is fitted on training data only,
- missingness indicators are added by the imputer,
- gyroscope and random-feature dropout are evaluated as inference-time stress tests.

### 5. Models

- Dummy majority baseline,
- Decision Tree,
- Random Forest.

Hyperparameters are tuned with `GroupKFold` by user. The positive class is **active**; per-class recall is reported because accuracy alone can hide a model that ignores one state.

### 6. Explainability

SHAP `TreeExplainer` is used for global and local explanations. The evaluation matrix shows where the model is reliable and where it is not.

---

## Repository layout

```text
ASM_project/
├── app.py                      # interactive Streamlit demo
├── data/
│   ├── raw/                    # HHAR downloads (Git-ignored)
│   └── processed/              # clean Parquet + features (Git-ignored)
├── docs/
│   ├── architecture.md         # pipeline diagram and design boundaries
│   ├── data_dictionary.md      # raw, cleaned, and feature schema
│   └── interview_guide.md      # five-minute walkthrough and likely questions
├── models/                     # trained model binaries (Git-ignored)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_modeling.ipynb
│   ├── 04_explainability.ipynb
│   └── 05_portfolio_demo.ipynb # guided single-window walkthrough
├── reports/
│   ├── figures/                # generated, committed figures
│   ├── tables/                 # generated, committed metrics
│   ├── phase_notes.md          # approach/decision notes
│   └── model_card.md
├── scripts/
│   ├── download_data.py
│   ├── run_eda.py
│   ├── build_features.py
│   ├── train_models.py
│   ├── evaluate_robustness.py
│   ├── compute_confidence_intervals.py
│   ├── explain_model.py
│   ├── evaluate_reliability.py
│   └── make_notebooks.py
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── modeling.py
│   ├── evaluation.py
│   ├── explainability.py
│   ├── reliability.py          # threshold, smoothing, calibration
│   └── demo.py                 # shared notebook/app helpers
├── tests/
├── requirements.txt
└── requirements-app.txt        # optional Streamlit dependency
```

---

## Reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python scripts/download_data.py
python scripts/run_eda.py
python scripts/build_features.py
python scripts/train_models.py
python scripts/evaluate_robustness.py
python scripts/compute_confidence_intervals.py
python scripts/explain_model.py
python scripts/evaluate_reliability.py
python scripts/make_notebooks.py

python -m ruff check src scripts tests app.py
python -m pytest -q
```

The download step fetches ~822 MB. Feature extraction is the slowest step because HHAR contains ~44 million rows. To execute the generated notebooks:

```bash
python -m ipykernel install --user --name hhar-monitor --display-name "Python (HHAR Monitor)"
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=hhar-monitor notebooks/*.ipynb
```

To launch the interactive app after the pipeline has produced the model and
processed data:

```bash
python -m pip install -r requirements-app.txt
streamlit run app.py
```

---

## Design decisions

- **Seconds, not rows:** devices have different sampling rates; row-based windows would mix durations.
- **Causal rolling statistics:** no future leakage into features.
- **Group-aware splits:** windows from the same user or recording never appear in both train and test.
- **No scaling for trees:** tree splits are threshold-based; standard scaling would not change them. Scaling is only relevant for linear/distance-based baselines.
- **Parquet + DuckDB:** the dataset is much larger than RAM, so the pipeline avoids a single giant pandas DataFrame.
- **One demo contract:** the notebook and Streamlit app share prediction/explanation helpers, so the two experiences cannot disagree.
- **Local demo artifacts:** the app reads the Git-ignored model and processed data instead of committing binaries.
- **Honest placement claim:** HHAR lacks pocket/purse labels, so the project tests device, user, orientation, and sensor-availability shifts instead of claiming literal placement labels.

---

## Limitations

- HHAR is a research dataset, not a clinical wearable deployment.
- The binary collapse loses distinctions between walking, stairs, and biking.
- Phone-to-watch transfer is a domain shift, not a controlled placement experiment.
- Full-feature phone-to-watch transfer is weak (0.587 balanced accuracy); magnitude-only features recover 0.958 but do not eliminate the gap.
- Rotation testing is applied to accelerometer windows; gyroscope orientation is not rotated.
- The 50%-overlapping windows mean adjacent test windows are correlated, so the confidence intervals are narrower than they would be for independent clinical observations.
- The model is not a medical device and must not be used for diagnosis or emergency response.

---

## Citation

```text
Blunck, H., Bhattacharya, S., Prentow, T., Kjærgaard, M., & Dey, A. (2015).
Heterogeneity Activity Recognition [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5689X
```

## License

Code: MIT. Dataset: CC BY 4.0.
