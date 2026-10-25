# Phase Notes — Approach and Decisions

These notes are written so the project can be explained in an interview without relying on memory. Each phase records **what** was done and **why** that option was chosen over the obvious alternatives.

---

## Phase 1 — Data foundation and EDA

### Approach

Use DuckDB to inspect and normalise the raw HHAR CSVs, then create a small set of plots that answer practical modelling questions:

- Which activities and users are represented?
- Are some devices or users under-represented?
- How regular is sampling?
- How much data is missing or labelled `null`?
- Do signal magnitudes differ across activities and scopes?

### Decisions

**DuckDB instead of loading the CSVs into pandas.**
HHAR contains ~44 million rows and the machine has ~5 GB RAM. A single pandas DataFrame would be fragile or impossible. DuckDB scans CSV/Parquet out-of-core and keeps the workflow reproducible.

**Raw data is immutable.**
The original files stay in `data/raw/` and are Git-ignored. Every derived file is regenerable.

**Exclude the `null` class.**
It is not one of the six target activities. Keeping it would teach the model an undefined “unknown” class and muddy the binary safety target.

**Collapse six activities to two states.**
The product question is “is the person active or sedentary?”, not “which exact stair direction?” The six-class labels are retained in the feature table for subgroup analysis.

**Placement is defined operationally.**
HHAR has no pocket/purse label. Claiming literal placement generalisation would be dishonest. The project tests unseen devices, users, phone-to-watch transfer, orientation rotations, and sensor dropout instead.

---

## Phase 2 — Feature engineering and missing data

### Approach

Convert raw samples into one row per 5-second window:

1. Split each user/device/activity recording wherever the sensor pauses.
2. Anchor overlapping windows on an absolute nanosecond grid.
3. Extract time-domain, rolling, correlation, and spectral features.
4. Join accelerometer and gyroscope features on the same window.
5. Save the result to Parquet.

### Decisions

**Time-based windows instead of row-based windows.**
Phones and watches sample at different frequencies. A 500-row window is five seconds on one device and ten seconds on another. Time-based windows keep the meaning of “5 seconds” consistent.

**50% overlap.**
Overlap increases the number of training examples and reduces the chance that an activity transition falls exactly on a boundary. The step is 2.5 seconds.

**Causal rolling means.**
A centred rolling mean uses future samples. That is acceptable for offline analysis but invalid for a real-time monitor. Causal rolling statistics answer the deployment question.

**Joining sensors by absolute time.**
Accelerometer and gyroscope streams have different rates. Joining on an absolute window anchor is safer than joining on row numbers.

**No standard scaling for trees.**
A decision tree asks questions such as `acc_mag_std <= 2.1`. Multiplying a feature by 10 does not change the ordering of values, so it does not change the split. Scaling matters for models that use distances or coefficients, such as k-NN, SVM, PCA, or logistic regression.

**Missingness is both a quality signal and a stress test.**
Windows with too few samples are dropped. Median imputation and missing indicators handle the rest. We also deliberately mask the gyroscope and random features at inference to measure how much performance depends on them.

**Group-aware splits.**
Randomly splitting windows puts near-duplicate windows from the same user in train and test. That leaks information. Whole users and whole device families are held out instead.

---

## Phase 3 — Modelling

### Approach

Train three levels of model on the same grouped split:

1. **Dummy majority** — the score to beat.
2. **Decision Tree** — interpretable, axis-aligned splits.
3. **Random Forest** — an ensemble that reduces the variance of a single tree.

Tune with `GroupKFold` by user, then evaluate once on held-out users. Report accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC, and per-class recall.

### Decisions

**Decision Tree as the explainable baseline.**
A single tree is easy to draw and reason about. It also overfits easily, which makes the Random Forest comparison meaningful.

**Random Forest as the main model.**
It handles non-linear interactions, mixed feature scales, and correlated features without requiring scaling. It is a strong tabular baseline and remains explainable with SHAP.

**Balanced class weights.**
Sedentary windows can dominate. Without weighting, a model can look accurate while missing active states. Class weights make the minority class more expensive to misclassify.

**Balanced accuracy and per-class recall, not just accuracy.**
A safety monitor has asymmetric costs. If the positive class is active, missing an active window is a false negative. If the use case is sedentary monitoring, the reverse matters. Reporting both recalls makes the trade-off visible.

**Thresholds are a product decision.**
The default 0.5 probability cutoff is rarely optimal. A real monitor would choose a threshold from the precision-recall curve based on the cost of false alarms versus missed events.

---

## Phase 4 — Explainability and robustness

### Approach

Use SHAP to explain both global behaviour and individual predictions, then evaluate the model under a matrix of distribution shifts.

### Decisions

**SHAP TreeExplainer rather than raw impurity importance.**
Impurity importance is biased toward high-cardinality and correlated features. SHAP attributes a prediction to features in a consistent, additive way and supports local explanations.

**Global and local explanations.**
A global bar chart shows what the model relies on overall. A waterfall for a false negative shows why an active window was missed.

**Robustness matrix instead of a single accuracy number.**
A model that scores 0.95 on a random split may fail on a new watch. The matrix makes those failure modes visible.

**Orientation stress test.**
Rotating raw accelerometer windows tests whether the model learned orientation-invariant motion or memorised the device’s coordinate frame. A magnitude-only ablation provides a second view of the same question.

**Model card.**
The project is framed around elder-care monitoring, so intended use, exclusions, and failure modes must be documented explicitly. The model is not a medical device.

### What the matrix found

**Users and phone families generalise well.**
Balanced accuracy is 0.997 on unseen users and 0.999 on each held-out phone family. The deliberately leaky random-window split is 0.999, only about 0.002 higher. On this benchmark, the grouping itself is not hiding a large performance collapse.

**Changing the device is the hard part.**
Full-feature phone-to-watch transfer falls to 0.587 balanced accuracy. The model predicts almost every watch window as active: active recall is 0.998, but sedentary recall is only 0.175. Axis-specific features have learned the phone coordinate frame, not a placement-independent motion concept.

**Magnitude features recover most of the transfer performance.**
Using only magnitude and signal-magnitude-area features raises phone-to-watch balanced accuracy to 0.958. The remaining gap from 0.997 is real, but most of the collapse is explained by orientation and axis choice.

**Rotation confirms the same mechanism.**
A random 3D rotation drops the full model from 0.995 to 0.795 balanced accuracy. The magnitude-only model stays at 0.992. Two different stress tests point to the same weakness, which is stronger evidence than either test alone.

**Sensor loss is survivable.**
Masking the gyroscope has almost no cost (0.997), and randomly masking 30% of features still leaves 0.960. The accelerometer carries most of the signal for this binary task.

**Residual errors concentrate in biking and standing.**
Walking and both stair directions have zero errors in the held-out test set. Biking has the highest error rate (0.81%), followed by standing (0.70%). Biking can look sedentary during pauses, while standing can include shifting and fidgeting.

**SHAP agrees with the failure analysis.**
The top features mix magnitude and axis-specific statistics (`acc_mag_iqr`, `acc_x_rollstd_mean`, `acc_mag_rollstd_mean`, `acc_z_iqr`). The model has learned both useful motion intensity and device-frame-dependent structure. That combination produces excellent in-domain scores and fragile cross-device transfer.

---

## Phase 5 — Portfolio and release readiness

This phase does not change the data, model, or results. It makes the completed work easier to review and explain.

### Approach

1. Document the pipeline and evaluation boundaries in `docs/architecture.md`.
2. Add a five-minute walkthrough and question bank in `docs/interview_guide.md`.
3. Add a “Start here” navigation table to the README.
4. Add Ruff linting and focused tests for metrics, rotation geometry, and all target mappings.
5. Add repository topics and verify the description.
6. Re-run tests, CI, and artifact checks.

### Decisions

**Do not add a new model just to extend the project.**
The robustness finding is already the strongest portfolio result. A deep-learning extension would add compute, dependencies, and scope without answering the placement question more directly.

**Keep the repository private until there is an explicit decision to publish.**
The project contains portfolio-ready material, but visibility is a separate choice.

**Document what the results do not prove.**
The 0.997 in-domain score is not a deployment claim. The model card, README, and interview guide all state the clinical and dataset limitations explicitly.

---

## Phase 6 — Guided portfolio demos

### Approach

Add two ways to inspect one prediction without changing the model or results:

1. `notebooks/05_portfolio_demo.ipynb` — a written, executed walkthrough.
2. `app.py` — an interactive Streamlit version with a window selector.

Both use the shared helpers in `src/demo.py`, so predictions, raw-signal
selection, and SHAP tables cannot drift between the two experiences.

### Decisions

**Keep the app local-only for now.**
The repository intentionally excludes model binaries and processed data. A
hosted app would need a separate demo bundle or external asset hosting, which is
a privacy and deployment decision rather than a modelling decision.

**Show both a success and a failure.**
The guided notebook starts with a clear walking window, then opens a false
negative. The app includes an “only misclassified windows” filter. This keeps the
demo honest: the aggregate score is high, but individual safety-relevant errors
still exist.

**Reuse the existing artifacts.**
The demo does not retrain or download anything. It requires the normal pipeline
outputs (`primary_test_features.parquet`, `primary_test_predictions.parquet`,
`raw_accel_windows.npz`, and `random_forest.joblib`) to be present locally.

---

## Phase 7 — Reliability analysis

### Approach

Study the saved held-out predictions without retraining or changing the primary
results. The analysis covers:

1. a threshold sweep from 0.05 to 0.95,
2. past-only trailing smoothing and voting over 3, 5, and 7 windows,
3. grouped evaluation by user, device, activity, and session,
4. Brier score, log loss, and expected calibration error.

### Findings

**Threshold choice matters, but not dramatically.**
The default 0.5 threshold produces 23 errors: 12 false negatives and 11 false
positives. Thresholds 0.65, 0.70, 0.80, and 0.85 each produce 19 errors, while
0.95 gives the highest balanced accuracy (0.9980) but increases false negatives
to 17. The right threshold depends on the cost of missing an active window
versus raising a false alarm. This sweep is descriptive; choosing a production
threshold on the test set would overfit.

**Temporal smoothing is promising but exploratory.**
A trailing mean over 7 windows produces only 2 errors on the saved test set,
compared with 23 for single-window prediction. Voting over 7 windows produces 3.
However, this uses only past windows and adds roughly 15–20 seconds of history.
It groups by the true activity and session metadata, so it is an offline
diagnostic rather than a deployable policy; a real system would need to infer
session boundaries. It can blur transitions and was measured on the same small
test set, so it is not yet integrated into the app or model.

**The probabilities rank well but are overconfident at the extremes.**
Brier score is 0.0025, log loss is 0.0408, and expected calibration error is
0.0021. At the same time, 2,406 predictions are exactly 0 and 5,437 are exactly
1. The ranking is strong, but a displayed 100% should not be read as literal
certainty. About 99.4% of windows fall in the first or last probability bin, so
the low ECE mostly describes the extremes; the middle bins are too sparse for a
stable calibration claim.

### Decisions

**Do not change the model in this phase.**
The reliability work is post-processing and evaluation. Keeping the primary
results fixed makes the analysis comparable with the earlier phases.

**Do not integrate smoothing into the app yet.**
The 7-window result is encouraging, but the lag and transition behaviour need a
proper temporal validation. The app should continue to show single-window
predictions until that validation exists.

**Keep the device-shift caveat prominent.**
Smoothing improves stability on the existing test distribution; it does not fix
the 0.587 full-feature phone-to-watch transfer. The reliability layer must not
make the project look more deployable than the evidence supports.
