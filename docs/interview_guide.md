# Interview Guide

A concise way to explain the project without reading the whole repository.

## 30-second pitch

I built a placement-agnostic active-vs-sedentary monitor using the UCI HHAR
dataset. The interesting part is not the in-domain accuracy; it is the failure
analysis. The model reaches 0.997 balanced accuracy on unseen users, but
phone-to-watch transfer collapses to 0.587. Magnitude-only features recover it
to 0.958, and a random 3D rotation drops the full model from 0.995 to 0.795 while
the magnitude-only model stays at 0.992. The project shows how a model can look
excellent on a benchmark and still be sensitive to device placement.

## Five-minute walkthrough

### 1. Problem

Wearable activity monitors are often evaluated with random window splits. That
leaks near-duplicate windows from the same person into both train and test. I
wanted to measure what happens under realistic shifts: new users, new devices,
new body placement, missing sensors, and rotated devices.

### 2. Data

HHAR contains phone and watch accelerometer/gyroscope recordings from nine users
and twelve devices. I mapped six activities into two states:

- sedentary: sitting, standing
- active: walking, stairs up, stairs down, biking

The `null` activity was excluded.

### 3. Pipeline

I used DuckDB and Parquet because the raw data is much larger than RAM. Windows
are 5 seconds with a 2.5-second step. Features include distribution statistics,
RMS, IQR, zero-crossing rate, signal magnitude area, correlations, causal rolling
statistics, and spectral features. Causal features matter because a real-time
monitor cannot use future samples.

### 4. Model

The primary model is a Random Forest trained on 17,905 phone windows from six
users and evaluated once on 8,446 windows from three unseen users. I compared it
with a Decision Tree and a majority baseline. Hyperparameters were tuned with
`GroupKFold` by user.

### 5. Main result

In-domain performance is strong:

- balanced accuracy: 0.9970
- 95% bootstrap interval: 0.9955–0.9982
- ROC-AUC: 0.9990
- 23 errors in 8,446 windows

But phone-to-watch transfer falls to 0.587 balanced accuracy. The model misses
almost no active windows, but it misclassifies most sedentary watch windows as
active. That is a domain shift caused by a different device and coordinate frame.

### 6. Diagnosis and fix

An ablation using only magnitude and signal-magnitude-area features raises
phone-to-watch balanced accuracy to 0.958. A separate rotation stress test shows
the same mechanism: the full model falls from 0.995 to 0.795 under random 3D
rotation, while the magnitude-only model stays at 0.992.

SHAP agrees. The strongest features include both magnitude and axis-specific
statistics. The model learned useful motion intensity, but also device-frame
structure.

### 7. Conclusion

The project does not claim clinical readiness. It demonstrates a rigorous way to
find and explain a deployment failure, and it shows that orientation-invariant
features remove much of the placement sensitivity.

## Numbers to remember

| Result | Value |
|---|---:|
| Unseen users, balanced accuracy | 0.9970 |
| Bootstrap 95% CI | 0.9955–0.9982 |
| Leaky random split | 0.9990 |
| Best held-out phone family | 0.9992 |
| Phone → watch, full features | 0.5866 |
| Phone → watch, magnitude-only | 0.9578 |
| Gyroscope unavailable | 0.9967 |
| 30% feature dropout | 0.9602 |
| Rotated windows, full features | 0.7955 |
| Rotated windows, magnitude-only | 0.9920 |

## Likely questions

### Why not use a random train/test split?

Because overlapping windows from the same user and recording are highly
correlated. A random split measures memorisation of recording-specific patterns,
not generalisation. I include a random split only as a deliberately leaky
baseline.

### Why not use a deep learning model?

The project question is about evaluation under shift, not architecture search.
Tree models are strong on tabular window features, inexpensive on a 5 GB laptop,
and directly explainable with SHAP. A temporal CNN or transformer is a reasonable
extension, but it would add compute and complexity without answering the
placement question more directly.

### Why does phone-to-watch transfer fail?

The model learns axis-specific statistics tied to the phone’s coordinate frame.
A watch sits differently on the body, so the same activity produces different
axis patterns. The model over-predicts active on watch data: active recall stays
at 0.998, but sedentary recall drops to 0.175.

### Why do magnitude-only features help?

Magnitude and signal magnitude area are invariant to rotating the coordinate
frame. They retain information about motion intensity while removing much of the
device orientation. They recover most, but not all, of the transfer gap.

### Why balanced accuracy?

The classes are not perfectly balanced, and a safety monitor has asymmetric
costs. Balanced accuracy gives both classes equal weight. I also report
per-class recall, ROC-AUC, PR-AUC, and the false-negative rate.

### Isn’t 0.997 too high?

The dataset contains scripted activities and the windows overlap by 50%, so the
task is easier than real deployment. The number is useful as an in-domain check,
not as evidence of clinical readiness. That is exactly why the robustness matrix
is the centrepiece.

### What are the main limitations?

- HHAR is a research dataset with scripted activities.
- Phone-to-watch transfer is a proxy for placement change, not a controlled
  pocket/purse experiment.
- Rotation testing only rotates accelerometer windows.
- Adjacent windows are correlated, so the confidence intervals are narrower than
  independent clinical observations would be.
- The model is not a medical device.

### What would you do next?

1. Calibrate the probabilities and choose a threshold from the precision-recall
   curve based on the real cost of false alarms versus missed activity.
2. Collect or find explicit placement labels and test pocket, bag, hand, and
   watch placements separately.
3. Evaluate a temporal model or a lightweight on-device model.
4. Add streaming inference and monitor for distribution shift in production.
5. Validate on older adults and atypical gait, not only the HHAR participants.

### What did you build yourself?

I built the ingestion, windowing, feature extraction, grouped modelling,
robustness matrix, confidence intervals, SHAP analysis, notebooks, tests,
documentation, and the local Streamlit demo. The dataset is public; the
evaluation design and failure analysis are the project contribution.

## Demo route

If someone has five minutes, open these in order:

1. `README.md` — headline result and robustness table
2. `reports/figures/robustness_matrix.png` — visual failure map
3. `notebooks/05_portfolio_demo.ipynb` — one window, one prediction, one explanation
4. `reports/tables/evaluation_matrix.csv` — exact numbers
5. `reports/figures/shap_summary.png` — feature behaviour

For a deeper technical discussion, continue with `notebooks/03_modeling.ipynb`
and `04_explainability.ipynb`. If the person prefers an interactive view, run
`streamlit run app.py` and use the window selector, SHAP tab, and robustness tab.

## What not to claim

- Do not call this a medical device or fall detector.
- Do not say it generalises to every placement; it tests device and orientation
  shifts under controlled proxies.
- Do not present 0.997 as deployment accuracy.
- Do not claim magnitude-only features solve placement completely; they recover
  most of the phone-to-watch performance, not all of it.
