# Model Card — Placement-Agnostic Safety Monitor

**Author:** Mayank Acharya

## Overview

| Item | Description |
|---|---|
| Task | Binary human activity recognition: active vs. sedentary |
| Dataset | UCI Heterogeneity Activity Recognition (HHAR) |
| Input | 5-second windows of phone/watch accelerometer and gyroscope data |
| Output | `active` probability and class prediction |
| Model | Random Forest (primary), Decision Tree (explainable baseline) |
| Intended users | Researchers, students, and engineers exploring wearable HAR |
| Out-of-scope | Clinical diagnosis, emergency detection, fall detection, medical alerting |

## Intended use

This model is a **portfolio and research prototype** for studying how activity classifiers behave when users, devices, placements, and sensors change. It is intended to support analysis and discussion, not to make decisions about a person’s health or safety.

## Not intended for

- medical diagnosis or treatment,
- fall detection or emergency response,
- monitoring a person without informed consent,
- deployment on a device or population that was not represented in evaluation,
- any use where a false negative could cause harm.

## Training data

HHAR contains recordings from 9 users, 12 devices, and 6 activities. The public dataset does not provide explicit phone-placement labels such as pocket or purse. The model is trained on phone sensor windows and evaluated on unseen users, unseen phone families, and watch data.

The `null` activity class is excluded. The six activities are collapsed into:

- sedentary: sitting, standing
- active: walking, stairs up, stairs down, biking

## Features

Window-level statistics, signal magnitude area, cross-axis correlations, causal rolling means and standard deviations, and spectral features. Accelerometer and gyroscope features are joined on absolute time windows.

## Evaluation

The primary test set contains 8,446 windows from three users (`b`, `f`, `h`) who were not used for training or tuning.

| Evaluation | Balanced accuracy |
|---|---:|
| Unseen users | 0.9970 (95% CI 0.9955–0.9982) |
| Leaky random-window split | 0.9990 |
| Held-out phone families | 0.9990–0.9992 |
| Phone → watch, all features | **0.5866** |
| Phone → watch, magnitude-only | **0.9578** |
| Gyroscope unavailable | 0.9967 |
| 30% random feature dropout | 0.9602 |
| Rotated accelerometer windows | **0.7955** |
| Rotated accelerometer, magnitude-only | **0.9920** |

See:

- `reports/tables/primary_model_comparison.csv`
- `reports/tables/evaluation_matrix.csv`
- `reports/tables/primary_confidence_intervals.csv`
- `reports/figures/robustness_matrix.png`

The primary metric is balanced accuracy. Per-class recall, PR-AUC, and false-negative rate are reported because accuracy alone can hide poor performance on the minority class.

The key failure mode is **device-frame dependence**. The full model transfers poorly from phones to watches, but magnitude-only features recover most of the performance. The same pattern appears under random 3D rotation. This makes placement and orientation the central deployment risk, not unseen users or phone models.

## Known limitations

- HHAR is not a clinical dataset and contains scripted activities.
- Binary collapse loses information about which activity is being performed.
- The full-feature model is sensitive to device frame: phone-to-watch transfer falls to 0.587 balanced accuracy, and a random 3D rotation falls to 0.795. Magnitude-only features recover most, but not all, of this performance.
- Phone-to-watch transfer is a domain shift, not a controlled placement experiment.
- Rotation testing rotates accelerometer windows but not gyroscope windows.
- The 50%-overlapping windows mean adjacent test windows are correlated; confidence intervals are not equivalent to independent clinical observations.
- Performance may differ for older adults, assistive devices, or atypical gait.
- The model does not model time-of-day, medication, or clinical context.

## Ethical considerations

Wearable monitoring in elder care raises privacy, consent, and autonomy concerns. A real deployment would need:

- informed consent and a clear opt-out,
- on-device processing and data minimisation,
- human review of alerts,
- subgroup evaluation across age, mobility, skin tone/device fit, and care setting,
- a failure plan for missing data and sensor loss.

## Reproduction

See the top-level `README.md`. Generated figures and tables are committed; raw and processed data are intentionally not committed.

## License

Code: MIT. HHAR dataset: CC BY 4.0.
