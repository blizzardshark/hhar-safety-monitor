# Model Card — Placement-Agnostic Safety Monitor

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

See:

- `reports/tables/primary_model_comparison.csv`
- `reports/tables/evaluation_matrix.csv`
- `reports/figures/robustness_matrix.png`

The primary metric is balanced accuracy. Per-class recall, PR-AUC, and false-negative rate are reported because accuracy alone can hide poor performance on the minority class.

## Known limitations

- HHAR is not a clinical dataset and contains scripted activities.
- Binary collapse loses information about which activity is being performed.
- Phone-to-watch transfer is a domain shift, not a controlled placement experiment.
- Rotation testing rotates accelerometer windows but not gyroscope windows.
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
