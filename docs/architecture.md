# Architecture

This document shows how the project turns raw wearable recordings into a
robustness-focused activity monitor and the evidence behind it.

## End-to-end pipeline

```mermaid
flowchart LR
    A[Raw HHAR CSVs] --> B[DuckDB scan and clean]
    B --> C[Parquet sensor tables]
    C --> D[Session-aware 5 s windows]
    D --> E[Time, rolling, correlation, spectral features]
    E --> F[features_all.parquet]
    F --> G[Group-aware split by user]
    G --> H[Decision Tree and Random Forest]
    H --> I[Primary metrics and bootstrap CIs]
    H --> J[Robustness matrix]
    H --> K[SHAP explanations]
    C --> L[Raw accelerometer windows]
    L --> J
    I --> M[README and model card]
    J --> M
    K --> M
```

The pipeline is intentionally split into two kinds of evaluation:

1. **In-domain evidence** — does the model work on unseen people?
2. **Out-of-domain evidence** — what breaks when the device, orientation, or
   sensor set changes?

The second question is the main contribution of the project.

## Stages

### 1. Ingestion

- DuckDB reads the large CSVs without loading everything into RAM.
- The four sensor streams are cleaned and written as Parquet.
- Raw and processed data stay local and are Git-ignored.

### 2. Windowing

- Windows are defined in **seconds**, not rows, because phone and watch sampling
  rates differ.
- A window is 5 seconds long with a 2.5-second step.
- Windows never cross a recording gap.
- The absolute window timestamp is retained so accelerometer and gyroscope
  features can be joined safely.

### 3. Feature extraction

For each axis and magnitude:

- distribution statistics,
- RMS, IQR, zero-crossing rate, and signal magnitude area,
- cross-axis correlations,
- causal rolling means and standard deviations,
- spectral features on a uniform 50 Hz grid.

Causal features only use past samples, so the same definitions could run in a
real-time monitor.

### 4. Group-aware modelling

The primary split holds out whole users, not random windows. Hyperparameters are
tuned with `GroupKFold` by user, and the final test users are untouched.

The three models are:

- Dummy majority baseline,
- Decision Tree,
- Random Forest.

### 5. Robustness evaluation

Each scenario changes one assumption:

| Scenario | Question |
|---|---|
| User holdout | Does it work on a new person? |
| Phone-family holdout | Does it work on new hardware? |
| Phone → watch | Does it survive a new body placement and device? |
| Gyroscope masked | Can it work without one sensor? |
| Random feature dropout | Can it tolerate intermittent missing data? |
| 3D rotation | Does it depend on the device coordinate frame? |
| Magnitude-only ablation | Is orientation-invariant information sufficient? |

### 6. Explainability

SHAP `TreeExplainer` provides:

- global feature importance,
- the direction and spread of feature effects,
- local waterfall explanations for individual predictions,
- a concrete explanation of a false negative.

## Reproducibility boundaries

| Item | Committed? | Reason |
|---|---|---|
| Raw CSV/ZIP files | No | Large, immutable, downloadable |
| Cleaned Parquet | No | Regenerable |
| Feature tables | No | Regenerable |
| Model binaries | No | Regenerable |
| Figures and tables | Yes | Reviewable evidence |
| Notebooks | Yes | Executed portfolio walkthrough |
| Demo app code | Yes | Runs against local, Git-ignored artifacts |
| Code and configuration | Yes | Reproducible pipeline |

## Key design decisions

- **Parquet + DuckDB** keep the pipeline usable on a machine with ~5 GB RAM.
- **Causal features** avoid future leakage.
- **Grouped splits** prevent near-duplicate windows from inflating scores.
- **No scaling for trees** because tree splits are threshold-based.
- **Multiple stress tests** are stronger than a single accuracy number.
- **Placement is defined operationally** because HHAR has no pocket/purse label.

## Where the evidence lives

- `reports/tables/evaluation_matrix.csv` — all robustness scenarios
- `reports/figures/robustness_matrix.png` — visual comparison
- `reports/tables/primary_confidence_intervals.csv` — bootstrap uncertainty
- `reports/figures/shap_summary.png` — global model behaviour
- `reports/model_card.md` — intended use, limitations, and failure modes
- `notebooks/05_portfolio_demo.ipynb` — guided single-window walkthrough
- `app.py` — local Streamlit version of the same walkthrough
- `notebooks/` — executed analysis and portfolio walkthrough
