# Which Daily Behaviors Drive My Sleep Score?

BIOS 6611 final project. A one-person study of a wearable's sleep score: what it is made of, and which daily activity and physiology measures go with better sleep.

Report source: `content/main.typ` (Typst). Compile with `cd content && typst compile --root .. main.typ`.

## Relevance

Wearables turn heart rate and movement into scores that influence daily choices (whether to exercise, when to go to bed), but the algorithms behind them are proprietary and differ between devices and companies. Because the score cannot be checked against its inputs, it is hard to know what it rewards. This project asks two questions of my own Fitbit data:

1. Can the sleep score be decomposed into a small set of interpretable sleep features (duration, REM and deep-sleep share, time with heart rate below resting, sleep efficiency, bedtime)?
2. Does physical activity improve my sleep?

The score itself is assumed to be a valid measure of sleep quality. The analysis is exploratory and observational, so none of the associations should be read as causal.

## Analysis

The pipeline runs in numbered stages. Each stage reads the previous stage's file from `out/` and writes its own.

| Stage | Script | Reads | Writes |
|---|---|---|---|
| 1. Harmonize | `src/01_harmonize.py` | `in/Takeout/` | `out/daily_health.{csv,parquet}` (one row per day, America/Denver time; sleep keyed on the wake-up date) |
| 2. Clean | `src/02_clean.py` | `daily_health.parquet` | `out/02.parquet` (columns kept by missingness, remaining gaps imputed with chained equations) |
| 3. SVD and feature clusters | `src/03_svd_cluster.py` | `02.parquet` | `out/03.parquet` (adds principal components), loadings, dendrogram, and biplot |
| 4. Table 1 | `src/04_table1.py` | `03.parquet` | `out/tab1.json` |
| 5. Sleep model | `src/05_sleep_model.py` | `03.parquet` | figures, `lasso_perm_res.csv`, `simple_model_summary.json`, `top_terms.json` |

Methods in the sleep model (stage 5):
- Sleep score is modeled with OLS, ridge, and lasso. The lasso is used for selection because the features are numerous and correlated (93 nights, about 130 candidate features). The penalty is chosen by repeated K-fold cross-validation on test R².
- Lasso estimates are biased, so inference uses resampling: 300 bootstrap resamples per coefficient, and a permutation test (999 permutations) of the lasso estimates.
- The lasso, ridge, and OLS code are my own implementations in `src/utils/` (coordinate descent, closed-form ridge, gradient-descent OLS).
- Sleep features selected by the first model are then used as outcomes in a second round of lasso fits on all numeric features, to find activity and physiology measures associated with each of them. The top three terms per outcome are saved to `out/top_terms.json` and shown in the report.

Reproducibility: random seeds are fixed in the scripts (`SeedSequence(123)` for the bootstrap), so reruns reproduce the same numbers.

## Installation

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). To compile the report you also need [Typst](https://typst.app/).

```sh
git clone <this repo> && cd final
uv sync                       # installs the dependencies in pyproject.toml / uv.lock
```

Before running, edit the `ROOT = Path("...")` line near the top of each script in `src/` (`01_harmonize.py`, `02_clean.py`, `03_svd_cluster.py`, `04_table1.py`, `05_sleep_model.py`). It is currently an absolute path on my machine and must point to your copy of this folder.

Run the stages in order (the plots use the non-interactive `Agg` backend, so they are saved to `out/` and not displayed):

```sh
for f in src/0*.py; do uv run python "$f"; done
cd content && typst compile --root .. main.typ
```

Stage 5 runs the bootstrap in parallel and takes about a minute on a multi-core laptop.

## Data

The data are my own Fitbit records, exported with [Google Takeout](https://takeout.google.com) (Google Health). They cover 2026-08-28 to 2026-12-06: 101 days, of which 93 have a sleep record with a score.

- **Location:** unzip the export so that `in/Takeout/Google Health/` exists. The scripts read the `Physical Activity_GoogleData` and `Health Fitness Data_GoogleData` folders.
- **Not in the repository:** the raw export is personal health data, so `in/Takeout*` is listed in `.gitignore`. Anyone reproducing this needs their own Takeout export, and the results will differ.
- **Contents:** minute-level series (heart rate, steps, calories, temperature, and so on) summarized per day by mean, standard deviation, minimum, and maximum; daily summaries; and sleep sessions with scores (overall, duration, composition, revitalization), stage minutes, resting heart rate, and the share of sleep below resting heart rate.
- **Derived features:** hours asleep, REM share, deep-sleep share, interaction terms with duration, and sleep efficiency (`hours asleep / time in the sleep period`).
- **Variables chosen** with reference to a public notebook by Riley Svensson that reverse-engineers the Fitbit sleep score (cited in the report).
- **Outputs:** `out/` holds every intermediate file and figure the report uses. `out/data_summary.md` summarizes the harmonized columns.
