"""Stage 2: feature curation + imputation.

in : out/daily_health.parquet   (from 01_harmonize.py)
out: out/02.parquet             (numeric features, imputed, NOT standardized, plus `dow` and `sleep_observed`)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

ROOT = Path("/Users/canderson/Documents/school/BIOS6011/assignments/final")
OUT = ROOT / "out"
sys.path.insert(0, str(ROOT))

# ——— load ———
d = pd.read_parquet(OUT / "daily_health.parquet").set_index("date")
d["dow"] = d["dow"].astype("category").cat.reorder_categories(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], ordered=True)

# ——— subset columns by least missing ———
d_numeric = d.select_dtypes("number").copy()
miss = d_numeric.isna().mean()
res = []
for t in np.sort(miss.unique()):
    cols = miss.index[miss <= t]
    n = d_numeric[cols].dropna().shape[0]
    res.append((t, len(cols), n))
res = pd.DataFrame(res, columns=["t", "p", "n"])
res["info"] = res.n * res.p                          # complete-case cells kept
best_info = res.loc[res["info"].idxmax()]            # most data kept

T = best_info.t
X = d_numeric.loc[:, d_numeric.isna().mean().lt(T).values].copy()

# columns that must survive curation (a strict `< T` drops columns sitting exactly at T, e.g. the sleep columns)
sleep_cols = ["sleep_minutes_asleep", "sleep_minutes_awake", "sleep_overall_score", "sleep_duration_score",
              "sleep_composition_score", "sleep_revitalization_score", "sleep_time_minutes",
              "sleep_deep_sleep_minutes", "sleep_rem_sleep_percent", "sleep_resting_heart_rate",
              "sleep_goal_minutes", "sleep_hr_below_resting_hr", "stage_min_asleep",
              "sleep_start_hour", "sleep_end_hour"]
model_cols = ["sleep_minutes_in_sleep_period", "active_minutes_moderate_max", "hr_zone_vigorous_max_bpm",
              "calories_calories_max", "calories_in_heart_rate_zone_peak", "calories_in_heart_rate_zone_moderate"]
keep = [c for c in dict.fromkeys(sleep_cols + model_cols) if c not in X.columns]
X = X.join(d.loc[:, keep])
X = X.loc[:, ~X.T.duplicated()]                      # drop duplicate columns (keeps dtypes)

observed = d["sleep_overall_score"].notna()          # which nights have a real sleep record, before imputation

# ——— imputation ———
# Initialize KNNImputer
imputer = KNNImputer(n_neighbors=4)

# Impute missing values
df_imputed = pd.DataFrame(imputer.fit_transform(X), X.index, X.columns)

assert np.allclose(X[X.notna()], df_imputed[X.notna()], equal_nan=True)   # observed cells are untouched

clean = df_imputed.copy()
clean["dow"] = d["dow"]
clean["sleep_observed"] = observed
clean.to_parquet(OUT / "02.parquet")
print(f"wrote {OUT / '02.parquet'}  shape={clean.shape}  threshold T={T:.3f}  "
      f"nights with sleep={int(observed.sum())}/{len(observed)}")
