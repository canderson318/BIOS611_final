"""Feature summaries

in : out/03.parquet
out: table in out/
"""
from pathlib import Path
import os
import sys
import json

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib as mpl
# mpl.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path("/Users/canderson/Documents/school/BIOS6011/assignments/final")
OUT = ROOT / "out"
sys.path.insert(0, str(ROOT))

# ——— load ———
d = pd.read_parquet(OUT / "03.parquet")

def find_feat(x):
    feats = d.columns[d.columns.str.contains(x)].to_list()
    return feats

def write(s):
    app = '\\' if "#" not in s else ""
    print(s,app, file = f)


def stats(x, dict = False):
    if d[x].dtype != float:
        raise TypeError
    lo,hi = d[x].quantile((0.025, 0.975))
    res = {
        "Mean": d[x].mean(),
        "Median": d[x].median(),
        "Standard Deviation": d[x].std(ddof = 1),
        "95%CI":(lo, hi),
        "Min/Max": (d[x].min(), d[x].max())
    }
    if dict:
        return res
    else:
        def fmt(v):
             if np.ndim(v) == 0:                                  # scalar: float, np.float64, 0-d array
                 return round(float(v), 2)
             return tuple(round(float(z), 2) for z in np.ravel(v))  # tuple / list / array
        S = tuple(f"{k} = {fmt(v)}" for k, v in res.items())
        return S

with open(OUT/ "data_summary.md", 'wt', encoding="utf-8") as f:
    pairs =[("**Sleep Start**",'sleep_start_hour'), ("**Sleep End**", 'sleep_end_hour'), ("## Duration1",'sleep_time_minutes'), ("## Duration2",'sleep_minutes_asleep'), ("## Percentage REM", 'sleep_rem_sleep_percent'), ("## Minutes Deep",'sleep_deep_sleep_minutes'),]
    S = (
        "# Data Dimensions",
        d.shape,

        "# Features",
        ", ".join(d.columns.to_list()),

        "# Sleep",

        "## Nights With Measured Sleep",
        f"{d['sleep_observed'].sum()} ({d['sleep_observed'].mean()*100:.0f}%)",
        *stats('sleep_overall_score'),

        "## Sleep Start/End Time",
        *(v for x, y in pairs for v in (x, *stats(y))),
    )

    for s in S:
        write(s)


tab1 = {
    'Number Days':d.shape[0],
    'Days With Sleep Data':d.sleep_observed.sum(),
    'Sleep Duration': stats("sleep_time_minutes", True),
    'Sleep Start Hour': stats("sleep_start_hour", True),
    'Sleep End Hour': stats("sleep_end_hour", True),
}

from utils.json_helpers import clean_dict

with open(OUT/ 'tab1.json', 'w') as f:
    json.dump(clean_dict(tab1), f, indent = 4)
