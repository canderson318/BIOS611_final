"""Feature summaries

in : out/03.parquet
out: table in out/
"""
from pathlib import Path
import os
import sys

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


def stats(x):
    if d[x].dtype != float:
        raise TypeError
    lo,hi = d[x].quantile((0.025, 0.975))
    return (
    f"Mean = {d[x].mean():.2f}",
    f"Median = {d[x].median():.2f}",
    f"Standard Deviation = {d[x].std(ddof = 1):.2f}",
    f"95%CI = ({lo:.2f}, {hi:.2f})",
    f"Min/Max = {d[x].min():.2f}/{d[x].max():.2f}",)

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
