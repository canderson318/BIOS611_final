#import "utils.typ": *
// #show: XXX: text(red, "XXX")
#show: conf

//////////////////////
//////////////////////
//////// BODY ////////
//////////////////////
//////////////////////

// Strict maximum of 3 pages (aim for 2.5-3), single spaced, including "Table 1" and at least 1 figure; references and the appendix do not count. Use a formal scientific writing style.
// The old midterm report is saved in main_midterm.typ.

// Red bulleted list of the requirements a section must satisfy (delete each before submitting)
#let req(..items) = text(red, list(..items.pos()))

#set page(columns: 2)


#place(top + center, scope: "parent", float: true)[
  *#text[Making Sense of The FitBit Sleep Score]* \
  #text(
    .7em,
  )[Christian Anderson, #today.display("[day] [month repr:long] [year]")#link("https://github.com/canderson318/BIOS611_final", image("github.svg", height: .9em))]
  #align(left)[
    #set text(size: 11pt)
    #underline[*Abstract.*]
    Wearable devices report a proprietary sleep score with unknown inputs, which limits its usefulness for deciding how daily behavior affects sleep. I harmonized one person's Fitbit data from Google Takeout into daily measurements (93 nights with sleep records, 130 candidate features) and modeled the sleep score with lasso regression, choosing the penalty by repeated cross-validation. Because lasso estimates are biased, I summarized their variability with bootstrap resampling and tested each coefficient with a permutation test. Selected sleep features were then modeled as outcomes of daily activity and physiology. Sleep efficiency and time below resting heart rate were significant predictors of sleep score. Sleep duration and sleep start time were also selected frequently, with intervals that excluded zero. Activity showed mixed association with sleep: higher activity associated with lower sleep efficiency and fewer hours asleep, whereas a higher maximum calorie burn went with more REM and deep sleep. The sleep score is largely explained by a few interpretable sleep features, but the hypothesis that activity improves sleep was not supported.
    // #underline[*Keywords.*]
  ]
]

= Introduction
// #req(
//   "~0.5 page",
//   "Brief background of the project/data",
//   "Why the question matters (motivation, prior work, cite references)",
//   "Formal scientific writing style",
// )

Wearable health tracking technology has changed how we perceive our health.
Consumers are now able to continuously monitor biometrics and activities in ways people would never have imagined 20 years ago.
Once a simple stop-watch was all one used to evaluate their health and test their ability, now regular people and athletes alike utilize measures like VO2Max, stress, respiration rate, temperature, calories, steps, and most importantly heart rate, which most others are derived from.
These readouts influence a user's daily choices, but the algorithms behind them are proprietary so we don't know what specifically influences them.
Moreover, the large variety of device models developed by independent companies means these algorithms are not consistent.
Device to device, even among devices produced by the same manufacturer have large variability among their measurements.
The direct readouts are therefore only interpretable within each technology's own ecosystem, creating siloed information that becomes meaningless when comparing it between devices, companies, and algorithms.
Thus it is important to understand these readouts which are becoming more influential in our daily lives as multifactoral combination of physiology, routine, and daily choice.

Sleep has a major impact on all aspects of a person's daily life.
Thus this paper's goal is to learn which daily, actionable changes lead to good sleep.
Doing so first requires understanding what the sleep score means by looking at what it consists of.
Error compounds as estimated features are aggregated together and each feature is itself an estimate.
It is not possible to evaluate if `sleep score` is a valid metric, therefore this analysis assumes that it is as an accurate measure of sleep quality _a priori_.
Knowing which aspects of sleep the score rewards would let me prioritize them and inform decisions such as whether to exercise.

These features are numerous and correlated (n = 93, p = 130/11 (overall/sleep-related)), so the score is modeled with lasso regression, which stabilize estimates and selects a sparse set of drivers.

= Hypothesis
// #req(
//   "~0.125 page",
//   "Clearly state the one specific research question examined in the analysis",
//   "State the hypothesis (direction of the expected effect)",
//   "If longitudinal: compare two chosen time points or use a cross-sectional association",
// )
Exercise has been found to provide benefits for total sleep time, sleep onset latency and sleep efficiency, and a moderate benefit for sleep quality. @Kredlow2015-dx
#enum(
  numbering: "i",
  [_I hypothesize that FitBit's `sleep_score` can be decomposed into a set of interpretable low-level features which describe my sleep quality._],
  [_I hypothesize that physical activity will increase my overall sleep quality._],
)


= Materials and Methods
// #req(
//   "~0.25 page",
//   "Describe the study / data set and how the data were collected",
//   "Study design, whether randomization was stratified, etc.",
//   "Sample size; variables used (outcome, exposure, covariates)",
//   "Handling of missing data and any exclusions",
// )
Data was downloaded using Google's 'Google Takeout' service and harmonized to consist of day-level measurements where granular measures like per-second heart-rate were summarized by their mean, median, maximum, minimum, and standard deviation (@tab:1).
Variables were chosen by referencing a notebook created by Riley Svensson @SvenssonUnknown-yy where they reverse engineer the FitBit's sleep score using various models.
Some features used in the model were calculated from others, most importantly, sleep efficiency.
These features can be defined as follows:
- *hours*: time asleep, in hours.
- *rem*: REM share of sleep, as a fraction
- *deep*: deep-sleep minutes divided by minutes asleep.
- *hrbr*: percent of sleep below resting heart-rate.
- *hours_rem*, hours_deep, hours_hrbr: each absolute amount of sleep (for example, hours of REM).
- *total_sleep*: length of whole time in bed.
- *sleep_rate*: hours / total_sleep; sleep efficiency.
- *sleep_start*, sleep_end: clock hour of falling asleep and waking (start can exceed 24 after midnight).

#let t1 = json("../out/tab1.json")
#let t1-cols = ("Mean", "Median", "Standard Deviation", "95%CI", "Min/Max")
#let t1-head = ([Mean], [Median], [SD], [95% interval], [Min, Max])
#let t1-cell(v) = if type(v) == array { [#v.at(0), #v.at(1)] } else { [#v] }
#let t1-vars = t1.pairs().filter(((k, v)) => type(v) == dictionary) // summary rows
#let t1-n = t1.pairs().filter(((k, v)) => type(v) != dictionary)    // scalar counts

#figure(
  text(size: 8pt, table(
    columns: (auto, 1fr, auto, 1fr, auto, auto),
    align: (left, center, center, center, center, center),
    stroke: none,
    inset: 2pt,
    table.hline(),
    table.header([*Variable*], ..t1-head.map(h => [*#h*])),
    table.hline(),
    ..t1-vars
      .map(((k, v)) => (
        [#k.replace("Average ", "")],
        ..t1-cols.map(c => t1-cell(v.at(c))),
      ))
      .flatten(),
    table.hline(),
  )),
  caption: [Summary of nightly sleep (#t1-n.map(((k, v)) => [#k: #v]).join("; ")). Duration in minutes; start and end in clock hours.],
) <tab:1>

= Statistical Analyses
// #req(
//   "~0.25 page (analysis plan)",
//   "Describe the statistical methods used and why they are appropriate (uncorrelated data; difference as the outcome if longitudinal)",
//   "Level of significance",
//   "Resampling: bootstrap sampling distribution of at least one parameter estimate related to the question, OR a permutation-test p-value for the comparison (state the number of resamples and the seed)",
//   "Software used and version",
// )

Sleep score should not associate with many features as there are very few sleep features to begin with, but a linear model would likely find associations between every feature and the outcome.
Thus a linear regression model using the L1 penalty (Lasso) was used to identify a subset of features which explain sleep score.
This model shrinks coefficients to zero if they are not important to the model leaving behind fewer (sparse) estimates which are more robust to new data (bias vs. variance tradeoff).
Repeated K-fold cross-validation was used to identify the optimal shrinkage parameter based on the average test $R^2$ across folds.
It is unwise to perform statistical inference on Lasso estimates as they are biased by the regularization process.
Therefore, estimates were bootstrapped at a fixed shrinkage to estimate each coefficient's variability (@boot) and a permutation test was performed to determine the significance of each effect (@perm-test) .
To test how how these features associate with non-sleep features, the top model terms were used as the responses in a models that fit against all numeric features.
@tab:3 shows each the top three predictors for each sleep metric.

= Results
// #req(
//   "~1.25 page",
//   "Summary of the results of the analysis",
//   "Reference every table and figure in the text",
// )
// #req(
//   "Table 1: summarizes the data included; informative title and labels; good formatting (by group if applicable)",
// )

@boot shows the bootstrapped coefficients from the lasso model.
We can see shrinkage at work as each iteration the model either chooses or disregards the parameter creating a bi-modal distribution with a major region centered on zero.
Each iteration makes a 'choice' per parameter; these can be summarized by calculating the frequency each parameter was included in the model (@sel-freq).
Re-running this model on a perumuted outcome (n_perm=999) identified hours below resting heart-rate (hours_hrbr) and sleep efficiency (sleep_rate; cut-off in figure) as significant predictors of sleep score.
Sleep efficiency (sleep_rate), hours below resting heart-rate (hours_hrbr), duration (hours), and sleep start time (sleep_start) had the strongest association with sleep score as they were selected most often and had consistent weights with their confidence intervals not crossing zero.
Sleep duration (hours) are higher on fridays (0.49) and lower when the daily minimum of steps is higher (-0.25) (@tab:3).
REM duration decreases as resting heart rate increases during sleep (-0.16) and increases with a larger daily calorie burn maximum (0.13).
We saw that sleep start time was important in the first model and now we can see that Tuesdays (0.38) and days with higher max calorie burn (0.16) have a larger sleep-start, i.e. bedtime is later.
Additionally, sleep rate has a negative relationship with activity, specifically active kilocalories (-0.2) and average distance (-0.1) reduce sleep efficiency, while step-count variability increases it (0.05), albeit marginally.

#figure(
  align(center, image("../out/lasso_coef_boot_ridgeline.pdf", width: 105%)),
  caption: [Bootstrapped lasso coefficients.],
) <boot>
#figure(
  align(center, image("../out/lasso_selection_frequency.pdf", width: 105%)),
  caption: [Lasso parameter selection frequencies (mean(coef==0)).],
)<sel-freq>
#figure(
  align(center, image("../out/lasso_volcano.pdf", width: 105%)),
  caption: [Permutation test of lasso estimates.],
)<perm-test>


// top lasso terms per response: out/top_terms.json = [{response, term, coef, median, lo, hi}, ...] (written by src/05_sleep_model.py)
#let t3 = json("../out/top_terms.json")
#let t3-num(x) = if x == 0 { [0] } else { [#calc.round(x, digits: 2)] }
#let t3-resp = t3.map(r => r.response).dedup()
#let subs = (
  ("steps_steps", "steps"),
  ("energy_burned", ""),
  ("beats_per_minute", ""),
  ("body_temperature_temperature_", ""),
  ("calories_calories", "calories"),
  ("distance_distance", "distance"),
)
#let clean-name(s) = subs.fold(s, (acc, (from, to)) => acc.replace(from, to)).replace("_", " ").trim()
#let t3-rows = (
  t3-resp
    .map(resp => {
      let rs = t3.filter(r => r.response == resp)
      rs
        .enumerate()
        .map(((i, r)) => (
          ..if i == 0 { (table.cell(rowspan: rs.len(), align: left + horizon)[#resp.replace("_", " ")],) } else { () },
          text(1em)[#clean-name(r.term)],
          t3-num(r.coef),
          t3-num(r.median),
          [(#t3-num(r.lo), #t3-num(r.hi))],
          table.hline(stroke: if i == rs.len() - 1 { .5pt } else { 0pt }),
        ))
    })
    .flatten()
)

#figure(
  text(size: 8pt, table(
    columns: (1fr, 2fr, 1fr, 1fr, 1.2fr),
    align: (left, left, center, center, center),
    stroke: none,
    inset: 2pt,
    table.hline(),
    table.header([*Response*], [*Term*], [*Lasso coef.*], [*Boot. median*], [*95% CI*]),
    table.hline(),
    ..t3-rows,
  )),
  caption: [Top three terms per response from the lasso. CI is the 2.5th and 97.5th bootstrap percentile.],
) <tab:3>


// #figure(align(center, image("../out/")))
// As a comparison, an _ad hoc_ feature selection approach was used to create a reduced model.
// This model was chosen by scoring every permuted combination of the features used in the lasso model where the 'optimal' model had the lowest MSE with the fewest parameters (aka the elbow method).
// In @tab:2 we see time spent in deep sleep (hours_deep), hours below resting heart rate (hours_hrbr), and sleep efficiency (sleep_rate) are significantly related to sleep score when using a constrained model with no shrinkage.
//
// // simple model: {"Estimate": {term: b}, "SE": {...}, "t": {...}, "p": {...}, "Adjusted R2": r2}
// #let t2 = json("../out/simple_model_summary.json")
// #let t2-p(p) = if p < 0.001 { [\<0.001] } else { [#p] } // p is stored rounded to 3 decimals
// #let t2-rows = (
//   t2
//     .Estimate
//     .keys()
//     .map(k => (
//       [#k.replace("_", " ")],
//       [#t2.Estimate.at(k)],
//       [#t2.SE.at(k)],
//       [#t2.t.at(k)],
//       t2-p(t2.p.at(k)),
//     ))
// )
//
// #figure(
//   text(size: 8pt, table(
//     columns: (auto, 1fr, 1fr, 1fr, 1fr),
//     align: (left, center, center, center, center),
//     stroke: none,
//     inset: 2pt,
//     table.hline(),
//     table.header([*Term*], [*Estimate*], [*SE*], [*t*], [*p*]),
//     table.hline(),
//     ..t2-rows.flatten(),
//     table.hline(),
//   )),
//   caption: [Simple linear model: coefficient estimates, standard errors, $t$ statistics, and $p$-values. Adjusted $R^2 = #t2.at("Adjusted R2")$.],
// ) <tab:2>


= Discussion and Conclusion
// #req(
//   "~0.375 page",
//   "Interpretation of results in the context of the problem: analytic results are presented in Results, then possible relationships or causes are discussed here",
//   "Conclusion that answers the research question",
// )
In this analysis, sleep score was modeled as a function of sleep metrics, and these were then modeled as a function of external factors in order to understand how daily physiological factors influence sleep quality.
Sleep efficiency, sleep start, and hours spent below resting heart rate appear to be the most important factors for sleep quality.
By connecting these to non-sleep biometrics, I identified measures which could be causally tied to these sleep outcomes.
Surprisingly, activity seems to have a mixed-to-negative relationship with sleep quality.
Minutes spent very active (-0.07) and the daily maximum body temperature (-0.17), both of which rise with activity, were negatively associated with sleep score, and a higher minimum step count was associated with fewer hours asleep (-0.25) and fewer hours of deep sleep (-0.11).
Higher active energy burned and distance traveled were also associated with lower sleep efficiency (-0.20 and -0.10), although those intervals include zero.
In contrast, a higher daily maximum of active energy burned went with more REM and deep sleep (0.13 and 0.19).
The hypothesis that physical activity increases my overall sleep quality was therefore not supported, while the score did decompose into a few interpretable sleep features (sleep efficiency, time below resting heart rate, duration, and sleep start), which is consistent with the first hypothesis.

== Limitations and Future Directions

These are associations in observational data, so they do not show that activity causes poorer sleep; for example, days with more activity may also be days with later bedtimes.
Extracting more features from the data, like time of exercise, frequency of movement, duration of sedentary behavior, etc. could clarify these relationships further.
I only have data on myself so the findings may not generalize to other people, devices, or seasons, and 93 nights is small relative to the 130 candidate features, which limits power and makes the selected features unstable.
Consecutive nights are also likely correlated, but the bootstrap and permutation tests resampled nights as if they were independent, so the intervals are probably too narrow.
This model assumes `overall sleep score` is a meaningful and accurate measure of sleep quality, which reduces sleep down to a numerical score when people may have poor scoring sleep that is still restful and rejuvenating.
Confidence intervals are currently calculated across all bootstrap replicates, including iterations where parameters are dropped by their estimates being set to zero.
These could alternatively be calculated on only the non-zero values (with an increase in boostrap replicates) to yeild more accurate measures of estimate variability.
The fitted features could also be compared with those from other devices to help understand how their algorithms work, and a longer record or an intervention would be needed to say anything is actually causal.

// #pagebreak()

#bibliography(title: "References", "refs.bib", style: "nature")


#set page(columns: 1)
= Supplemental Materials
// #show figure: it => align(left, [#it])
#set figure(numbering: n => "S" + str(n))
#counter(figure.where(kind: image)).update(0)

// #req("Optional: supporting figures/tables")

= Appendix

== Code
Code is available on my #link("https://github.com/canderson318/BIOS611_final", "Github").
//
// {
//     echo '```python'
//     find src -name '*.py' -not -path '*/__pycache__/*' | sort | while IFS= read -r f; do
//       printf '\n# ———— %s\n' "$f"
//       cat "$f"
//     done
//     echo '```'
//   } >> content/main.typ

#set text(.8em)

```python

# ———— src/01_harmonize.py
"""
Harmonize every physical-health source in in/Takeout into ONE row-per-day dataframe.

Day key: America/Denver calendar date. Sleep is keyed on wake-up (sleep_end) date.
Daily-summary files (timestamp at 00:00Z) are keyed on their stated date as-is.
Minute-level series are summarised per day as mean/std/min/max (+ n, sum where meaningful).

Out:  out/daily_health.csv, out/daily_health.parquet
"""
from functools import reduce
from pathlib import Path
import re

import numpy as np
import pandas as pd

TZ = "America/Denver"
ROOT = Path("/Users/canderson/Documents/school/BIOS6011/assignments/final")
BASE = ROOT / "in" / "Takeout" / "Google Health"
PA = BASE / "Physical Activity_GoogleData"
HF = BASE / "Health Fitness Data_GoogleData"
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)

STATS = ["mean", "std", "min", "max"]


# ———— helpers ————
def slug(s):
    return re.sub(r"[^0-9a-z]+", "_", str(s).lower()).strip("_")


def read_files(folder, daily=False):
    """Concat all data CSVs in a folder. Time-series files are *_YYYY-MM-DD.csv; daily files are any csv."""
    folder = Path(folder)
    pat = "*.csv" if daily else "*_20??-??-??.csv"
    files = sorted(folder.glob(pat))
    frames = [pd.read_csv(f) for f in files if f.stat().st_size > 0]
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates()

def utc(s):
    return pd.to_datetime(s, utc=True, format="ISO8601")


def local_day(s):
    """UTC timestamps -> naive local (Denver) calendar date at midnight."""
    return utc(s).dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()


def numeric_cols(df, skip=("timestamp", "date", "data source")):
    return [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]


def minute_stats(name, sums=(), folder=None):
    """Generic minute-level numeric series -> per-day <name>_<col>_<stat>, <name>_n (+ sums)."""
    df = read_files(PA / (folder or name))
    if df.empty:
        print(f"  [skip] {name}: no data")
        return None
    df["date"] = local_day(df["timestamp"])
    cols = numeric_cols(df)
    g = df.groupby("date")
    out = g[cols].agg(STATS)
    out.columns = [f"{slug(name)}_{slug(c)}_{s}" for c, s in out.columns]
    out[f"{slug(name)}_n"] = g.size()
    for c in sums:
        out[f"{slug(name)}_{slug(c)}_sum"] = g[c].sum()
    print(f"  {name}: {len(df):,} rows, {out.shape[0]} days")
    return out.reset_index()


def pivot_by_category(name, cat_col, val_col=None, how="sum", folder=None):
    """Per-day sum (of val_col) or row count per category value."""
    df = read_files(PA / (folder or name))
    if df.empty:
        print(f"  [skip] {name}: no data")
        return None
    df["date"] = local_day(df["timestamp"])
    if val_col is None:
        p = df.groupby(["date", cat_col]).size().unstack(fill_value=0)
    else:
        p = df.groupby(["date", cat_col])[val_col].agg(how).unstack(fill_value=0)
    p.columns = [f"{slug(name)}_{slug(c)}" for c in p.columns]
    p[f"{slug(name)}_total"] = p.sum(axis=1)
    print(f"  {name}: {len(df):,} rows, {p.shape[0]} days")
    return p.reset_index()


def daily_file(name, folder, fname=None, skip_cols=()):
    """Daily-summary csv (timestamp is 00:00Z of the stated date) -> per-day numeric columns."""
    folder = PA / folder
    files = [folder / fname] if fname else [f for f in sorted(folder.glob("*.csv"))]
    files = [f for f in files if f.exists() and f.stat().st_size > 0]
    if not files:
        print(f"  [skip] {name}: no csv")
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if df.empty:
        print(f"  [skip] {name}: empty")
        return None
    df["date"] = utc(df["timestamp"]).dt.tz_localize(None).dt.normalize()
    cols = [c for c in numeric_cols(df) if c not in skip_cols]
    out = df.groupby("date")[cols].mean()
    out.columns = [f"{slug(name)}_{slug(c)}" for c in out.columns]
    print(f"  {name}: {len(df)} rows, {out.shape[0]} days")
    return out.reset_index()


def hr_zone_bounds():
    """Daily HR zones file stores a JSON-ish string per day -> min/max bpm columns per zone."""
    f = PA / "Daily Heart Rate Zones" / "daily_heart_rate_zones.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    df["date"] = utc(df["timestamp"]).dt.tz_localize(None).dt.normalize()
    pat = re.compile(r'"heart_rate_zone_type": (\w+), "min_heart_rate_bpm": (\d+), "max_heart_rate_bpm": (\d+)')
    rows = []
    for d, txt in zip(df["date"], df["heart_rate_zone"]):
        r = {"date": d}
        for z, lo, hi in pat.findall(str(txt)):
            r[f"hr_zone_{z.lower()}_min_bpm"], r[f"hr_zone_{z.lower()}_max_bpm"] = int(lo), int(hi)
        rows.append(r)
    print(f"  Daily HR Zones: {len(rows)} days (parsed)")
    return pd.DataFrame(rows).groupby("date").last().reset_index()


# ———— minute-level metrics ————
def activity_level():
    df = read_files(PA / "Activity Level")
    if df.empty:
        return None
    levels = ["SEDENTARY", "LIGHTLY_ACTIVE", "MODERATELY_ACTIVE", "VERY_ACTIVE"]
    df["date"] = local_day(df["timestamp"])
    df["ord"] = df["level"].map({l: i for i, l in enumerate(levels)})
    p = df.groupby(["date", "level"]).size().unstack(fill_value=0).reindex(columns=levels, fill_value=0)
    p.columns = [f"activity_level_min_{slug(c)}" for c in p.columns]
    p["activity_level_n"] = p.sum(axis=1)
    o = df.groupby("date")["ord"].agg(STATS)
    o.columns = [f"activity_level_ord_{s}" for s in STATS]
    print(f"  Activity Level: {len(df):,} rows")
    return p.join(o).reset_index()


def micro_stillness():
    df = read_files(PA / "Micro Stillness")
    if df.empty:
        return None
    df["date"] = local_day(df["timestamp"])
    df["still"] = df["still"].astype(str).str.lower().eq("true")
    g = df.groupby("date")["still"]
    print(f"  Micro Stillness: {len(df):,} rows")
    return pd.DataFrame({"micro_stillness_frac": g.mean(), "micro_stillness_n": g.size()}).reset_index()


def sedentary_periods():
    """Split periods at local midnight so each day gets its own sedentary minutes."""
    df = read_files(PA / "Sedentary Period")
    if df.empty:
        return None
    s = utc(df["start time"]).dt.tz_convert(TZ).dt.tz_localize(None)
    e = utc(df["end time"]).dt.tz_convert(TZ).dt.tz_localize(None)
    rows = []
    for a, b in zip(s, e):
        d = a.normalize()
        while d <= b:
            lo, hi = max(a, d), min(b, d + pd.Timedelta(days=1))
            if hi > lo:
                rows.append((d, (hi - lo).total_seconds() / 60))
            d += pd.Timedelta(days=1)
    x = pd.DataFrame(rows, columns=["date", "min"])
    g = x.groupby("date")["min"]
    print(f"  Sedentary Period: {len(df)} periods")
    return pd.DataFrame({
        "sedentary_period_minutes": g.sum(),
        "sedentary_period_count": g.size(),
        "sedentary_period_longest_min": g.max(),
    }).reset_index()


def swim():
    df = read_files(PA / "Swim Lengths Data")
    if df.empty:
        return None
    df["date"] = local_day(df["timestamp"])
    g = df.groupby("date")
    print(f"  Swim Lengths Data: {len(df)} rows")
    return pd.DataFrame({"swim_lengths": g.size(), "swim_stroke_count": g["stroke count"].sum()}).reset_index()


def gps():
    df = read_files(PA / "Gps Location")
    if df.empty:
        return None
    df["date"] = local_day(df["timestamp"])
    g = df.groupby("date")["altitude"]
    out = g.agg(STATS)
    out.columns = [f"gps_altitude_m_{s}" for s in STATS]
    out["gps_n"] = g.size()
    print(f"  Gps Location: {len(df):,} rows (lat/lon omitted)")
    return out.reset_index()


def altitude():
    out = minute_stats("Altitude", sums=["gain"])
    if out is not None:
        out = out.rename(columns={"altitude_gain_sum": "altitude_gain_mm_sum"})
    return out


def resp_sleep_summary():
    df = read_files(PA / "Respiratory Rate Sleep Summary")
    if df.empty:
        return None
    df["date"] = local_day(df["timestamp"])
    cols = numeric_cols(df)
    out = df.groupby("date")[cols].mean()
    out.columns = [f"resp_sleep_{slug(c)}" for c in out.columns]
    print(f"  Respiratory Rate Sleep Summary: {len(df)} rows")
    return out.reset_index()


# ———— sleep ————
def read_hf(prefix):
    files = sorted(HF.glob(f"{prefix}_*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def sleep():
    sl = read_hf("UserSleeps")
    if sl.empty:
        return None
    for c in ["sleep_start", "sleep_end"]:
        sl[c] = utc(sl[c]).dt.tz_convert(TZ)
    sl["sleep_last_updated"] = utc(sl["sleep_last_updated"])
    sl["algo"] = pd.to_numeric(sl["algorithm_version"].astype(str).str.extract(r"(\d+)$")[0]).fillna(0).astype(int)
    # v1/v2 re-detect the same night with slightly different start/end. Priority per overlapping group:
    # has a sleep score > newer algorithm > most recently updated. (Scores are attached to only one of the
    # sessions, often the v1 STAGES one, so ranking by algorithm alone would discard them.)
    scored = set(read_hf("UserSleepScores").get("sleep_id", []))
    sl["has_score"] = sl["sleep_id"].isin(scored)
    order = ["has_score", "algo", "sleep_last_updated"]
    sl = sl.sort_values(order).drop_duplicates("sleep_id", keep="last")
    kept, drop = [], []
    for i, r in sl.sort_values(order, ascending=False).iterrows():
        if any(r["sleep_start"] < k_end and r["sleep_end"] > k_start for k_start, k_end in kept):
            drop.append(i)
        else:
            kept.append((r["sleep_start"], r["sleep_end"]))
    sl = sl.drop(index=drop)
    sl["date"] = sl["sleep_end"].dt.tz_localize(None).dt.normalize()

    # scores (one per sleep_id; keep latest)
    sc = read_hf("UserSleepScores")
    if not sc.empty:
        sc["score_time"] = utc(sc["score_time"])
        sc = sc.sort_values("score_time").drop_duplicates("sleep_id", keep="last")
        keep = ["sleep_id", "overall_score", "duration_score", "composition_score", "revitalization_score",
                "sleep_time_minutes", "deep_sleep_minutes", "rem_sleep_percent", "resting_heart_rate",
                "sleep_goal_minutes", "waso_count_long_wakes", "waso_count_all_wake_time",
                "restlessness_normalized", "hr_below_resting_hr"]
        sl = sl.merge(sc[keep], on="sleep_id", how="left")

    # stages -> minutes per stage per sleep_id (latest algorithm only)
    st = read_hf("UserSleepStages")
    if not st.empty:
        st["s"], st["e"] = utc(st["sleep_stage_start"]), utc(st["sleep_stage_end"])
        st["mins"] = (st["e"] - st["s"]).dt.total_seconds() / 60
        st = st.drop_duplicates("sleep_stage_id")
        st = st[st["algorithm_version"] == st.groupby("sleep_id")["algorithm_version"].transform("max")]
        pm = st.groupby(["sleep_id", "sleep_stage_type"])["mins"].sum().unstack(fill_value=0)
        pm.columns = [f"stage_min_{slug(c)}" for c in pm.columns]
        pm["stage_transitions"] = st.groupby("sleep_id").size()
        sl = sl.merge(pm.reset_index(), on="sleep_id", how="left")

    def hour_adj(t):  # hours past noon, so 23:30 -> 23.5 and 01:00 -> 25 (as in 03/04.py)
        h = t.dt.hour + t.dt.minute / 60
        return h.where(h >= 12, h + 24)

    sl["sleep_start_hour"] = hour_adj(sl["sleep_start"])
    sl["sleep_end_hour"] = sl["sleep_end"].dt.hour + sl["sleep_end"].dt.minute / 60

    sl = sl.sort_values(["date", "minutes_in_sleep_period"])
    main = sl.drop_duplicates("date", keep="last")
    naps = sl[~sl["sleep_id"].isin(main["sleep_id"])]
    nap_agg = naps.groupby("date").agg(nap_count=("sleep_id", "size"), nap_minutes_asleep=("minutes_asleep", "sum"))

    drop = ["sleep_id", "sleep_created", "sleep_last_updated", "algo", "start_utc_offset", "end_utc_offset",
            "sleep_start", "sleep_end", "sleep_type", "data_source", "algorithm_version", "has_score"]
    main = main.assign(sleep_algorithm=main["algo"], sleep_type_main=main["sleep_type"])
    main = main.drop(columns=[c for c in drop if c in main.columns])
    main = main.rename(columns={c: f"sleep_{c}" for c in main.columns
                                if c != "date" and not c.startswith(("sleep_", "stage_"))})
    out = main.merge(nap_agg.reset_index(), on="date", how="left")
    out[["nap_count", "nap_minutes_asleep"]] = out[["nap_count", "nap_minutes_asleep"]].fillna(0)
    print(f"  Sleep: {len(sl)} sessions -> {len(out)} days ({len(naps)} nap/extra sessions)")
    return out


# ———— exercises + stress ————
def exercises():
    ex = read_hf("UserExercises")
    if ex.empty:
        return None
    ex["start"], ex["end"] = utc(ex["exercise_start"]), utc(ex["exercise_end"])
    ex["date"] = ex["start"].dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    ex["dur_min"] = (ex["end"] - ex["start"]).dt.total_seconds() / 60
    ex = ex.drop_duplicates("exercise_id")
    num = lambda c: pd.to_numeric(ex[c], errors="coerce") if c in ex else pd.Series(np.nan, index=ex.index)
    ex = ex.assign(cal=num("tracker_total_calories"), steps=num("tracker_total_steps"),
                   dist=num("tracker_total_distance_mm"), alt=num("tracker_total_altitude_mm"),
                   avg_hr=num("tracker_avg_heart_rate"), peak_hr=num("tracker_peak_heart_rate"))
    g = ex.groupby("date")
    print(f"  Exercises: {len(ex)}")
    return pd.DataFrame({
        "exercise_count": g.size(), "exercise_minutes": g["dur_min"].sum(),
        "exercise_calories": g["cal"].sum(min_count=1), "exercise_steps": g["steps"].sum(min_count=1),
        "exercise_distance_mm": g["dist"].sum(min_count=1), "exercise_altitude_mm": g["alt"].sum(min_count=1),
        "exercise_avg_hr": g["avg_hr"].mean(), "exercise_peak_hr": g["peak_hr"].max(),
        "exercise_names": g["activity_name"].agg(lambda x: ";".join(sorted(set(x.dropna())))),
    }).reset_index()


def stress():
    f = BASE / "Stress Score" / "Stress Score.csv"
    if not f.exists() or f.stat().st_size == 0:
        return None
    df = pd.read_csv(f)
    if df.empty:
        return None
    df["date"] = pd.to_datetime(df["DATE"]).dt.normalize()
    df = df.drop(columns=["DATE", "UPDATED_AT", "STATUS", "CALCULATION_FAILED"], errors="ignore")
    df.columns = [c if c == "date" else f"stress_{slug(c).replace('stress_score', 'score')}" for c in df.columns]
    print(f"  Stress Score: {len(df)} rows")
    return df.groupby("date").mean(numeric_only=True).reset_index()


# ———— assemble ————
def build():
    print("Loading…")
    frames = [
        # minute-level numeric
        minute_stats("Steps", sums=["steps"]),
        minute_stats("Heart Rate"),
        minute_stats("Heart Rate Variability"),
        minute_stats("Body Temperature"),
        altitude(),
        minute_stats("Calories", sums=["calories"]),
        minute_stats("Active Energy Burned", sums=["Kilocalories"]),
        minute_stats("Distance", sums=["distance"]),
        minute_stats("Floors", sums=["floors"]),
        minute_stats("Speed"),
        minute_stats("Live Pace", sums=["steps", "distance millimeters", "altitude gain millimeters"]),
        minute_stats("Active Minutes", sums=["light", "moderate", "very"]),
        # minute-level categorical
        activity_level(),
        pivot_by_category("Active Zone Minutes", "heart rate zone", "total minutes"),
        pivot_by_category("Calories In Heart Rate Zone", "heart rate zone type", "kcal"),
        pivot_by_category("Time In Heart Rate Zone", "heart rate zone type"),
        micro_stillness(),
        sedentary_periods(),
        swim(),
        gps(),
        resp_sleep_summary(),
        # daily summaries
        daily_file("Daily HRV", "Daily Heart Rate Variability"),
        daily_file("Daily Resting HR", "Daily Resting Heart Rate"),
        daily_file("Daily Respiratory Rate", "Daily Respiratory Rate"),
        daily_file("Daily VO2 Max", "Daily Vo2 Max"),
        daily_file("VO2 Max", "Vo2 Max"),
        daily_file("Daily Sleep Temp", "Daily Sleep Temperature Derivations"),
        hr_zone_bounds(),
        daily_file("Run VO2 Max", "Run Vo2max"),
        # sleep, exercise, stress
        sleep(),
        exercises(),
        stress(),
    ]
    frames = [f for f in frames if f is not None and len(f)]
    df = reduce(lambda a, b: a.merge(b, on="date", how="outer"), frames).sort_values("date").copy()
    assert df["date"].is_unique, "duplicate dates after join"
    full = pd.date_range(df["date"].min(), df["date"].max(), freq="D", name="date")
    df = df.set_index("date").reindex(full).reset_index().copy()
    df.insert(1, "dow", df["date"].dt.day_name())
    return df.copy()


def main():
    df = build()
    df.to_csv(OUT / "daily_health.csv", index=False)
    try:
        df.to_parquet(OUT / "daily_health.parquet", index=False)
    except ImportError:
        print("pyarrow missing -> parquet skipped (uv add pyarrow)")
    print(f"\nShape: {df.shape}  {df['date'].min().date()} -> {df['date'].max().date()}")
    nn = df.notna().sum()
    print(f"Columns with no data: {list(nn[nn == 0].index)}")
    with pd.option_context("display.max_rows", None):
        print(nn.sort_values(ascending=False).to_string())
    print(f"\nWrote {OUT/'daily_health.csv'}")
    return df


if __name__ == "__main__":
    main()

# ———— src/02_clean.py
"""feature curation + imputation.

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

# ———— src/03_svd_cluster.py
"""SVD + feature clustering.

in : out/02.parquet
out: out/03.parquet               (02 columns + PC score columns PC0..PCk)
     out/03_loadings.parquet      (right singular vectors, PCs x features)
     out/03_feature_clusters.csv  (feature -> cluster)
     out/loadings.pdf, dendrogram.pdf, biplot.pdf
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score

import matplotlib as mpl
# mpl.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path("/Users/canderson/Documents/school/BIOS6011/assignments/final")
OUT = ROOT / "out"
sys.path.insert(0, str(ROOT))


def cluster_features(X, method='average', k_range=range(2, 30), how='silhouette'):
    # 1) correlation distance between features (sign-agnostic: 1-|r|)
    C = X.corr().abs().fillna(0).values
    D = 1 - C
    np.fill_diagonal(D, 0)
    D = (D + D.T) / 2                                   # remove float asymmetry
    Z = hierarchy.linkage(squareform(D, checks=False), method=method)
    # 2) pick k
    kmax = min(max(k_range), len(D) - 1)
    ks = [k for k in k_range if 2 <= k <= kmax]
    if how == 'silhouette':
        scores = [silhouette_score(D, hierarchy.fcluster(Z, k, 'maxclust'), metric='precomputed') for k in ks]
        k = ks[int(np.argmax(scores))]
        val = scores
    elif how == 'gap':                                  # biggest jump in merge height
        h = Z[:, 2]
        gaps = np.diff(h)[::-1][:kmax - 1]              # gap before the (j+1)-th last merge
        val = gaps
        k = int(np.argmax(gaps)) + 2
    labels = hierarchy.fcluster(Z, k, 'maxclust')
    return pd.Series(labels, index=X.columns, name='cluster'), Z, k, (ks,val)

def biplot(Vt, names, s=None, pcs=(0, 1), scl=1.0, top=25, figsize=(15, 15), pad=0.15,
            clusters=None, cmap='tab10'):
    top = Vt.shape[1] if top is None else top
    i, j = pcs
    L = Vt[[i, j], :].T * scl
    L = L * (s[[i, j]] / s[[i, j]].max()) if s is not None else L
    names = np.asarray(names)
    # color per feature from its cluster label (aligned by name)
    if clusters is not None:
        lab = clusters.reindex(names).to_numpy()
        uniq = pd.unique(lab[~pd.isna(lab)])
        pal = plt.get_cmap(cmap if len(uniq) <= 10 else 'tab20')
        cmap_d = {c: pal(n % pal.N) for n, c in enumerate(sorted(uniq))}
        colors = [cmap_d.get(c, 'lightgrey') for c in lab]
    else:
        colors = ['C0'] * len(names)
    length = np.hypot(L[:, 0], L[:, 1])
    idx = np.argsort(length)[::-1][:top]
    fig, ax = plt.subplots(figsize=figsize)
    ax.axhline(0, ls='--', c='grey', lw=.8, zorder=0)
    ax.axvline(0, ls='--', c='grey', lw=.8, zorder=0)
    for k in idx:
        x, y = L[k]
        ax.annotate("", xy=(x, y), xytext=(0, 0), zorder=2,
                    arrowprops=dict(arrowstyle='-|>', lw=1.2, alpha=.85, color=colors[k]))
        ax.annotate(names[k], xy=(x, y), xytext=(4 * np.sign(x), 4 * np.sign(y)),
                    textcoords='offset points', fontsize=9, color=colors[k],
                    ha='left' if x >= 0 else 'right', va='bottom' if y >= 0 else 'top',
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=.7), zorder=3)
    if clusters is not None:                        # legend only for clusters actually drawn
        shown = sorted({lab[k] for k in idx if not pd.isna(lab[k])})
        ax.legend(handles=[mpl.lines.Line2D([0], [0], color=cmap_d[c], lw=2, label=f'cluster {c}') for c in shown],
                loc='upper right', fontsize=9, title='feature cluster')
    m = np.abs(L[idx]).max() * (1 + pad)
    ax.set_xlim(-m, m); ax.set_ylim(-m, m)
    ax.set_aspect('equal')
    ax.set_xlabel(f'PC{i}' + (f' ({s[i]**2 / (s**2).sum():.0%})' if s is not None else ''))
    ax.set_ylabel(f'PC{j}' + (f' ({s[j]**2 / (s**2).sum():.0%})' if s is not None else ''))
    fig.tight_layout()
    return fig, ax


# ——— load, standardize ———
df = pd.read_parquet(OUT / "02.parquet")
X = df.select_dtypes("number").copy()                # excludes dow / sleep_observed
X = X.sub(X.mean(axis=0), axis=1).div(X.std(axis=0), axis=1)
mask = X.var().notna() & X.var().gt(1e-16)
print((~mask).sum(), "variables with deficient variance")
X = X.loc[:, mask.values]

# ——— SVD ———
U, s, Vt = svds(X.values, k=min(X.shape) - 1)
ord = np.argsort(s)[::-1]
s, U, Vt = s[ord], U[:, ord], Vt[ord, :]
prop_var = np.cumsum(s**2) / (s**2).sum()
k_comp = np.argmin(np.abs(prop_var - 0.8))
U, s, Vt = U[:, :k_comp], s[:k_comp], Vt[:k_comp, :]

PCs = pd.DataFrame(U * s, X.index, [f"PC{i}" for i in range(k_comp)])

# ——— cluster features on right singular vectors ———
L = pd.DataFrame(Vt, ["PC" + str(i) for i in range(Vt.shape[0])], X.columns)

g = sns.clustermap(L, center=0, cmap="RdBu_r", figsize=(20, 10), xticklabels=1)
g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(), ha="right", rotation=60, fontsize=10)
g.fig.savefig(OUT / "loadings.pdf")

feature_clusters, Z, k, (ks, value) = cluster_features(L, how="silhouette")

plt.figure(figsize=(10, 7))
hierarchy.dendrogram(Z)
plt.title("Dendrogram")
plt.xlabel("Sample Index")
plt.ylabel("Distance")
plt.savefig(OUT / "dendrogram.pdf", bbox_inches="tight")

fig, ax = biplot(L.values, X.columns, s=s, top=100, pcs=(0, 1), clusters=feature_clusters)
fig.savefig(OUT / "biplot.pdf", bbox_inches="tight")

# ——— write ———
feature_clusters.sort_values().to_csv(OUT / "03_feature_clusters.csv")
L.to_parquet(OUT / "03_loadings.parquet")
out = df.join(PCs)
out.to_parquet(OUT / "03.parquet")
print(f"wrote {OUT / '03.parquet'}  shape={out.shape}  k_comp={k_comp}  n_feature_clusters={k}")

# ———— src/04_table1.py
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

# ———— src/05_sleep_model.py
"""sleep-score models (OLS / ridge / lasso) on the cleaned, imputed daily data.

in : out/03.parquet
out: figures in out/  (dow_sleep, point_leverage, *_residual, *_coef_boot_ridgeline, partial_resid_*_fit, )
"""
from collections import defaultdict
from pathlib import Path
import os
import sys
import json
from warnings import warn
from itertools import combinations
from joblib import Parallel, delayed

import numpy as np
from numpy.linalg import LinAlgError
import pandas as pd
from scipy import stats

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from plotnine import *

from sklearn.base import clone
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path("/Users/canderson/Documents/school/BIOS6011/assignments/final")

OUT = ROOT / "out"
sys.path.insert(0, str(ROOT))

from src.utils.ridge import Ridge
from src.utils.lasso import Lasso
from src.utils.ols import OLS
from src.utils.ridgeline import ridgeline
from src.utils.variance_forward_selection import TotalVarianceForwardSelector
from src.utils.plot_lm import *

def find_feat(x):feats = d.columns[d.columns.str.contains(x)].to_list(); return feats
def is_invertible(a): return a.shape[0] == a.shape[1] and np.linalg.matrix_rank(a) == a.shape[0]

# ——— load ———
d = pd.read_parquet(OUT / "03.parquet")
print(f"{int(d.sleep_observed.sum())}/{len(d)} nights have a real sleep record; the rest are imputed")

# ——— sleep by day of week (nights with a real record only) ———
d_obs = d[d.sleep_observed]
dur_summ = d_obs.groupby("dow")['sleep_minutes_asleep'].describe().reset_index()
dur_summ['ME_est'] = 1.96 * (dur_summ['std']/np.sqrt(dur_summ['count']))
dur_summ['ME'] = dur_summ['75%'] - dur_summ['25%']


sleep_start_summ = d_obs.groupby("dow")['sleep_start_hour'].describe().reset_index()
sleep_start_summ['ME_est'] = 1.96 * (sleep_start_summ['std']/np.sqrt(sleep_start_summ['count']))
sleep_start_summ['ME'] = sleep_start_summ['75%'] - sleep_start_summ['25%']

fig, ax1 = plt.subplots(figsize = (6,3))
ax2 = ax1.twinx()
err_args = dict(fmt='d--', capsize=10, )
x = np.arange(len(dur_summ.dow))
off = 0.08
e1 = ax1.errorbar(x - off, dur_summ['mean'].div(60), yerr=dur_summ['ME'].div(60), color='C0', label='Duration (h)',**err_args)
e2 = ax2.errorbar(x + off, sleep_start_summ['mean'], yerr=sleep_start_summ['ME'], color='C1', label='Start hour',**err_args)
e1 = ax1.scatter(x - off, dur_summ['50%'].div(60), color='C0', label='Duration (h)', marker = '_')
e2 = ax2.scatter(x + off, sleep_start_summ['50%'], color='C1', label='Start hour', marker = '_')
ax1.set_xticks(x, dur_summ.dow)
ax1.set_ylabel('Sleep duration (hours)', color='C0')
ax2.set_ylabel('Sleep start hour', color='C1')
ax1.tick_params(axis='y', colors='C0')
ax1.tick_params(axis='x', colors='C0',rotation = 45)
ax2.tick_params(axis='y', colors='C1')
ax1.set_title("Last night's sleep")
ax1.legend([e1, e2], ['Duration', 'Start hour'], loc='upper left')
fig.tight_layout()
fig.savefig(OUT / 'dow_sleep.pdf', bbox_inches='tight')

# \\\\
# \\\\
# ———— Model Sleep score
# \\\\
# \\\\
# %matplotlib inline

# look at most important features:
var_sel = TotalVarianceForwardSelector(variance_thresh=.95)
_ = var_sel.fit(d.select_dtypes('number').drop(columns = find_feat("PC")))

var_feats = pd.Series(var_sel.explained_variance_ratio_,var_sel.get_feature_names_out()).sort_values(ascending = False)
plt.figure(figsize = (10,3))
var_feats.plot.bar()
plt.tick_params(axis='x', labelsize=8)
plt.setp(plt.gca().get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
plt.show()


y_src = 'sleep_overall_score'
y_name = y_src

d_freq = d.asfreq('D') # full calendar, so a gap is NaN and not a misaligned neighbor

# ——— sleep block: the night that starts tonight (row d+1) → row d
S = pd.DataFrame(index=d_freq.index)
S['hours']       = d_freq['sleep_minutes_asleep'] / 60
S['rem']         = d_freq['sleep_rem_sleep_percent'] / 100
S['deep']        = d_freq['sleep_deep_sleep_minutes'] / d_freq['sleep_minutes_asleep']
S['hrbr']        = d_freq['sleep_hr_below_resting_hr']
S['hours_rem']   = S.hours * S.rem
S['hours_deep']  = S.hours * S.deep
S['hours_hrbr']  = S.hours * S.hrbr
S['total_sleep'] = d_freq['sleep_minutes_in_sleep_period'] / 60
S['sleep_rate']  = S.hours / S.total_sleep # proportion of duration asleep
S['sleep_start']  = d.sleep_start_hour
S['sleep_end']  = d.sleep_end_hour
S[y_name]        = d_freq[y_src]

# tonight's sleep, aligned to today's activity row
S = S.shift(-1)

# ——— activity block: today, no shift
A = pd.DataFrame(index=d_freq.index)
# A['hours_exercise'] = d_freq.active_minutes_moderate_max / 60
# A['hr_zone']        = d_freq.hr_zone_vigorous_max_bpm.std()

# A['calories']       = d_freq.calories_calories_max * d_freq.calories_in_heart_rate_zone_peak + d_freq.calories_in_heart_rate_zone_moderate
# A.loc[A.calories.eq(0), 'calories']= A.calories[A.calories.gt(0)].min()
# A['calories'] = np.sqrt(A.calories)

# ——— calendar: the activity day
cal = pd.concat([
    pd.get_dummies(d_freq.index.month,   prefix='month', drop_first=True, dtype=float),
    pd.get_dummies(d_freq.index.weekday, prefix='dow',   drop_first=True, dtype=float),
], axis=1).set_index(d.index)
cal = pd.DataFrame(index = d.index)

F = pd.concat([S, A, cal], axis=1)
D = F.dropna() # drops the last day (no tonight) and any gap

D = D.loc[:, D.nunique() > 1]  # drop constant columns
n,p = D.shape

lev = np.diag(D.values @ np.linalg.inv(D.values.T @ D.values) @ D.values.T)
hi_lev = 2 * (p+1) / n
thresh = np.quantile(lev,.975)

plt.figure(figsize = (10,6))
plt.plot(D.index,lev);
plt.tick_params(axis='x', labelrotation=45)
plt.axhline(hi_lev, label = 'Criteria', color = 'darkgray', zorder = 0);
plt.axhline(thresh, label = '97.5%CI', color = 'black', zorder = 0);
for i,(y,l) in enumerate(zip(lev,D.index)):
    if y > hi_lev:
        plt.text(D.index[i],y,s = l)
plt.legend()
plt.tight_layout()
plt.savefig(OUT / 'point_leverage.pdf')


D=D.loc[lev<=thresh, :]
stdz = lambda x: (x - x.mean()) / x.std(ddof = 0)  # z-score; intercept ~ 0
D = stdz(D)

y = D[y_name].to_numpy()
Z = D.drop(columns=[y_name])
x_names = Z.columns.to_list()

# model,grid,cv, par,kwargs = model_cls, grid, cv, par,par_arg
# kwargs.pop("c")

def lam_cv(model,grid,cv, par,X,Y,line = 'all', **kwargs):
    res = []
    for c in grid:
        a_res = []
        for tr,te in cv.split(X):
            mod = model(**{par: c},**kwargs)
            mod.fit(X.to_numpy()[tr,:],Y[tr])
            a_res.append(mod.score(X.to_numpy()[te,:],Y[te]))
        res.append(a_res)
    cv_res = pd.DataFrame(np.array(res), grid)
    cv_res_long = cv_res.reset_index(names = ['lam']).melt(id_vars = 'lam')
    lam_cv_summ = cv_res_long.groupby('lam')['value'].agg(['mean','median', 'std']).sort_values("median", ascending = False)
    best_lam = lam_cv_summ.index[0]
    print(lam_cv_summ.head(1))
    print(f"Best Lambda=",best_lam.round(4))
    plt.figure(figsize = (10,6))
    if line == 'all':
        sns.lineplot(cv_res_long, x = 'lam', y = 'value', hue = 'variable', legend= False);
    elif line == 'mean':
        sns.lineplot(cv_res_long, x = 'lam', y = 'value', legend= False);
    else:
        raise NotImplementedError
    plt.xscale('log')
    plt.axvline(best_lam, linestyle = '--', color = 'k')
    return best_lam

# name: (class, penalty parameter, grid, other constructor args)
specs = {
    'ridge': (Ridge, 'lam', np.geomspace(1e-5,2,100), {}),
    'lasso': (Lasso, 'c',   np.geomspace(1,150,100),  dict(max_iter=500, tol=1e-4)),
    'ols': (OLS, None,  None, {} ),
}
RESIDS = {}
FITS = {}
BOOTS = {}
cv = RepeatedKFold(n_repeats=10,n_splits=5,random_state=1)

# name, (model_cls, par, grid, kwargs) = list(specs.items())[1]
for name, (model_cls, par, grid, kwargs) in specs.items():

    par_arg =  dict(kwargs)

    if par is not None:
        par_arg[par] = lam_cv(model_cls, grid, cv, par, Z,y, line = 'mean', **par_arg)
        plt.title(f'{name} CV R2')  # if name == 'lasso':  #     par_arg['c'] = 10**1.5
        if name == 'lasso':
            par_arg[par] = 10**.5
    model = model_cls(**par_arg)
    _ = model.fit(Z,y)
    # model.score(Z,y)
    FITS[name] = model
    b0, B, R2 = model.intercept_, model.coef_, model.score(Z,y)
    print(f"{name.title()} R2 =",np.round(R2,2))  # bootstrap

    def a_boot(model, rng):
        idx = rng.choice(len(Z), len(Z), replace=True)
        try:
            return model.fit(Z.to_numpy()[idx, :], y[idx]).coef_
        except LinAlgError: # truly singular, only possible for a model that inverts
            return np.full(Z.shape[1], np.nan)

    rng = np.random.default_rng(123)
    boot_B = np.array([a_boot(clone(model),rng) for _ in range(999)])
    boot_q = np.quantile(boot_B, [0.025,0.975],0).T

    B = np.column_stack([model.coef_.reshape(-1,1),boot_q])
    B = pd.DataFrame(B,Z.columns,['coef', 'lo', 'hi'])
    B['me']= B.hi - B.lo
    B = B.sort_values("coef", ascending = False)

    # %matplotlib inline
    boot = np.asarray(boot_B)  # (n_boot, p)
    boot = boot[np.where(~np.isnan(boot).all(1))]
    BOOTS[name] = boot
    fig, ax = ridgeline(boot, Z.columns, order=B.index, figsize=(15, 0.45 * len(B) + 1.5),
                        title=f'Bootstrapped {name} coefficients (95% HDI shaded, median point)', show=.985, interval = 'CI')
    plt.setp(ax.get_yticklabels(), fontsize = 15)
    fig.savefig(OUT / f'{name}_coef_boot_ridgeline.pdf', bbox_inches='tight')

    if name == 'lasso':
        boot_sel = pd.Series((boot!=0).mean(0),Z.columns,)
        fig,ax = plt.subplots(figsize = (6,3))
        boot_sel.sort_values(ascending = True).plot.barh(ax = ax)
        ax.set_title(f"{name.title()} Parameter Selection Frequency ")
        ax.axvline(0.5, linestyle = '--', color = 'grey', zorder = 0)
        ax.set_xlim((0,1))
        fig.tight_layout()
        fig.savefig(OUT / f'{name}_selection_frequency.pdf')  # plot residuals

    resid = y - model.predict(Z)
    RESIDS[name] = resid

    fig,ax = plt.subplots(1,2, width_ratios = (3,1), figsize = (10,5))
    p = ax[0].scatter(np.arange(len(resid)),resid, alpha = .7);
    std = resid.std()
    mu = resid.mean()
    ax[0].axhspan(mu+std,mu-std, color =p.get_facecolor()[0] , zorder = 0, alpha = .3);
    ax[0].axhline(mu, linestyle = '-', color = p.get_facecolor()[0], zorder = 0);
    ax[1].hist(x = resid, orientation = 'horizontal', alpha = .4)
    ax[0].axhline(0, linestyle = '--', color = 'gray', zorder = 0);
    fig.figure.savefig(OUT / f'{name}_residual.pdf')  # d['resid'] = pd.Series(resid, Z.index)  # num = d.select_dtypes('number').drop(columns='resid')  # resid_corr = pd.DataFrame({  # 'rho': num.corrwith(d['resid'], method='spearman'),  # 'n':   num[d['resid'].notna()].count(),  # }).dropna(subset=['rho']).sort_values('rho', key=np.abs, ascending=False)  # print(resid_corr[resid_corr.n.ge(len(Z))].head(10))


    fig,ax = plt.subplots(2,7,figsize = (30,10))
    AX = ax.flatten()
    for j, nm in enumerate(x_names):
          x  = Z[nm].to_numpy()
          xm = x.mean()
          lin = model.coef_[j] * (x - xm)  # linear partial effect at observed x
          xs = np.array([x.min(), x.max()])
          AX[j].plot(x, lin + resid, 'o', alpha=.5, color='C1', label=f'{name} partial resid')
          AX[j].plot(xs, model.coef_[j] * (xs - xm), color='C1', ls='--', label=f'{name} fit')
          AX[j].set_xlabel(nm);
          AX[j].set_ylabel('partial effect on score (z)');
          AX[j].legend()
    fig.savefig(OUT / f'partial_resid_{name}_fit.pdf')


fig,ax = plt.subplots(1,2, width_ratios = (3,1), figsize = (10,5))
for k,resid in RESIDS.items():
    p = ax[0].scatter(np.arange(len(resid)),resid, alpha = .7, label = k);
    std = resid.std()
    mu = resid.mean()
    ax[0].axhspan(mu+std,mu-std, color =p.get_facecolor()[0] , zorder = 0, alpha = .3);
    ax[0].axhline(mu, linestyle = '-', color = p.get_facecolor()[0], zorder = 0);
    ax[1].hist(x = resid, orientation = 'horizontal', alpha = .4)
    ax[0].axhline(0, linestyle = '--', color = 'gray', zorder = 0);
ax[0].legend()
fig.figure.savefig(OUT / 'residual.pdf')

# \\\
# \\\
# ——— Siginficance testing
# \\\
# # \\\

# summ = FITS['ols'].summary()
# summ.index = ['intercept'] + Z.columns.to_list()
# summ['q'] = stats.false_discovery_control(summ.p, method = 'bh')

name = "lasso"
med = np.median(BOOTS[name],0)
CI = np.quantile(BOOTS[name],[0.025, 0.975], axis = 0)
ME = (CI[1] - CI[0]) / 2
mod_boot = pd.DataFrame(dict(median = med, ME = ME), Z.columns).sort_values('median')

fig = plt.figure()
fig.gca().axvline(0, color = 'grey', linestyle = '--')
fig.gca().errorbar(y = mod_boot.index, x = mod_boot['median'], xerr = mod_boot.ME , fmt = 'D')
fig.gca().set_title(f"{name.title()} Bootstrapped Coefficients")
fig.savefig(OUT / f"{name}_boot_errbar.pdf")

rng = np.random.default_rng(123)
n_boots = 5000
perm_coefs = np.array([clone(FITS[name]).fit(Z,y[rng.permutation(len(Z))]).coef_ for _ in range(n_boots)])
perm_p = ((np.abs(perm_coefs) >= np.abs(FITS[name].coef_[None,:]) ).sum(0) + 1) / (n_boots+1)
summary = pd.DataFrame(dict(
    coef = np.r_[FITS[name].intercept_, FITS[name].coef_],
    p= np.r_[1,perm_p]
),  ['intercept'] + Z.columns.to_list())

summary['q'] = stats.false_discovery_control(summary.p)
summary.to_csv(OUT/f"{name}_perm_res.csv")

lim = max(np.abs(summary.coef.min()), np.abs(summary.coef.max()))
np.random.seed(4)
p = (
    ggplot(data = summary.reset_index(), mapping = aes(x = 'coef', y = '-np.log10(q)', label = 'index'))
    + geom_hline(yintercept = -np.log10(0.05),linetype = '--', color = 'grey')
    + geom_vline(xintercept = 0,linetype = '--')
    + geom_point()
    + geom_text(adjust_text = {"arrowprops": {"arrowstyle": "-"}, "seed": 123})
    + theme_bw()
    + labs(y = "-log10(q)", x = 'Estimate', title= 'Lasso(sleep_score ~ features) Permutation Test')
    + xlim((-lim, lim))
    + theme(figure_size = (8,4), panel_grid = element_blank())
)
p.save(OUT/"lasso_volcano.pdf")

# %matplotlib inline
COLS = Z.columns.to_list()
combos = [list(comb) for i in range(1, len(COLS) + 1) for comb in combinations(COLS, i)]

mses = {}
for cols in combos:
    _mod = OLS().fit(Z[cols],y)
    mse = -1*(_mod.resid_**2).mean()
    mses["+".join(cols)] = mse
res = pd.DataFrame(dict(mse = mses.values()), list(mses.keys())).sort_values("mse", ascending=False)
res['p'] = res.index.str.split("+")
res['p'] = res.p.transform(len)

# res.groupby("p").head(1).sort_values('p', ascending = False).plot('p', 'mse', marker = 'o')
best_cols = res[res.p.eq(3)].mse.idxmax().split("+")

simple_mod = OLS().fit(Z[best_cols], y)

summ = simple_mod.summary()
summ.columns = ['Estimate', 'SE', 't', 'p']
summ = summ.to_dict()
summ['Adjusted R2'] = simple_mod.R2_adj_
print(json.dumps(summ, indent = 4))
from utils.json_helpers import clean_dict

with open(OUT / "simple_model_summary.json", 'w') as f:
    json.dump(clean_dict(summ, nd = 3), f, indent = 4)

# resid = y - simple_mod.predict(Z[simple_mod.x_names_])
# plt.scatter(Z.index,resid)
# plt.setp(plt.gca().get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
# plt.show()

# \\\
# \\\
# ——— Which features predict the lasso features
# \\\
# \\\

cal = pd.concat([
    pd.get_dummies(d_freq.index.month,   prefix='month', drop_first=True, dtype=float),
    pd.get_dummies(d_freq.index.weekday, prefix='dow',   drop_first=True, dtype=float),
], axis=1).set_index(d.index)

cal.columns = cal.columns.map({
    "month_8":'aug',
    "month_9":'sept',
    "month_10":'oct',
    "month_11":'nov',
    "month_12":'dec',
    'dow_0': 'mon',
    'dow_1': 'tue',
    'dow_2': 'wed',
    'dow_3': 'thur',
    'dow_4': 'fri',
    'dow_5': 'sat',
    'dow_6': 'sun',
})

NUMERIC = d.select_dtypes("number").join(cal).reindex(Z.index)
NUMERIC = NUMERIC.drop(columns = 'sleep_overall_score')
feat_sel = pd.Series((BOOTS['lasso']!= 0).mean(0), Z.columns)
outcomes = feat_sel[feat_sel.gt(.5)].index.to_list()
Znew = Z.copy()
Znew['sleep_overall_score'] = y
outcomes += ['sleep_overall_score']

def a_boot(model,X,y, rng):
    idx = rng.choice(len(X), len(X), replace=True)
    try:
        return model.fit(X[idx, :], y[idx]).coef_
    except LinAlgError: # truly singular, only possible for a model that inverts
        return np.full(X.shape[1], np.nan)

RES = defaultdict(dict)

def boot_one(mod, X, y, seed):
    """One bootstrap fit. Each draw gets its own seeded rng, so results don't depend on how work is split."""
    return a_boot(clone(mod), X, y, np.random.default_rng(seed))

seeds = np.random.SeedSequence(123).spawn(300)          # 300 independent, reproducible child seeds
for outcome in outcomes:
    X, y = NUMERIC.to_numpy(), Znew[outcome].to_numpy()
    mod = Lasso(c=10**.5, max_iter=500).fit(X, y)
    RES[outcome]['fit'] = mod
    RES[outcome]['boot'] = np.array(
        Parallel(n_jobs=6, batch_size=10)(delayed(boot_one)(mod, X, y, s) for s in seeds)
    )


# TOP = {}
# for i,k in enumerate(RES.keys()):
#     boot = RES[k]['boot']
#     TOP[k] = pd.Series((boot!=0).mean(0), NUMERIC.columns).sort_values(ascending = False).pipe(lambda x: x[x>.5])
# [f"{k}~{v.index[0]}" for k,v in TOP.items()]

SUMMS = {}
for feat in outcomes:
    bd = pd.DataFrame(RES[feat]['boot'], columns=NUMERIC.columns)
    boot = bd.agg(['mean', 'median', 'std']).T
    boot[['lo', 'hi']] = bd.quantile([0.025, 0.975]).T.to_numpy()
    boot['ME'] = (boot.hi - boot.lo) / 2
    boot['coef'] = pd.Series(RES[feat]['fit'].coef_, NUMERIC.columns)
    c, m = boot['coef'], boot['median']                      # harmonic mean of fit and bootstrap median; 0 if they disagree in sign or are 0
    with np.errstate(divide='ignore', invalid='ignore'):
        boot['harmonic_mean'] = np.where((np.sign(c) == np.sign(m)) & (c != 0), 2 * c * m / (c + m), 0.0)
    boot['response'] = feat
    SUMMS[feat] = boot

SUMM = pd.concat(list(SUMMS.values()))
# top 3 terms per response by |harmonic mean| (terms whose fit and bootstrap disagree get 0 and are dropped); responses stay in `outcomes` order
sub = pd.concat([
    b.assign(abs_hm=b.harmonic_mean.abs()).query('abs_hm > 0').nlargest(3, 'abs_hm').rename_axis('term').reset_index()
    for b in SUMMS.values()
], ignore_index=True)

# table of the tops -> out/top_terms.json (list of records; read by content/main.typ)
tops = sub[['response', 'term', 'coef', 'median', 'lo', 'hi']].to_dict('records')
with open(OUT / 'top_terms.json', 'w') as f:
    json.dump(clean_dict(tops, nd=3), f, indent=4)



for feat, boot in SUMMS.items():
    boot = boot.sort_values('harmonic_mean',ascending=False, key = np.abs).head(10).sort_values('harmonic_mean',key = np.abs)
    fig = plt.figure(figsize = (6,4))
    fig.gca().axvline(0, color = 'grey', linestyle = '--')
    p = fig.gca().errorbar(y = boot.index, x = boot['median'], xerr = boot.ME , fmt = 'D')
    fig.gca().plot(boot['coef'],boot.index, 'x', color = p[0].get_color())
    fig.gca().set_title(f"Lasso `{feat.title()}` Bootstrapped Coefficients")
    fig.savefig(OUT / f"{feat}_lasso_bootstrap.pdf")

# ———— src/utils/json_helpers.py
import numpy as np

clean_key = lambda k: k.item() if isinstance(k, np.generic) else k   # numpy keys also break json

def clean_dict(o, nd=2):
    if isinstance(o, dict):                 return {clean_key(k): clean_dict(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):        return [clean_dict(v, nd) for v in o]
    if isinstance(o, np.ndarray):           return clean_dict(o.tolist(), nd)
    if isinstance(o, (float, np.floating)): return round(float(o), nd)
    if isinstance(o, (int, np.integer)):    return int(o)
    if isinstance(o, np.bool_):             return bool(o)
    return o

# ———— src/utils/lasso.py
from warnings import warn
from sklearn.exceptions import ConvergenceWarning
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data

class Lasso(RegressorMixin, BaseEstimator):
    """Lasso by coordinate descent, minimizing ||y - Xw||^2 + c * ||w||_1."""

    def __init__(self, c=1.0,tol = 1e-6, max_iter=100, warn = False):
        self.c = c
        self.tol = tol
        self.max_iter = max_iter
        self.warn = warn

    def fit(self, X, y):
        """Calculate sparse coefficients using coordinate descent"""
        X, y = validate_data(self, X, y, y_numeric=True)
        x_mean, y_mean = X.mean(axis=0), y.mean()

        self.coef_ = self._coordinate_descent(X - x_mean, y - y_mean)
        self.intercept_ = y_mean - (x_mean @ self.coef_)
        return self

    def predict(self, X):
        """Calculate yhat using X on fit coefficients"""
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        return (X @ self.coef_) + self.intercept_

    def _coordinate_descent(self, X, y):
        """Coordinate descent on coefficients.
        repeatedly
        """
        G, Xy = X.T @ X, X.T @ y
        w = np.zeros(len(G)) # starting values
        thresh = self.c / 2          # objective is ||y-Xw||^2 + c||w||_1 (no 1/n), so no n here
        for i in range(self.max_iter):
            max_step = 0.0
            for j in range(len(w)):
                z = G[j, j]
                if z == 0:
                    continue
                rho = Xy[j] - G[j] @ w + z * w[j]
                new = self._soft_threshold(rho, thresh, z)
                max_step = max(max_step, abs(new - w[j]))
                w[j] = new
            if max_step < self.tol:
                break
        else:
            if self.warn:
                warn(f"Early stopping criteria not met at max_iter = {self.max_iter}", ConvergenceWarning)
        self.n_iter_ = i + 1
        return w

    @staticmethod
    def _soft_threshold(rho, thresh, z):
        return np.sign(rho) * max(abs(rho) - thresh, 0.0) / z


if __name__ == "__main__":

    import matplotlib.pyplot as plt
    from sklearn.model_selection import KFold
    from sklearn.datasets import load_wine
    import seaborn as sns
    import pandas as pd

    rng = np.random.default_rng(1234)
    D = load_wine()
    feats = D.feature_names
    feats[-1]
    X= D['data']
    X = (X-X.mean(0)) / X.std(axis = 0,ddof = 0)
    y = X[:,-1]
    X = X[:,:-1]

    model = Lasso(c = 1,tol = 1e-5)
    model.fit(X,y)
    model.score(X,y)

# ———— src/utils/ols.py
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from scipy import stats
import pandas as pd

class OLS(BaseEstimator, RegressorMixin):

    def fit(self, X, y):
        self.x_names_ = X.columns.to_list() if isinstance(X, pd.DataFrame) else [i for i in range(X.shape[1])]
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.n_, self.p_ = X.shape
        self.xm_, self.ym_ = X.mean(axis=0), y.mean()
        self.xsd_, self.ysd_ = X.std(axis = 0), y.std(axis = 0)
        self.xsd_[self.xsd_==0] = 1 # constant column, fix to avoid div/0
        # center and scale
        Xc, yc = X - self.xm_, y - self.ym_ # center
        Xs, ys = Xc/self.xsd_, yc/self.ysd_ # scale

        G = Xs.T @ Xs # gram matrix
        A = np.linalg.inv(G) # precision on gram
        Bs = A @ Xs.T @ ys       # solve for coefficients. ysd_ per unit xsd_
        self.coef_ = Bs * self.ysd_ / self.xsd_ # rescale coefficients back to x-scale. y per unit X
        self.intercept_ = self.ym_ - self.xm_ @ self.coef_ # intercept is what's left over from centered fit

        self.resid_ = y - (self.intercept_ + X @ self.coef_)
        rss = self.resid_ @ self.resid_
        tss = yc @ yc # yc**2 .sum
        self.s2_ = rss / (self.n_ - self.p_)
        self.cov_coef_ = self.s2_ * A @ G @ A / np.outer(self.xsd_,self.xsd_)
        self.se_intercept_ = np.sqrt(self.s2_ / self.n_ + self.xm_ @ self.cov_coef_ @ self.xm_)
        self.se_ = np.sqrt(np.diag(self.cov_coef_))
        self.R2_ = 1 - rss / tss
        self.R2_adj_ = 1 - (rss / (self.n_ - self.p_)) / (tss / (self.n_ - 1))
        return self

    def predict(self, X):
        return np.asarray(X, float).dot(self.coef_) + self.intercept_

    def summary(self):
        B = np.r_[self.intercept_,self.coef_]
        SE = np.r_[self.se_intercept_, self.se_]
        t = B / SE
        p = stats.t.sf(np.abs(t), df = self.n_-1) * 2
        summ = pd.DataFrame(dict(coef = B, se = SE, t =t, p = p),  ['intercept'] + self.x_names_)
        return summ

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    N,P = 100,10
    rng = np.random.default_rng(134)
    X = np.array([rng.normal(size = N) for _ in range(P)]).T
    w = rng.normal(size = 10)
    y = X.dot(w) + rng.normal(0,2,size = N)
    X,y = X-X.mean(0), y - y.mean(0)
    mod = OLS()
    _ = mod.set_params()
    _ = mod.fit(X,y)
    mod.score(X,y)
    mod.summary()

# ———— src/utils/plot_lm.py
from pygam import LinearGAM, s
import statsmodels.api as sm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def get_line(x, y, k = 10, method = 'gam'):
    x,y = np.array(x), np.array(y)
    notna =~np.isnan(x) & ~np.isnan(y)
    x = x[notna]
    y = y[notna]
    if method == 'lm':
        x = sm.add_constant(x)
        mod = sm.OLS(y,x).fit()
        new_x = np.linspace(x.min(), x.max(), 100)
        line_pred_d = mod.get_prediction(sm.add_constant(new_x)).summary_frame(alpha=0.05)
        line_pred_d['x'] = new_x
    elif method == 'gam':
        mod = LinearGAM(s(0, n_splines= k)).fit(x, y)
        new_x = np.linspace(x.min(), x.max(), 100)
        line_pred = mod.predict(new_x)
        ci = mod.confidence_intervals(new_x, width=.95)
        line_pred_d = pd.DataFrame({
            'x': new_x,
            'mean': line_pred,
            'mean_ci_lower': ci[:, 0],
            'mean_ci_upper': ci[:, 1],
        })
    else:
        raise ValueError("method must be `gam` or `lm`")
    TSS = ((y - y.mean())**2).sum()
    RSS = ((y - mod.predict(x))**2).sum()
    R2 = 1 - (RSS/TSS)
    return line_pred_d, R2

def plot_lm(x, y, ax =None, color = 'grey', k = 10, method = 'lm', return_r2 =False ):
    line, R2 = get_line(x,y, k =k, method = method)
    if ax is not None:
        ax.plot(line['x'], line['mean'],color = color)
        ax.fill_between(line['x'], line['mean_ci_lower'], line['mean_ci_upper'], color = color, alpha = .5)
    else:
        plt.plot(line['x'], line['mean'],color = color)
        plt.fill_between(line['x'], line['mean_ci_lower'], line['mean_ci_upper'], color = color, alpha = .5)
    if return_r2:
        return R2


if __name__ == '__main__':
    X = np.random.standard_normal(100)
    Y = X + (np.random.normal(0,10,100) * .1)
    plt.scatter(X,Y)
    ax = plt.gca()
    r2 = plot_lm(X,Y, return_r2 = True, ax = ax)
    ax.text(.01,.90,s = f"R2 = {r2:.2e}",transform = ax.transAxes)

# ———— src/utils/ridge.py
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class Ridge(BaseEstimator, RegressorMixin):
    def __init__(self, lam=0.5):
        self.lam = lam

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.n_, self.p_ = X.shape
        self.xm_, self.ym_ = X.mean(axis=0), y.mean()
        self.xsd_, self.ysd_ = X.std(axis = 0), y.std(axis = 0)
        self.xsd_[self.xsd_==0] = 1 # constant column, fix to avoid div/0
        # center and scale
        Xc, yc = X - self.xm_, y - self.ym_
        Xs, ys = Xc/self.xsd_, yc/self.ysd_

        G = Xs.T @ Xs                      # gram matrix
        mu = np.trace(G) / self.p_         # average eigenvalue of G (average variance)
        A = np.linalg.inv(G + self.lam * mu * np.eye(self.p_)) # precision on shrunk gram (scale diagonal by avg_gram * lam)
        Bs = A @ Xs.T @ ys       # solve for coefficients. ysd_ per unit xsd_
        self.coef_ = Bs * self.ysd_ / self.xsd_ # rescale coefficients back to x-scale. y per unit X
        self.intercept_ = self.ym_ - self.xm_ @ self.coef_ # intercept is what's left over from centered fit

        self.H_ = Xs @ A @ Xs.T            # hat matrix (slopes): yhat = H y
        self.edf_ = np.trace(self.H_) + 1  # +1 intercept
        self.edf_res_  = self.n_ - (np.trace(2*self.H_ - self.H_.T@self.H_) + 1)  # +1 intercept

        self.resid_ = y - (self.intercept_ + X @ self.coef_)
        rss = self.resid_ @ self.resid_
        tss = yc @ yc
        self.s2_ = rss / (self.n_ - self.edf_)
        self.cov_coef_ = self.s2_ * A @ G @ A / np.outer(self.xsd_,self.xsd_)
        self.se_ = np.sqrt(np.diag(self.cov_coef_))
        self.R2_ = 1 - rss / tss
        self.R2_adj_ = 1 - (rss / (self.n_ - self.edf_)) / (tss / (self.n_ - 1))
        return self

    def predict(self, X):
        return self.intercept_ + np.asarray(X, float) @ self.coef_

# ———— src/utils/ridgeline.py
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


def get_interval(draws, prob=0.95, kind="CI"):
    """Interval holding `prob` of the draws. kind='HDI': shortest interval; kind='CI': equal-tailed quantile interval."""
    if kind == 'HDI':
        s = np.sort(np.asarray(draws, float))
        k = int(np.ceil(prob * len(s)))
        w = s[k - 1:] - s[:len(s) - k + 1]
        i = w.argmin()
        return s[i], s[i + k - 1]
    elif kind == 'CI':
        d = 1 - prob
        return tuple(np.quantile(draws, [d / 2, 1 - d / 2]))   # (lower, upper)
    else:
        raise ValueError(f"kind must be 'HDI' or 'CI', got {kind!r}")

def ridgeline(draws, names, order=None, prob=0.95, height=1.5, color='C0', ref=0,
              title=None, figsize=None, ax=None, show=0.99, interval = 'CI'):
    """Ridgeline plot of bootstrap/posterior draws, one density per variable.
    draws : (n_draws, p) array, column j holds draws for names[j]
    names : list of p labels
    order : labels top-to-bottom (default: the order in `names`)
    prob  : mass of the shaded HDI
    height: peak height of each ridge in row units (>1 overlaps neighbours)
    ref   : x position of a dashed reference line (None to skip)
    show  : central mass of the pooled draws (all variables together) the x-axis covers (0.99 = 0.5%..99.5% quantiles)
    Shades the `prob` HDI darker, marks the median with a white point. Returns (fig, ax).
    """
    draws = np.asarray(draws, float)
    names = list(names)
    order = names if order is None else list(order)
    tail = (1 - show) / 2                                       # x-range = central `show` mass of ALL draws pooled together,
    lo_x, hi_x = np.quantile(draws.ravel(), [tail, 1 - tail])   # so one wide parameter can't set the bounds
    pad = 0.05 * (hi_x - lo_x)
    xs = np.linspace(lo_x - pad, hi_x + pad, 400)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize or (8, 0.45 * len(order) + 1.5))
    else:
        fig = ax.figure
    top = len(order) - 1
    for k, n in enumerate(order):
        s = draws[:, names.index(n)]
        base = top - k                                          # first in `order` plotted at the top
        z = k + 1                                               # lower rows drawn in front
        lo, hi = get_interval(s, prob, interval)
        if s.std() > 0:
            dens = stats.gaussian_kde(s)(xs)
            dens = dens / dens.max() * height
        else:                                                   # all draws identical (e.g. a lasso zero): no KDE
            dens = np.zeros_like(xs)
        ax.fill_between(xs, base, base + dens, color=color, alpha=.25, lw=0, zorder=z)
        ax.fill_between(xs, base, base + dens, where=(xs >= lo) & (xs <= hi), color=color, alpha=.6, lw=0, zorder=z)
        ax.plot(xs, base + dens, color=color, lw=.8, zorder=z)
        med   = np.median(s)
        med_y = np.interp(med, xs, dens)                  # density height at the median (already scaled to `height`)
        ax.vlines(med, base, base + med_y, color='w', ls='--', lw=1.2, zorder=len(order) + 1)
    ax.set_xlim(xs[0], xs[-1])
    ax.set_yticks(range(len(order)), order[::-1])
    if ref is not None:
        ax.axvline(ref, ls='--', color='grey', alpha=.5, zorder=0)
    ax.set_title(title or f'{prob:.0%} HDI shaded, median point')
    for sp in ['top', 'right', 'left']:
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis='y', length=0)
    fig.tight_layout()
    return fig, ax

# ———— src/utils/variance_forward_selection.py
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.utils.validation import check_is_fitted, validate_data


class TotalVarianceForwardSelector(SelectorMixin, BaseEstimator):
    """Greedy forward selection: add the feature that explains the most remaining variance of the whole matrix, regress it
    out of every feature, and repeat until the selected features explain `variance_thresh` of the total variance.
    Label-free (y is ignored).

    selected_indices_: feature indices in the order picked
    explained_variance_ratio_: cumulative fraction of total variance explained after each pick
    """
    def __init__(self, variance_thresh=0.95):
        self.variance_thresh = variance_thresh

    def fit(self, X, y=None):
        if not 0 < self.variance_thresh <= 1:
            raise ValueError("variance_thresh must be in (0, 1]")
        X = validate_data(self, X, dtype=float)
        # residual matrix
        R = X - np.mean(X, axis=0)
        sd = np.std(R, 0, ddof=1)
        R = R / np.where(sd > 0, sd, 1) # constant features stay 0 and are never picked

        total_var = np.sum(R ** 2)
        if total_var == 0:
            raise ValueError("X has no variance")
        n_features = X.shape[1]
        min_ss = 1e-10 * np.sum(R ** 2, axis=0) # a feature with less than this left is already explained

        self.selected_indices_ = []
        self.explained_variance_ratio_ = []
        for _ in range(n_features):
            gram = R.T @ R
            numerators = np.sum(gram ** 2, axis=0)
            denominators = np.diag(gram)
            ok = denominators > min_ss
            if not ok.any(): # is every feature explained by the picks?
                break
            gains = np.where(ok, np.divide(numerators, denominators, out=np.zeros(n_features), where=ok), -1.0)

            best_j = int(np.argmax(gains)) # pick the one that best explains remaining variance
            self.selected_indices_.append(best_j)

            u = R[:, [best_j]]
            u = u / np.linalg.norm(u) # unit norm 1-predictor
            R = R - u @ (u.T @ R) # update residual matrix

            self.explained_variance_ratio_.append(1.0 - (np.sum(R ** 2) / total_var)) # compute remaning variance explained, minus 1 is what this var explained
            if self.explained_variance_ratio_[-1] >= self.variance_thresh - 1e-12:
                break

        self.support_mask_ = np.zeros(n_features, dtype=bool)
        self.support_mask_[self.selected_indices_] = True
        return self

    def _get_support_mask(self):
        check_is_fitted(self, "support_mask_")
        return self.support_mask_
    def _get_explained_variance_ratio(self):
        check_is_fitted(self, "explained_variance_ratio_")
        return np.array(self.explained_variance_ratio_)


def forward_var_selection(X, var_thresh):
    """Column indices (in pick order) that reach var_thresh, and the cumulative variance explained by every possible pick
    (the full curve, past the threshold, for plotting)."""
    f = TotalVarianceForwardSelector(variance_thresh=1.0).fit(np.asarray(X, float))
    cum = np.array(f.explained_variance_ratio_)
    k = min(np.searchsorted(cum, var_thresh - 1e-12) + 1, len(cum))
    return np.array(f.selected_indices_)[:k], cum


if __name__ == "__main__":
    from sklearn.datasets import load_wine
    import matplotlib.pyplot as plt
    d = load_wine(as_frame=True)['data']
    d = d - d.mean(0) / d.std(0)
    f = TotalVarianceForwardSelector(variance_thresh=1).fit(d)
    print(f.get_support())

# ———— src/x.py
import os
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats
from scipy.sparse.linalg import svds
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from functools import cached_property
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns
from statsmodels.api import add_constant

ROOT = Path('/Users/canderson/Documents/school/BIOS6011/assignments/final')
os.chdir(ROOT)


class KDE:
    def __init__(self, X,n = 300, pad = 0.1):
        X = np.asarray(X, dtype = float).ravel()
        self.X = X[np.isfinite(X)]
        self.n = n
        self.pad = pad

    @cached_property
    def grid(self):
        lo,hi = self.X.min(), self.X.max()
        p = (hi-lo)*self.pad
        return np.linspace(lo-p, hi+p, self.n)

    @cached_property
    def kde(self):
        return stats.gaussian_kde(self.X)

    @cached_property
    def density(self):
        x = np.linspace(self.X.min(), self.X.max(), self.n)
        return x, self.kde(x)

    def plot(self, ax = None , **kw):
        if ax is None:
            ax = plt.figure().gca()
        return ax.plot(*self.density, **kw)

N = 100
K = 10
rng = np.random.default_rng(13)
mus,sds = rng.normal(10,2,size = K),rng.lognormal(0,1,size = K)
# KDE(mus,pad = 10).plot()
# KDE(sds,pad = 10).plot()

X = np.array([rng.normal(mu,sig,size = N) for mu,sig in zip(mus,sds)]).T

y = rng.binomial(n = 1,p = .5,size = N)

c = rng.normal(size = K,)

idx_zero = rng.choice(range(len(c)),len(c)//2,replace = False)
c[idx_zero] = 0
X[y==1] += c

# X-=X.mean(0)
# X/=X.std(0)

B = (X[y==1].mean(0) - X[y==0].mean(0)).reshape(-1,1)
# B = y@X / (y**2).sum()

b = np.linalg.lstsq(add_constant(y.reshape(-1,1)),X,rcond=None)[0]
intercept, coef = b

plt.scatter(B , coef)
plt.axline((0, 0), slope=1, color='r', zorder = 0)


def prec(X):
    X = X.copy()
    X-=X.mean(0)
    return np.linalg.inv(X.T @ X / (len(X)-1))

prec_crude = prec(X)
_prec_cov = prec(np.column_stack([X,y])) # precison weights
prec_cov = _prec_cov[:K,:K] # precision weights minus mediator
prec_med =_prec_cov[-1,:K] # mediator precison weights

op = ((prec_cov - prec_crude) / prec_crude) * 100
sns.clustermap(op)

def pcor(P):
    d = np.sqrt(np.diag(P));  R = -P / np.outer(d, d);  np.fill_diagonal(R, 1);  return R

R0 = pcor(prec_crude);  R1 = pcor(prec_cov)
delta = R1 - R0
sns.clustermap(delta)

# ———— src/x1.py
import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

from scipy import stats

import matplotlib as mpl
# mpl.use("Agg")
import matplotlib.pyplot as plt
# from matplotlib.lines import Line2D
import seaborn as sns
import arviz as az

from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.metrics.cluster import homogeneity_completeness_v_measure
from sklearn.model_selection import RepeatedKFold, GridSearchCV
from sklearn.pipeline import make_pipeline

from sklearn.metrics import silhouette_score
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

ROOT = Path('/Users/canderson/Documents/school/BIOS6011/assignments/final')
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from src.utils.plot_lm import *
from src.utils.ridge import Ridge
from src.utils.lasso import Lasso
from src.utils.ols import OLS


# sp.run(['curl', 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/housing.names', "-o", "names.txt"],stdout = False)
cols = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV',]
url = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/housing.csv'
dat = pd.read_csv(url, header = None).set_axis(cols,axis = 1)
dat.head()

endog = "MEDV"
y = dat[endog]
X = dat.copy().drop(columns = endog)
X = (X - X.mean()) / X.std(ddof = 0)

# define model evaluation method
def pipeline(mod,grid):
    if grid is None:
        pipe = make_pipeline(StandardScaler(), mod)
    else:
       pipe = make_pipeline(StandardScaler(),
           GridSearchCV(mod, grid, scoring='neg_mean_absolute_error', cv= RepeatedKFold(n_splits=10, n_repeats=3, random_state=1), n_jobs=-1))
    return pipe

args = zip([ OLS(n_iter = 100,learning_rate=np.geomspace(0.001, .1, num = 1000)[::-1]),Ridge(),Lasso(),], [None,dict(lam = np.geomspace(.0001, 1, 100)), dict(c = np.geomspace(.1, 10, 100))])
mods = [pipeline(mod,grid).fit(X,y) for mod,grid in args]

coefs = np.array([mods[i].steps[1][1].best_estimator_.coef_ for i in range(1,3)])

coefs = np.vstack([mods[0].steps[1][1].coef_, coefs])
scores = np.array([mods[i].steps[1][1].best_estimator_.score(X.to_numpy(),y) for i in range(1,3)])
scores

order = coefs.mean(0).argsort()
n = len(coefs)                   # one coef vector per model
pos = np.arange(X.shape[1])      # one slot per feature
h = 0.8 / n

specs = ['ols', 'ridge', 'lasso']

plt.figure(figsize=(6, 0.25 * X.shape[1] + 1))
for i, (name, coef) in enumerate(zip(specs, coefs)):
    plt.barh(y=pos + (i - (n - 1) / 2) * h, width=np.ravel(coef[order]),
            height=h, alpha=.6, label=name)
plt.yticks(pos, X.columns[order])
plt.ylim(-0.5, X.shape[1] - 0.5)
plt.legend()
plt.tight_layout()

plt.figure().gca().plot(np.array(mods[0].steps[1][1].loss_)**2,'o-'); plt.xscale("log")

# ———— src/x2.py
import numpy as np
import scipy as sp

d = np.random.normal(size = 100)
KDE = sp.stats.gaussian_kde(d)
min,max = d.min(), d.max()
buff = max-min * .1
x = np.linspace(min - buff, max+buff, num = 500)

y = KDE(x)

med = np.median(d)

xmed = x[np.abs(x-med).argmin()]
ymed = np.interp(xmed, x,y)

import matplotlib.pyplot as plt

plt.plot(x,y)
plt.plot([xmed,0],[xmed,ymed], )
```
