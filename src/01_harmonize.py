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
