import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from plotnine import *
import os
from pathlib import Path
import json
import pymc
import arviz as az
from scipy import stats
from scipy.stats import ttest_ind

os.chdir(Path.home() / 'dev' / 'py_stuff' / 'google_health')



# \\\\
# \\\\
# ———— Functions
# \\\\
# \\\\

def kde(z, n = 100,norm = False, **kws):
    scl = z.max() - z.min()
    x = np.linspace(z.min()-scl*.1, z.max()+scl*.1, n)
    dens = stats.gaussian_kde(z, **kws)(x)
    if norm:
        dens = dens / dens.sum()
    return x,dens

# \\\\
# \\\\
# ———— Load data
# \\\\
# \\\\

# ——— scores ———
sleep_scores = pd.read_csv(Path("in/Takeout/Google Health/") / "Health Fitness Data_GoogleData/UserSleepScores_2026-08-28.csv")
sleep_scores['date'] = pd.to_datetime(sleep_scores['score_time']).dt.tz_convert("America/Denver").dt.date
sleep_scores.head()

# ——— Sleep ———
dat_path = Path('in/Takeout/Google Health/') / "Health Fitness Data_GoogleData/UserSleeps_2026-08-28.csv"
dat = pd.read_csv(dat_path)
dat.rename({'sleep_start':"starttime",  'sleep_end':'endtime'}, axis = 1, inplace = True)

dat.columns = dat.columns.str.replace(" ", "_").str.lower()
for col in ['starttime', 'endtime']:
    dat[col] = pd.to_datetime(dat[col]).dt.tz_convert('America/Denver')

dat = dat.sort_values('starttime', ascending=False)
dat['startdate'] = dat['starttime'].dt.date
dat['enddate'] = dat['endtime'].dt.date
dat = dat[dat.startdate < dat.enddate]

long = dat[['startdate','starttime', 'endtime', 'enddate']].melt(id_vars = ['startdate', 'enddate'])
long['time'] = long['value'].dt.time
long['variable']  = pd.Categorical(long['variable'],categories = ['starttime','endtime'])

hour = long['value'].dt.hour + long['value'].dt.minute / 60
long['hour_adj'] = hour.where(hour >= 12, hour + 24)

long = long.sort_values('value')
long['key'] = long['enddate'].astype(str)

long = long.merge(sleep_scores.assign(key = sleep_scores['date'].astype(str))).drop('key', axis = 1)

breaks = list(range(9, 40, 1))
labels = [f'{b % 24:02d}:00' for b in breaks]

qs = (.025, 0.975)
q = long.groupby('variable', observed=True)['hour_adj'].quantile(qs)

Q = q.unstack()
Q.columns = ['lo', 'hi']
Q = Q.reset_index()

(
    ggplot(long)
    + geom_rect(aes(xmin = 'lo', xmax = 'hi', fill = 'variable'), data = Q,
                ymin = -np.inf, ymax = np.inf, alpha = 0.2, inherit_aes = False)
    + geom_line(aes(y = 'startdate',x = 'hour_adj', group = 'startdate'))
    + geom_point(aes(y = 'startdate',x = 'hour_adj', group = 'startdate'))
    + scale_x_continuous(breaks = breaks, labels = labels)
    + theme_minimal()
    + theme(axis_text_x = element_text(angle = 45))
)

plt.figure()
long.loc[ long['startdate'].le(pd.Timestamp("2026-10-01").date()) & long['variable'].eq("starttime"), 'hour_adj'].transform(lambda x: x %24).plot.kde(label = 'Past')
long.loc[ long['startdate'].ge(pd.Timestamp("2026-10-01").date()) & long['variable'].eq("starttime"), 'hour_adj'].transform(lambda x: x %24).plot.kde(label = 'Recent')
plt.legend()
plt.show()

plt.figure()
long.loc[ long['startdate'].le(pd.Timestamp("2026-10-01").date()) & long['variable'].eq("endtime"), 'hour_adj'].transform(lambda x: x %24).plot.kde(label = 'Past')
long.loc[ long['startdate'].ge(pd.Timestamp("2026-10-01").date()) & long['variable'].eq("endtime"), 'hour_adj'].transform(lambda x: x %24).plot.kde(label = 'Recent')
plt.legend()
plt.show()


plt.figure()
long.loc[ long['startdate'].le(pd.Timestamp("2026-10-01").date()), 'hour_adj'].transform(lambda x: x %24).plot.kde(label = 'Past')
long.loc[ long['startdate'].ge(pd.Timestamp("2026-10-01").date()), 'hour_adj'].transform(lambda x: x %24).plot.kde(label = 'Recent')
plt.legend()
plt.show()


past_start = long.loc[ long['startdate'].le(pd.Timestamp("2026-10-01").date()) & long['variable'].eq("starttime"), 'hour_adj'].transform(lambda x: x %24)
present_start = long.loc[ long['startdate'].ge(pd.Timestamp("2026-10-01").date()) & long['variable'].eq("starttime"), 'hour_adj'].transform(lambda x: x %24)

past_end = long.loc[ long['startdate'].le(pd.Timestamp("2026-10-01").date()) & long['variable'].eq("endtime"), 'hour_adj'].transform(lambda x: x %24)
present_end = long.loc[ long['startdate'].ge(pd.Timestamp("2026-10-01").date()) & long['variable'].eq("endtime"), 'hour_adj'].transform(lambda x: x %24)

stat, p, *_ = ttest_ind(past_start, present_start)
print(f"Past vs Present start time: p-value = {p:.3e}, delta = {(past_start.mean() - present_start.mean()):.2f} hours")
stat, p, *_ = ttest_ind(past_end, present_end)
print(f"Past vs Present end time: p-value = {p:.3e}, delta = {(past_end.mean() - present_end.mean()):.2f} hours")

past = long.loc[long['startdate'].le(pd.Timestamp("2026-10-01").date())& long['variable'].eq("endtime"), 'sleep_time_minutes' ] / 60
present = long.loc[long['startdate'].ge(pd.Timestamp("2026-10-01").date())& long['variable'].eq("endtime"), 'sleep_time_minutes' ] / 60
print(f"Past vs Present end time: p-value = {p:.3e}, delta = {(past_end.mean() - present_end.mean()):.2f} hours")


sleep_scores.plot.scatter("sleep_time_minutes", "overall_score")
