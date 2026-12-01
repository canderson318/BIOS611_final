import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.scale as mscale
import numpy as np
import pandas as pd
from plotnine import *
import os
import sys
from pathlib import Path
import subprocess as sp
import re

os.chdir(Path.home() / 'dev' / 'py_stuff')
sys.path.insert(0, str(Path.home() / 'dev' / 'py_stuff'))
from utils.sqrt_scale import *

mscale.register_scale(SquareRootScale)

os.chdir(Path.home() / 'dev' / 'py_stuff' / 'google_health')

hr_data_dir = Path("in")/'Takeout/Google Health/Physical Activity_GoogleData/'
hrv_data_dir = Path("in")/'Takeout/Google Health/Heart Rate Variability/'
sleep_data_dir = Path("in")/ "Takeout/Google Health/Sleep Score/"


hr_files = [hr_data_dir/x for x in os.listdir(hr_data_dir) if x.startswith('heart_rate_202')]
hrv_files = [hrv_data_dir/x for x in os.listdir(hrv_data_dir) if x.startswith('Heart Rate Variability Details')]
sleep_files = [sleep_data_dir / "sleep_score.csv"]

hr_dat = pd.concat([pd.read_csv(x) for x in hr_files], axis = 0)
hrv_dat = pd.concat([pd.read_csv(x) for x in hrv_files], axis = 0)
sleep_dat = pd.concat([pd.read_csv(x) for x in sleep_files], axis = 0)

hr_dat['timestamp'] = pd.to_datetime(hr_dat['timestamp']).dt.tz_convert('America/Denver')
hrv_dat['timestamp'] = pd.to_datetime(hrv_dat['timestamp']).dt.tz_localize("UTC").dt.tz_convert('America/Denver')
sleep_dat['timestamp'] = pd.to_datetime(sleep_dat['timestamp']).dt.tz_convert('America/Denver')

for d in [hr_dat, hrv_dat, sleep_dat]:
    d.sort_values('timestamp', inplace = True)


dat = pd.merge_asof(
    hr_dat, hrv_dat,
    on='timestamp',
    direction='nearest',
    tolerance=pd.Timedelta('2min30s'),   # half the 5-min HRV interval
)

dat = pd.merge_asof(dat, sleep_dat,
    on='timestamp',
    direction='nearest',
    tolerance=pd.Timedelta('12hr'),
)


dat.rename({'beats per minute':"bpm"}, axis = 1, inplace = True)


# dat['bpm_moving_avg'] =moving_avg(dat['bpm'], k = 100)
dat['bpm_moving_avg'] =dat['bpm'].rolling(window = 115, min_periods=1, center = True).mean()
dat['bpm_moving_var'] =dat['bpm'].rolling(window = 115, min_periods=1, center = True).var()

dates = dat['timestamp'].dt.floor('D').unique()
night_periods = pd.DataFrame({
    'xmin': dates,
    'xmax': dates + pd.Timedelta(hours=6),   # e.g. midnight-6am as "night"
})
dat

p = (
    ggplot()
    + geom_rect(aes(xmin='xmin', xmax='xmax', ymin=-np.inf, ymax=np.inf),
                data=night_periods, fill='grey', alpha=0.3)
    + geom_line(aes(x='timestamp', y='bpm_moving_avg'), data=dat)
    + theme_bw()
    + theme(figure_size = (20,6))
)
p.save(Path("out")/'heart_rate.pdf', dpi=200)
p
p = (
    ggplot()
    + geom_rect(aes(xmin='xmin', xmax='xmax', ymin=-np.inf, ymax=np.inf),
                data=night_periods, fill='grey', alpha=0.3)
    + geom_line(aes(x='timestamp', y='rmssd'), data=dat)
    + theme_bw()
    + theme(figure_size = (20,6))
)
p.save(Path("out")/'heart_rate_variability.pdf', dpi=200)
p
dat[['bpm']].boxplot()
plt.savefig(Path("out")/'bpm_boxplot.png', dpi=300)

dat = dat.assign(day=dat.timestamp.dt.day, hour=dat.timestamp.dt.hour)
norm = mcolors.Normalize(vmin=dat['hour'].min(), vmax=dat['hour'].max())

fig, ax = plt.subplots()
for hour, group in dat.groupby('hour'):
    group['bpm'].plot.kde(bw_method=.1, alpha=1, color=cm.viridis(norm(hour)), ax=ax, label=hour)
plt.legend(title='hour', ncol = 2)
plt.xscale("squareroot")
plt.savefig(Path("out")/'bpm_kde.png', dpi=300)

fig, ax = plt.subplots()
dat.groupby("hour")[['bpm']].transform(np.sqrt).join(dat['hour']).groupby('hour').mean().transform(np.square).rolling(2, min_periods  = 0, step = 1).mean().squeeze().plot(ax = ax, label = 'rolling_mean')
dat.groupby("hour")[['bpm']].transform(np.sqrt).join(dat['hour']).groupby('hour').mean().transform(np.square).squeeze().plot(ax = ax, label = 'bpm')
plt.legend()
plt.show()
