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
dat_path = Path('in/Takeout/Google Health/Global Export Data/')
dat_file_path = [f for f in os.listdir(dat_path) if 'sleep' in f]
dat_file_path = dat_file_path[0] if len(dat_file_path) == 1 else dat_file_path

with open(dat_path / dat_file_path, 'r') as f:
    d = json.load(f)

dat = pd.DataFrame(d)
dat.columns = dat.columns.str.replace(" ", "_").str.lower()
for col in ['starttime', 'endtime']:
    dat[col] = pd.to_datetime(dat[col]).dt.tz_localize('America/Denver')

dat = dat.sort_values('starttime', ascending=False)
dat['startdate'] = dat['starttime'].dt.date
dat['enddate'] = dat['endtime'].dt.date
dat = dat[dat.startdate < dat.enddate]

long = dat[['startdate','starttime', 'endtime']].melt(id_vars = ['startdate'])
long['time'] = long['value'].dt.time
long['variable']  = pd.Categorical(long['variable'],categories = ['starttime','endtime'])

hour = long['value'].dt.hour + long['value'].dt.minute / 60
long['hour_adj'] = hour.where(hour >= 12, hour + 24)

long = long.sort_values('value')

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

D = dat[['starttime', 'endtime', 'startdate', 'enddate']]

D['start'] = D['starttime'].dt.hour + (D['starttime'].dt.minute / 60)
D['end'] = D['endtime'].dt.hour + (D['endtime'].dt.minute / 60)

def hr_to_rad(h, undo = False):
    if undo:
        return (h*12) / np.pi
    else:
        return h * (np.pi / 12)

def wrap_pi(x):
        return (x + np.pi) % (2*np.pi) - np.pi
def print_time(h):
    dec = h%1
    hr = h - dec
    return f"{hr:.0f}:{dec*60:.0f}"

D['start_rad'] = D[['start']].transform(hr_to_rad)
D['end_rad'] = D['end'].transform(hr_to_rad)

D['start_rad_wrapped'] = wrap_pi(D['start_rad'])
D['end_rad_wrapped'] = wrap_pi(D['end_rad'])


# ———— Inform prior awake time ————
raw_awake_hr = (D['start'] - D['end']) % 24

# stats.beta.shapes
a,loc,scale = stats.skewnorm.fit(raw_awake_hr)

fig, ax = plt.subplots(figsize=(6, 5))
ax.hist(raw_awake_hr, bins=15, density=True, alpha=.3, label='observed awake duration', color='#ff7f0e')
ax.plot(*kde(raw_awake_hr), label = 'observed duration', color='#ff7f0e', alpha = .4)
ax.set_xlabel('hours awake')
x = np.linspace(raw_awake_hr.min()-3, raw_awake_hr.max()+3, 200)
ax.plot(x, stats.skewnorm.pdf(x, a, loc=loc, scale=scale), label='fitted skewnorm', color = '#c4290d')
ax.legend()
plt.show()

# ——— Model ———
with pymc.Model() as model:
    wake = pymc.VonMises("wake", mu = hr_to_rad(7.5), kappa = 1/ (hr_to_rad(1)**2))
    # time_awake = pymc.Gamma("time_awake", mu = hr_to_rad(12), sigma = hr_to_rad(2))
    time_awake = pymc.SkewNormal("time_awake", mu = hr_to_rad(loc), sigma = hr_to_rad(scale), a = a)
    sleep_mu = pymc.Deterministic('sleep_mu', wake + time_awake)
    kappa_wake = pymc.HalfNormal("kappa_wake", sigma= 1/(hr_to_rad(2)**2))
    kappa_sleep = pymc.HalfNormal("kappa_sleep",sigma = 1/(hr_to_rad(2)**2))
    y_wake = pymc.VonMises('y_wake',mu = wake, kappa = kappa_wake, observed =  D['end_rad_wrapped'].to_numpy())
    y_sleep = pymc.VonMises('y_sleep',mu = sleep_mu, kappa = kappa_sleep, observed =  D['start_rad_wrapped'].to_numpy())
    fit = pymc.sample(init="adapt_diag",chains=5,cores=5,draws=3000,tune=1500, random_seed = 1233) # , target_accept=0.9,  initvals={"wake": hr_to_rad(7.5),"time_awake": hr_to_rad(12),"kappa_wake": 5.0,"kappa_sleep": 5.0,},)

# ——— Summary ———
# az.plot_forest(fit); plt.show()
summ = az.summary(fit)
print(summ)
summ_hr = pd.concat([hr_to_rad(summ['mean'], True),hr_to_rad(summ['sd'], True)], axis = 1)
print(summ_hr)

def plot_MAP(x,y, ax):
    MAP = x[np.argmax(y)]
    ax.text(MAP, y[np.argmax(y)], s = f'MAP = {MAP:.2f}', ha = 'center')

# ———— Plot ————

fig, ax = plt.subplots(3,1,figsize=(8,8))
for i, par in enumerate(['wake', 'sleep_mu']):
    draws = fit.posterior[par].values
    for i in range(draws.shape[0]):
        x,y = kde(hr_to_rad(draws[i,:],  True))
        ax[0].plot(x,y, alpha = .4, color = 'grey')
    x,y = kde(hr_to_rad(draws.ravel(),  True))
    plot_MAP(x,y, ax = ax[0])
    ax[0].plot(x,y, alpha = .9, color = 'blue')
    lo, hi =hr_to_rad(np.quantile(draws.ravel(), [.025, .975]), True)
    ax[0].axvspan(lo,hi, alpha=.3)
ax[0].set_title("Wake and Sleep Time Posteriors")

draws = 2*np.pi - fit.posterior['time_awake'].values
for i in range(draws.shape[0]):
    x,y = kde(hr_to_rad(draws[i,:],  True))
    ax[1].plot(x,y, alpha = .4, color = 'grey')
x,y = kde(hr_to_rad(draws.ravel(),  True))
plot_MAP(x,y, ax = ax[1])
ax[1].plot(x,y, alpha = .9, color = 'blue')
lo, hi =hr_to_rad(np.quantile(draws.ravel(), [.025, .975]), True)
ax[1].axvspan(lo,hi, alpha=.3)
ax[1].set_title("Sleep Duration Posterior")

draws = fit.posterior['time_awake'].values
for i in range(draws.shape[0]):
    x,y = kde(hr_to_rad(draws[i,:],  True))
    ax[2].plot(x,y, alpha = .4, color = 'grey')
x,y = kde(hr_to_rad(draws.ravel(),  True))
plot_MAP(x,y, ax = ax[2])
ax[2].plot(x,y, alpha = .9, color = 'blue')
lo, hi =hr_to_rad(np.quantile(draws.ravel(), [.025, .975]), True)
ax[2].axvspan(lo,hi, alpha=.3)
ax[2].set_title("Awake Time Posterior")

plt.tight_layout()
plt.savefig('out/sleep_wake_posteriors.pdf')


sleep = fit.posterior['sleep_mu'].values.ravel()
wake = fit.posterior['wake'].values.ravel()

mask = (wake>hr_to_rad(7+(15/60))) & (wake< hr_to_rad(7 +(30/60)))
mask.sum()
hr_to_rad(np.quantile(sleep[mask], [.025, .5,.975]), True) % 24

mask = (sleep>hr_to_rad(22)) & (sleep < hr_to_rad(23))
mask.sum()
hr_to_rad(np.quantile(wake[mask], [.025, .5,.975]), True) % 24


time_awake_rad = fit.posterior['time_awake'].values.ravel()
wake_fixed = hr_to_rad(7+(26/60))
sleep_given_wake_rad = wrap_pi(wake_fixed + time_awake_rad)
hr_to_rad(np.quantile(sleep_given_wake_rad, [.025, .5,.975]), True) % 24
plt.plot(*kde(hr_to_rad(sleep_given_wake_rad, True)%24))
(hr_to_rad(sleep_given_wake_rad, True)%24).mean()

# # \\\\
# # \\\\
# # ———— Model sleep as function of wake
# # \\\\
# # \\\\
#
#
# # ——— Model ———
# with pymc.Model() as model:
#     wake = pymc.VonMises("wake", mu=hr_to_rad(7.5), kappa=1/(hr_to_rad(1)**2))
#     b0 = pymc.Normal("b0", mu=hr_to_rad(12), sigma=hr_to_rad(2))   # baseline duration
#     b1 = pymc.Normal("b1", mu=0, sigma=hr_to_rad(1))               # how duration shifts per unit wake-time
#     time_awake = pymc.Deterministic("time_awake", b0 + b1 * wake)  # still additive into mu_sleep -- b1*wake is now just a regression coefficient on wake as a *predictor*, not rescaling wake itself
#     mu_sleep = wake + time_awake
#     kappa_sleep = pymc.HalfNormal("kappa_sleep", sigma=1/(hr_to_rad(2)**2))
#     y_sleep = pymc.VonMises('y_sleep', mu=mu_sleep, kappa=kappa_sleep, observed=D['end_rad_wrapped'].to_numpy())
#     fit = pymc.sample(init="adapt_diag", chains=5, cores=5, draws=3000, tune=1500, target_accept=0.9, random_seed=1233)
#
# # ——— Summary ———
# summ = az.summary(fit)
# az.summary(fit, var_names=['b1'], ci_prob=0.95)
# print(summ)
# summ_hr = pd.concat([hr_to_rad(summ[x], True) for x in ['mean','sd']], axis = 1)
# print(summ_hr)
#
# wake_data = D['end_rad'].to_numpy()[:, None]      # shape (n_obs, 1)
# b1 = fit.posterior['b1'].values.ravel()             # shape (n_draws,)
# b0 = fit.posterior['b0'].values.ravel()             # shape (n_draws,)
#
# sleep_pred = wake_data * (1 + b1) + b0              # broadcasts -> shape (n_obs, n_draws)
# sleep_pred_hr = hr_to_rad(sleep_pred, True)
#
# predictive_check_resid = pd.DataFrame(sleep_pred_hr).sub(D['start'].to_numpy(), axis = 0)
# plt.figure(figsize=(10, 6))
# sns.kdeplot(predictive_check_resid.T, legend = False, palette  = ['grey'] * len(predictive_check_resid), alpha = .4)
# plt.show()
#
# # P(error<1)
# (np.abs(predictive_check_resid.T) >= 1).mean()
#
# # bayes factor: P(H1) / P(H0)
# posterior_density_at_0 = stats.gaussian_kde(fit.posterior['b1'].values.ravel())(0)
# prior_density_at_0 = stats.norm.pdf(0, loc=0, scale=hr_to_rad(1))   # match your actual b1 prior
# bf_01 = (posterior_density_at_0 / prior_density_at_0)[0]
#
