import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from plotnine import *
import os
from pathlib import Path
import json
import pymc as pm
import arviz as az
import arviz_stats as azs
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

in_dir = Path("in/Takeout/Google Health/Health Fitness Data_GoogleData")
score_path = "UserSleepScores_2026-08-28.csv"
sleep_path = "UserSleeps_2026-08-28.csv"

sleep_scores = pd.read_csv(in_dir / score_path)
sleep_scores['date'] = pd.to_datetime(sleep_scores['score_time']).dt.tz_convert("America/Denver").dt.date

dat = pd.read_csv(in_dir / sleep_path)

# \\\
# \\\
# ——— Clean data
# \\\
# \\\
dat.rename({'sleep_start':"starttime",  'sleep_end':'endtime'}, axis = 1, inplace = True)
dat.columns = dat.columns.str.replace(" ", "_").str.lower()
dat_cols = ['minutes_in_sleep_period','minutes_asleep','minutes_awake',  'starttime', 'endtime', 'algorithm_version', ]
dat = dat[dat_cols]


# make date types
for col in ['starttime', 'endtime']:
    dat[col] = pd.to_datetime(dat[col]).dt.tz_convert('America/Denver')

dat = dat.sort_values('starttime', ascending=False)
dat['startdate'] = dat['starttime'].dt.date
dat['enddate'] = dat['endtime'].dt.date

dat['algorithm_version'] = dat['algorithm_version'].str[-1].astype(int)

plt.figure(figsize = (8,3))
plt.subplot(121)
dat.groupby("algorithm_version")['minutes_asleep'].plot.kde();
plt.xlabel("minutes_asleep")
plt.subplot(122)
dat.groupby("algorithm_version")['minutes_awake'].plot.kde();
plt.xlabel("minutes_awake")
plt.legend()
plt.show();

# select obs with max alg
dat = (dat.sort_values("algorithm_version")
            .drop_duplicates("startdate", keep="last")
            .reset_index(drop=True))

assert len(dat.groupby('startdate')['algorithm_version'].nunique().unique()) == 1, "Multiple versions per date"

# # filter for overnight sleeps
# dat = dat[dat.startdate < dat.enddate]

# clean scores
score_cols = ['overall_score','sleep_time_minutes', 'deep_sleep_minutes','rem_sleep_percent','resting_heart_rate', 'date']
sleep_scores = sleep_scores[score_cols].sort_values(['date','sleep_time_minutes'], ascending = False)

sleep_scores = (sleep_scores
    .groupby('date')
    .apply(lambda x: x.max())
).reset_index()

# merge sleep scores
dat = dat.merge(sleep_scores[score_cols].assign(enddate = sleep_scores['date'])).drop('date', axis = 1)

# fit line through sleep cols and make new aggregate
t_cols = ['minutes_asleep', 'sleep_time_minutes', 'minutes_in_sleep_period']
U,s,Vt = np.linalg.svd(dat[t_cols].values)
v = Vt[:1]
v *= np.sign(v.sum(0)).reshape(1,-1)
v/=v.sum(1)
dat['asleep_minutes'] = dat[t_cols].values @ v.T # weighted sum

t_cols += ['asleep_minutes']
C = dat[t_cols].corr().values.copy()
np.fill_diagonal(C, 0)
print(t_cols[C.mean(0).argmax()])


# make long format
long = dat[['startdate','starttime', 'endtime', 'enddate']].melt(id_vars = ['startdate', 'enddate'],)
long['time'] = long['value'].dt.time
long['variable']  = pd.Categorical(long['variable'],categories = ['starttime','endtime'])
# make hour
hour = long['value'].dt.hour + long['value'].dt.minute / 60
# correct hour for plotting
long['hour_adj'] = hour.where(hour >= 12, hour + 24)
# sort on datetime
long = long.sort_values('value')
# add end date to key for adding scores
long['key'] = long['enddate'].astype(str)

# \\\\
# \\\\
# ———— Plot quantiled wake/sleep times
# \\\\
# \\\\
breaks = list(range(9, 40, 1))
labels = [f'{b % 24:02d}:00' for b in breaks]

qs = (.025, 0.975)
q = long.groupby('variable', observed=True)['hour_adj'].quantile(qs)

pd.to_datetime(long.startdate).eq(pd.Timestamp("2026-10-09"))
long[pd.to_datetime(long.startdate).eq(pd.Timestamp("2026-10-09"))]
Q = q.unstack()
Q.columns = ['lo', 'hi']
Q = Q.reset_index()

print(Q)
(
    ggplot(long)
    + geom_rect(aes(ymin = 'lo', ymax = 'hi', fill = 'variable'), data = Q,
                xmin = -np.inf, xmax = np.inf, alpha = 0.2, inherit_aes = False)
    + geom_line(aes(x = 'startdate',y = 'hour_adj', group = 'startdate'))
    + geom_point(aes(x = 'startdate',y = 'hour_adj', group = 'startdate'))
    + scale_y_continuous(breaks = breaks, labels = labels)
    + theme_classic()
    + theme(axis_text_x = element_text(angle = 45,hjust = 1), figure_size = (15,5))
)

D = dat[['starttime', 'endtime', 'startdate', 'enddate']]
dat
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
dist = stats.t
df,loc,scale = dist.fit(raw_awake_hr)

fig, ax = plt.subplots(figsize=(6, 5))
ax.hist(raw_awake_hr, bins=15, density=True, alpha=.3, label='observed awake duration', color='#ff7f0e')
ax.plot(*kde(raw_awake_hr), label = 'observed duration', color='#ff7f0e', alpha = .4)
ax.set_xlabel('hours awake')
x = np.linspace(raw_awake_hr.min()-3, raw_awake_hr.max()+3, 200)
ax.plot(x, dist.pdf(x,df, loc=loc, scale=scale), label='fitted student T', color = '#c4290d')
ax.legend()
plt.show()

# ——— Model ———
with pm.Model() as model:
    wake = pm.VonMises("wake", mu = hr_to_rad(7.5), kappa = 1/ (hr_to_rad(1)**2))
    # time_awake = pm.Gamma("time_awake", mu = hr_to_rad(12), sigma = hr_to_rad(2))
    time_awake = pm.StudentT("time_awake", mu = hr_to_rad(loc), sigma = hr_to_rad(scale), nu = df)
    sleep_mu = pm.Deterministic('sleep_mu', wake + time_awake)
    kappa_wake = pm.HalfNormal("kappa_wake", sigma= 1/(hr_to_rad(2)**2))
    kappa_sleep = pm.HalfNormal("kappa_sleep",sigma = 1/(hr_to_rad(2)**2))
    y_wake = pm.VonMises('y_wake',mu = wake, kappa = kappa_wake, observed =  D['end_rad_wrapped'].to_numpy())
    y_sleep = pm.VonMises('y_sleep',mu = sleep_mu, kappa = kappa_sleep, observed =  D['start_rad_wrapped'].to_numpy())
    fit = pm.sample(init="adapt_diag",chains=5,cores=5,draws=3000,tune=1500, random_seed = 1233) # , target_accept=0.9,  initvals={"wake": hr_to_rad(7.5),"time_awake": hr_to_rad(12),"kappa_wake": 5.0,"kappa_sleep": 5.0,},)

with model:
      prior = pm.sample_prior_predictive(draws=4000, random_seed=1233)
fit['prior'] = prior['prior']

# ——— Summary ———
# az.plot_forest(fit); plt.show()
summ = az.summary(fit)
print(summ)
summ_hr = pd.concat([hr_to_rad(summ['mean'], True),hr_to_rad(summ['sd'], True)], axis = 1)
print(summ_hr)

var_names = ['time_awake', 'wake']
az.plot_prior_posterior(fit,var_names=var_names,kind="hist",); plt.show()

def plot_MAP(x,y, ax):
    MAP = x[np.argmax(y)]
    ax.text(MAP, y[np.argmax(y)], s = f'MAP = {MAP:.2f}', ha = 'center')

# ————      ————
# ———— Plot ————
# ————      ————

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
plt.show()
(24+7.35) - 23.32


# \\\\
# \\\\
# ———— Fit a conditional distribution on sleep_score ----
## P(sleep_score == x | duration, start)
# \\\\
# \\\\

# sleep_score ~ duration + start

def scale(x):
    mu = x.mean()
    sigma = x.std()
    return (x-mu)/sigma, mu, sigma

score_raw = dat['overall_score'].values
score, score_mean, score_std = scale(score_raw)

dur = dat['asleep_minutes'].values / 60
st = (dat['starttime'].dt.hour + (dat['starttime'].dt.minute / 60)).values
st = np.where(st<6, st+24, st)
rem = dat['rem_sleep_percent'].values
deep = dat['deep_sleep_minutes'].values
hr = dat['resting_heart_rate'].values

pars = dict(zip(['dur', 'st', 'rem', 'deep', 'hr'],[dur, st, rem, deep, hr]))
par_d = pd.DataFrame(pars).assign(score = score)
# sns.pairplot(par_d)
# pd.DataFrame(np.triu(par_d.corr()),par_d.columns,par_d.columns).round(2)

priors = {
    'dur': (0,1.3),
    'st':  (0,1.3),
    'rem': (0,1.3),
    'deep':(0,1.3),
    'hr': (0,1.3),
}


# ——— Model ———
with pm.Model() as model:
      b0 = pm.Normal('b0', 0, 1)
      sigma = pm.HalfNormal('sigma', 1)
      mu = b0
      for k, x in pars.items():
          b = pm.Normal(f'b_{k}', *priors[k])
          mu = mu + b * x
      pm.Normal('y', mu=mu, sigma=sigma, observed=score)
      fit = pm.sample(5000, random_seed=1233, quiet = True)

with model:
      prior = pm.sample_prior_predictive(draws=4000, random_seed=1233)

fit['prior'] = prior['prior']

# evaluate fit
print(az.summary(fit))
var_names=["b_dur", 'b_rem', 'b_deep', 'b_hr', 'b_st']
# az.plot_prior_posterior(fit,var_names=var_names,kind="hist",); plt.show()

az.plot_dist(fit)

post = fit.posterior
get = lambda k: post[k].to_numpy().ravel()

BF = pd.Series({f"b_{p}": stats.norm(*priors[p]).pdf(0) / stats.gaussian_kde(get(f'b_{p}'))(0)[0] for p in pars.keys()})
plt.barh( BF.sort_values().index, BF.sort_values(), height = .2); plt.xlabel("Bayes Factor"); plt.title("Bayes Factor")


# az.plot_bf(fit, var_names = var_names, ref_val = 0)
# bf = azs.bayes_factor(fit, var_names = var_names, ref_vals = 0)
# bfs = pd.DataFrame(pd.Series({p:bf[p].to_numpy()[0] for p in var_names}))
# bfs
# from scipy.special import lambertw
# bfs['p_low'] =np.exp([lambertw(z, k=-1).real for z in (-(1/bfs.loc[:,0]) / np.e).values])    # branch W0:  p in [1/e, 1]
# bfs['p_high'] = np.exp([lambertw(z, k=0).real for z in (-(1/bfs.loc[:,0]) / np.e).values])    # branch W0:  p in [1/e, 1]

# \\\\
# \\\\
# calculate R2
# \\\\
# \\\\
b0    = get('b0') * score_std + score_mean
sigma = get('sigma') * score_std
betas = {k: get(f'b_{k}') * score_std for k in pars.keys()}     # score points per unit of each predictor

mu = b0[:, None] + sum(betas[p][:, None]*pars[p] for p in pars.keys())
y_rep = np.random.normal(mu, sigma[:, None]) # (S, n_obs)

# R2
yhat = mu.mean(0)
n, p = len(score_raw), len(betas)
RSS = ((score_raw - yhat)**2).sum()
SSE = ((score_raw - score_raw.mean())**2).sum()
r2 = 1 - (RSS / SSE)
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
print(f"R2 = {adj_r2:.2f}")

fig, ax = plt.subplots()
for i in np.random.choice(len(y_rep), 50, replace=False):
    sns.kdeplot(y_rep[i], color='C0', alpha=.1, ax=ax)
sns.kdeplot(score*score_std + score_mean, color='k', ax=ax, label='observed')
plt.show()

betas.keys()
def plt_post(P, ax, label = ""):
    x,y =kde(P.ravel())
    hdi = az.hdi(P.ravel())
    mean = P.mean()
    mask = (x>hdi[0]) & (x< hdi[1])
    p , = ax.plot(x,y, label = label);
    c = p.get_color()
    yatmu = np.interp(mean, x, y)
    ax.fill_between(x = x[mask], y1 = y[mask], y2 = 0, alpha = .6, color = c)#, transform = plt.gca().get_xaxis_transform())
    ax.vlines(mean, 0, yatmu, ls='--', color  = c)
    ax.text(x = mean,y = yatmu, s = mean.round(2), c = c)


fig, ax = plt.subplots(1,1, figsize = (12,5))
for k,post in betas.items():
    plt_post(post, ax,label = k)
ax.legend()
ax.set_xlabel("Score/Hour")
ax.set_title("Beta posteriors with 95% HDI")
plt.show()

# |\\\
# |\\\
# P(score | sleep, wake)
# |\\\
# |\\\
X_new = np.column_stack([par_d[p].to_numpy() for p in betas])      # (n_obs, P)
B = np.column_stack([betas[p] for p in betas])                       # (S, P)
mu = b0[:, None] + B @ X_new.T                                       # (S, n_obs)

pred_mean = mu.mean(0)                       # point prediction in score points
lo, hi = np.percentile(mu , [3, 97], axis=0) # interval for the mean

# interval for a single new night:
y_new = np.random.normal(mu, sigma[:, None])
plo, phi = np.percentile(y_new, [3, 97], axis=0)

out = pd.DataFrame({'obs': dat['overall_score'], 'pred': pred_mean}, index=dat.index)
print('R2 = ', (out.corr().iloc[0, 1]**2).round(2), "RMSE = ", (((out.obs - out.pred)**2).mean()**.5).round(2))   # R², RMSE

# def form_time(t):
#     min_rat = t%1
#     hr = t-min_rat
#     min = 60*min_rat
#     return f"{hr:.0f}:{min:.0f}"
