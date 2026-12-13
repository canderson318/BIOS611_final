"""sleep-score models (OLS / ridge / lasso) on the cleaned, imputed daily data.

in : out/03.parquet
out: figures in out/  (dow_sleep, point_leverage, *_residual, *_coef_boot_ridgeline, partial_resid_*_fit, ...)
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

from sklearn.base import clone
from sklearn.model_selection import RepeatedKFold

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
A['hours_exercise'] = d_freq.active_minutes_moderate_max / 60
# A['hr_zone']        = d_freq.hr_zone_vigorous_max_bpm.std()

# A['calories']       = d_freq.calories_calories_max * d_freq.calories_in_heart_rate_zone_peak + d_freq.calories_in_heart_rate_zone_moderate
# A.loc[A.calories.eq(0), 'calories']= A.calories[A.calories.gt(0)].min()
# A['calories'] = np.sqrt(A.calories)

# ——— calendar: the activity day
# cal = pd.concat([
#     pd.get_dummies(d_freq.index.month,   prefix='month', drop_first=True, dtype=float),
#     pd.get_dummies(d_freq.index.weekday, prefix='dow',   drop_first=True, dtype=float),
# ], axis=1).set_index(d.index)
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

def lam_cv(model,grid,cv, par,X,Y,**kwargs):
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
    sns.lineplot(cv_res_long, x = 'lam', y = 'value', hue = 'variable', legend= False);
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
        par_arg[par] = lam_cv(model_cls, grid, cv, par, Z,y,**par_arg)
        plt.title(f'{name} CV R2')  # if name == 'lasso':  #     par_arg['c'] = 10**1.5
    model = model_cls(**par_arg)
    _ = model.fit(Z,y)
    FITS[name] = model
    b0, B, R2 = model.intercept_, model.coef_, model.score(Z,y)
    print(f"{name.title()} R2 =",np.round(R2,2))  # bootstrap
    def a_boot(model, rng):
        idx = rng.choice(len(Z),len(Z), replace = True)
        return model.fit(Z.to_numpy()[idx,:],y[idx]).coef_
    rng = np.random.default_rng(123)
    boot_B = [a_boot(clone(model),rng) for _ in range(999)]
    boot_q = np.quantile(boot_B, [0.025,0.975],0).T

    B = np.column_stack([model.coef_.reshape(-1,1),boot_q])
    B = pd.DataFrame(B,Z.columns,['coef', 'lo', 'hi'])
    B['me']= B.hi - B.lo
    B = B.sort_values("coef", ascending = False)

    boot = np.asarray(boot_B)  # (n_boot, p)
    BOOTS[name] = boot
    fig, ax = ridgeline(boot, Z.columns, order=B.index, figsize=(15, 0.45 * len(B) + 1.5),
                        title=f'Bootstrapped {name} coefficients (95% HDI shaded, median point)')
    fig.savefig(OUT / f'{name}_coef_boot_ridgeline.pdf', bbox_inches='tight')

    if name == 'lasso':
        boot_sel = pd.Series((boot!=0).mean(0),Z.columns,)
        fig,ax = plt.subplots()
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
# ——— Siginficance
# \\\
# # \\\

# summ = FITS['ols'].summary()
# summ.index = ['intercept'] + Z.columns.to_list()
# summ['q'] = stats.false_discovery_control(summ.p, method = 'bh')

name = "lasso"
med = np.median(BOOTS[name],0)
CI = np.quantile(BOOTS[name],[0.025, 0.975], axis = 0)
ME = CI[1] - CI[0]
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

from plotnine import *

lim = max(np.abs(summary.coef.min()), np.abs(summary.coef.max()))

np.random.seed(4)
p = (
    ggplot(data = summary.reset_index(), mapping = aes(x = 'coef', y = '-np.log10(q)', label = 'index'))
    + geom_hline(yintercept = -np.log10(0.05),linetype = '--', color = 'grey')
    + geom_vline(xintercept = 0,linetype = '--')
    + geom_point()
    + geom_text(adjust_text = {"arrowprops": {"arrowstyle": "-"}, "seed": 123})
    + theme_bw()
    + labs(y = "-log10(q)", x = 'Estimate', title= 'Lasso(sleep_score ~ features)')
    + xlim((-lim, lim))
    + theme(figure_size = (10,5), panel_grid = element_blank())
)
p.save(OUT/"lasso_volcano.pdf")

cols = ['sleep_rate', 'hours']
simple_mod = OLS().fit(Z[cols],y)
summ = simple_mod.summary()
summ.index = [summ.index[0]] + cols
simple_mod.R2_adj_
plt.scatter(Z.sleep_rate, y)
plot_lm(Z.sleep_rate, y)
