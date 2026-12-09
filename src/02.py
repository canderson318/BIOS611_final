import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

from scipy import stats
from scipy.sparse.linalg import svds
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
# from matplotlib.lines import Line2D
import seaborn as sns
import arviz as az

from sklearn.base import clone
from sklearn.metrics.cluster import homogeneity_completeness_v_measure
from sklearn.model_selection import RepeatedKFold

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

# \\\
# \\\
# ——— Load and format data
# \\\
# \\\
INFILE = ROOT / "out" / 'daily_health.parquet'

d = pd.read_parquet(INFILE)
d = d.set_index("date")
d['dow'] = d.dow.astype('category').cat.reorder_categories(['Monday',   'Tuesday',   'Wednesday',   'Thursday',   'Friday',   'Saturday', 'Sunday'], ordered = True)

d.columns[d.columns.str.contains("sleep")]

dur_summ = d.groupby("dow")['sleep_minutes_asleep'].describe().reset_index()
dur_summ['ME_est'] = 1.96 * (dur_summ['std']/np.sqrt(dur_summ['count']))
dur_summ['ME'] = dur_summ['75%'] - dur_summ['25%']


sleep_start_summ = d.groupby("dow")['sleep_start_hour'].describe().reset_index()
sleep_start_summ['ME_est'] = 1.96 * (sleep_start_summ['std']/np.sqrt(sleep_start_summ['count']))
sleep_start_summ['ME'] = sleep_start_summ['75%'] - sleep_start_summ['25%']

fig, ax1 = plt.subplots()
ax2 = ax1.twinx()
# slight x offset so the two series don't overlap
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
ax2.tick_params(axis='y', colors='C1')
ax1.set_title("Last night's sleep")
ax1.legend([e1, e2], ['Duration', 'Start hour'], loc='upper left')
fig.tight_layout()
plt.show()


# \\\\
# \\\\
# ———— SVD
# \\\\
# \\\\

# ——— subset data by least missing ———
d_numeric = d.select_dtypes('number').copy()
miss = d_numeric.isna().mean()
res = []
for t in np.sort(miss.unique()):
    cols = miss.index[miss <= t]
    n = d_numeric[cols].dropna().shape[0]
    res.append((t, len(cols), n))
res = pd.DataFrame(res, columns=['t', 'p', 'n'])
res['ratio'] = res.n / res.p
res['info'] = res.n * res.p # complete-case cells kept

best_info = res.loc[res['info'].idxmax()]            # most data kept
ok = res[res.n >= res.p]                             # n >= p
best_np = ok.loc[ok.p.idxmax()] if len(ok) else None # most columns with n >= p

~np.isnan(np.array(res.t)) & ~np.isnan(np.array(res.t))

# sns.scatterplot(res, x = 't', y = 'info')
# plot_lm(res['t'],res['info'],method = 'gam',k = 14)

T = best_info.t
X = d_numeric.copy()
X = X.loc[:,X.isna().mean().lt(T).values]
sleep_cols = ["sleep_minutes_asleep", "sleep_minutes_awake", "sleep_overall_score", "sleep_duration_score", "sleep_composition_score", "sleep_revitalization_score", "sleep_time_minutes", "sleep_deep_sleep_minutes", "sleep_rem_sleep_percent", "sleep_resting_heart_rate", "sleep_goal_minutes", "sleep_hr_below_resting_hr", "stage_min_asleep", "sleep_start_hour", "sleep_end_hour"]
# sleep_cols = ['sleep_minutes_in_sleep_period', 'sleep_minutes_after_wake_up', 'sleep_minutes_to_fall_asleep', 'sleep_minutes_asleep', 'sleep_minutes_awake', 'sleep_minutes_longest_awakening', 'sleep_minutes_to_persistent_sleep', 'stage_min_asleep', 'sleep_start_hour', 'sleep_end_hour', 'nap_minutes_asleep',]

X = X.join(d.loc[:, sleep_cols])
X.isna().mean().pipe(lambda x: x[x>0])
X = X.T.drop_duplicates().T

def mice(Y, m=5, max_iter=10, seed=0):
    """m imputed copies of Y (chained equations, drawing from the posterior), as a list of DataFrames."""
    out = []
    for i in range(m):
        imp = IterativeImputer(sample_posterior=False, max_iter=max_iter, random_state=seed + i)
        out.append(pd.DataFrame(imp.fit_transform(Y), Y.index, Y.columns))
    return out

imputed = mice(X, m=5) # X with its real missing values
point = sum(imputed) / len(imputed) # pooled point estimate
between_sd = pd.concat(imputed).groupby(level=0).std()  # spread across imputations (uncertainty per cell)

assert np.allclose(X[X.notna()], point[X.notna()],equal_nan = True)

X = point
# X = X.fillna(X.mean(axis = 0))

X = X.sub(X.mean(axis= 0), axis = 1).div(X.std(axis= 0), axis = 1)
mask = X.var().notna() & X.var().gt(1e-16)
print((~mask).sum(),"Variables with deficient variance")
X = X.loc[:,mask.values]

# U,s,Vt = np.linalg.svd(X,full_matrices  = False)
U,s,Vt = svds(X.values,k = min(X.shape)-1)
ord = np.argsort(s)[::-1]
s = s[ord]
U = U[:,ord]
Vt = Vt[ord,:]
prop_var = np.cumsum(s**2) / (s**2).sum()
k_comp = np.argmin(np.abs(prop_var - 0.8))
U = U[:,:k_comp]
s = s[:k_comp]
Vt = Vt[:k_comp,:]
# X_k = (U * s) @ Vt

PCs = pd.DataFrame(U*s,X.index,[f"PC{i}" for i in range(k_comp)])

# PCs = PCs.join(d)
# pcs = (0,1)
# sns.scatterplot(PCs,x = f'PC{pcs[0]}', y = f'PC{pcs[1]}',hue = 'calories_calories_sum')
# sns.scatterplot(PCs,x = f'PC{pcs[0]}', y = f'PC{pcs[1]}',hue = 'active_minutes_light_sum')
# sns.scatterplot(PCs,x = f'PC{pcs[0]}', y = f'PC{pcs[1]}',hue = 'sleep_overall_score')
# dt = PCs[PCs.PC0.lt(-10)&PCs.PC1.gt(10)&PCs.PC1.lt(15)].index
# d.columns[d.columns.str.contains('sleep')]
# d.loc[dt,['sleep_start_hour','sleep_end_hour']]

# \\\\
# \\\\
# ———— Cluster features on right singular vectors
# \\\\
# \\\\

# L = pd.DataFrame(np.diag(s) @ Vt , ["PC"+str(i) for i in range(Vt.shape[0])], X.columns)
L = pd.DataFrame( Vt , ["PC"+str(i) for i in range(Vt.shape[0])], X.columns)
# L.loc['PC0'].sort_values(key = np.abs,ascending = False).head(20)
# L.loc['PC1'].sort_values(key = np.abs,ascending = False).head(20)

g = sns.clustermap(L, center = 0, cmap = 'RdBu_r', figsize=(20,10),xticklabels = 1)
g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(), ha = 'right', rotation = 60,fontsize = 10)
g.fig.savefig('out/loadings.pdf')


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

feature_clusters, Z, k, (ks,value) = cluster_features(L, how = 'silhouette')

plt.figure(figsize=(10, 7))
hierarchy.dendrogram(Z)
plt.title('Dendrogram')
plt.xlabel('Sample Index')
plt.ylabel('Distance')
plt.show()

feature_clusters.sort_values().to_string(ROOT/'x.txt')

fig, ax = biplot(L.values, X.columns, s=s, top=100, pcs=(0, 1), clusters=feature_clusters)
fig.show()


# \\\\
# \\\\
# ———— Model Sleep score
# \\\\
# \\\\

# # Converting Deep Sleep + REM to be decimals for calculation, strip % sign, make float type, and divide by 100
# sleep_data_final['DEEP SLEEP'] = sleep_data_final['DEEP SLEEP'].str.rstrip('%').astype(float) / 100
# sleep_data_final['REM SLEEP'] = sleep_data_final['REM SLEEP'].str.rstrip('%').astype(float) / 100
# sleep_data_final['HEART RATE BELOW RESTING'] = sleep_data_final['HEART RATE BELOW RESTING'].str.rstrip('%').astype(float) / 100
#
#
# # Creating an interaction between (Hours of Sleep & REM Sleep %) and (Hours of Sleep * Deep Sleep %)
# sleep_data_final['Hours REM Sleep'] = sleep_data_final['HOURS OF SLEEP'] * sleep_data_final['REM SLEEP']
# sleep_data_final['Hours Deep Sleep'] = sleep_data_final['HOURS OF SLEEP'] * sleep_data_final['DEEP SLEEP']
# sleep_data_final['Hours HRBR'] = sleep_data_final['HOURS OF SLEEP'] * sleep_data_final['HEART RATE BELOW RESTING']
# sleep_data_final['Sleep Rate'] = sleep_data_final['HOURS OF SLEEP'] / sleep_data_final['Total Sleep Time']
#
# # Sleep Score ~ Hours of Sleep + REM Sleep + Deep Sleep + HRBR + HTBR Hours + REM Hours + Deep Sleep Hours + Total Sleep Time + Sleep Rate + Month

y_src = 'sleep_overall_score'
y_name = y_src

d_freq = d.asfreq('D')                      # full calendar, so a gap is NaN and not a misaligned neighbor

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
# S['floors']  = d.floors_floors_max
# S['stillness']  = d.micro_stillness_frac
S[y_name]        = d_freq[y_src]
S = S.shift(-1) # tonight's sleep, aligned to today's activity row

# ——— activity block: today, no shift
A = pd.DataFrame(index=d_freq.index)
A['hours_exercise'] = d_freq.active_minutes_moderate_max / 60
A['hr_zone']        = d_freq.hr_zone_vigorous_max_bpm.std()

A['calories']       = d_freq.calories_calories_max * d_freq.calories_in_heart_rate_zone_peak + d_freq.calories_in_heart_rate_zone_moderate
A.loc[A.calories.eq(0), 'calories']= A.calories[A.calories.gt(0)].min()
A['calories'] = np.sqrt(A.calories)

# ——— calendar: the activity day
# cal = pd.concat([
#     pd.get_dummies(d_freq.index.month,   prefix='month', drop_first=True, dtype=float),
#     pd.get_dummies(d_freq.index.weekday, prefix='dow',   drop_first=True, dtype=float),
# ], axis=1).set_index(d.index)
cal = pd.DataFrame(index = d.index)

F = pd.concat([S, A, cal], axis=1)

D = F.dropna() # drops the last day (no tonight) and any gap
D = D.loc[:, D.nunique() > 1]                         # drop constant columns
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
plt.savefig('out/point_leverage.pdf')

D=D.loc[lev<=thresh, :]
stdz = lambda x: (x - x.mean()) / x.std(ddof = 0)                          # z-score; intercept ~ 0
D = stdz(D)

y = D[y_name].to_numpy()
Z = D.drop(columns=[y_name])
x_names = Z.columns.to_list()

def lam_cv(model,grid,cv, par,**kwargs):
    res = []
    for c in grid:
        a_res = []
        for tr,te in cv.split(Z):
            mod = model(**{par: c},**kwargs)
            mod.fit(Z.to_numpy()[tr,:],y[tr])
            a_res.append(mod.score(Z.to_numpy()[te,:],y[te]))
        res.append(a_res)
    cv_res = pd.DataFrame(np.array(res), grid)
    cv_res_long = cv_res.reset_index(names = ['lam']).melt(id_vars = 'lam')

    plt.figure(figsize = (10,6))
    sns.lineplot(cv_res_long, x = 'lam', y = 'value');
    plt.xscale('log')

    lam_cv_summ = cv_res_long.groupby('lam')['value'].agg(['mean','median', 'std']).sort_values("median", ascending = False)
    best_lam = lam_cv_summ.index[0]
    print(lam_cv_summ.head(1))
    print(f"Best Lambda=",best_lam.round(4))
    return best_lam

# name: (class, penalty parameter, grid, other constructor args)
specs = {
    'ridge': (Ridge, 'lam', np.geomspace(1e-5,1,100), {}),
    'lasso': (Lasso, 'c',   np.geomspace(1,150,100),  dict(max_iter=500, tol=1e-4)),
    'ols': (OLS, None,  None, {}),
}
RESIDS = {}
FITS = {}
cv = RepeatedKFold(n_repeats=10,n_splits=5,random_state=1)

# name, (model_cls, par, grid, kwargs) = list(specs.items())[2]
for name, (model_cls, par, grid, kwargs) in specs.items():

    par_arg =  dict(kwargs)

    if par is not None:
        par_arg[par] = lam_cv(model_cls, grid, cv, par, **par_arg)
        plt.title(f'{name} CV R2')

    model = model_cls(**par_arg)
    _ = model.fit(Z,y)
    FITS[name] = model
    b0, B, R2 = model.intercept_, model.coef_, model.score(Z,y)
    print(f"{name.title()} R2 =",np.round(R2,2))

    # bootstrap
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

    boot = np.asarray(boot_B)                                   # (n_boot, p)
    boot_med = pd.Series(np.median(boot, axis = 0),Z.columns,)
    names = list(Z.columns)
    dt = az.from_dict({'posterior': {n: boot[None, :, j] for j, n in enumerate(names)}})
    pc = az.plot_ridge(dt, var_names=list(B.index[::-1]), combined=True, ridge_height=1.5,
                    figure_kwargs={'figsize': (15, 0.45 * len(B) + 1.5)})
    ax = pc.viz['edge'][B.index[0]].item().axes
    hdi = az.hdi(dt, prob=0.95)                                 # DataTree; hdi[name] -> [lower, upper]
    for j, n in enumerate(names):
        y0 = pc.viz['variable_label'][n].item().get_position()[1]   # ridge baseline y
        lo, hi = hdi[n].values
        ax.hlines(y0, lo, hi, color='grey', lw=3, zorder=5)              # 95% HDI
        ax.plot(np.median(boot_med.values[j]), y0, 'o', color='w', mec='k', zorder=6)  # median
    ax.axvline(0, ls='--', color='grey', alpha=.5, zorder=0)
    ax.set_title(f'Bootstrapped {name} coefficients (95% HDI)')
    ax.figure.savefig(f'out/{name}_coef_boot_ridgeline.pdf', bbox_inches='tight')

    if name == 'lasso':
        boot_sel = pd.Series((boot!=0).mean(0),Z.columns,)
        fig,ax = plt.subplots()
        boot_sel.sort_values(ascending = True).plot.barh(ax = ax)
        ax.set_title(f"{name.title()} Parameter Selection Frequency ")
        ax.axvline(0.5, linestyle = '--', color = 'grey', zorder = 0)
        ax.set_xlim((0,1))
        fig.tight_layout()
        fig.savefig(f"out/{name}_selection_frequency.pdf")

    # plot residuals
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
    fig.figure.savefig(f'out/{name}_residual.pdf')

    # d['resid'] = pd.Series(resid, Z.index)
    # num = d.select_dtypes('number').drop(columns='resid')
    # resid_corr = pd.DataFrame({
          # 'rho': num.corrwith(d['resid'], method='spearman'),
          # 'n':   num[d['resid'].notna()].count(),
      # }).dropna(subset=['rho']).sort_values('rho', key=np.abs, ascending=False)
    # print(resid_corr[resid_corr.n.ge(len(Z))].head(10))


    fig,ax = plt.subplots(2,7,figsize = (30,10))
    AX = ax.flatten()
    for j, nm in enumerate(x_names):
          x  = Z[nm].to_numpy()
          xm = x.mean()
          lin = model.coef_[j] * (x - xm)                       # linear partial effect at observed x
          xs = np.array([x.min(), x.max()])
          AX[j].plot(x, lin + resid, 'o', alpha=.5, color='C1', label=f'{name} partial resid')
          AX[j].plot(xs, model.coef_[j] * (xs - xm), color='C1', ls='--', label=f'{name} fit')
          AX[j].set_xlabel(nm);
          AX[j].set_ylabel('partial effect on score (z)');
          AX[j].legend()
    fig.savefig(f'out/partial_resid_{name}_fit.pdf')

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
fig.figure.savefig(f'out/residual.pdf')
