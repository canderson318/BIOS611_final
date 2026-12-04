import os
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats
from scipy.sparse.linalg import svds
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats.distributions import levy_gen
import seaborn as sns

from sklearn.base import clone
from sklearn.metrics.cluster import homogeneity_completeness_v_measure
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.preprocessing import StandardScaler,SplineTransformer
from sklearn.compose import make_column_transformer

from sklearn.metrics import silhouette_score
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

ROOT = Path('/Users/canderson/Documents/school/BIOS6011/assignments/final')
os.chdir(ROOT)

from src.utils.plot_lm import *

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
X = X.join(d.loc[:, sleep_cols])
X.isna().mean().pipe(lambda x: x[x>0])
X = X.T.drop_duplicates().T


def mice(Y, m=5, max_iter=25, seed=0):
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
# PCs.columns.to_list()
# pcs = (0,4)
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
        ax.legend(handles=[Line2D([0], [0], color=cmap_d[c], lw=2, label=f'cluster {c}') for c in shown],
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

X.columns[X.columns.str.contains("sleep")]
#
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



# Sleep Score ~ Hours + REM% + Deep% + HRBR + Hours*REM + Hours*Deep + Hours*HRBR + Total Sleep Time + Sleep Rate + Month
y_src = 'sleep_overall_score'
y_name = y_src

F = pd.DataFrame(index=d.index)
F['hours']       = d['sleep_minutes_asleep'] / 60
F['rem']         = d['sleep_rem_sleep_percent'] / 100                  # percent -> fraction
F['deep']        = d['sleep_deep_sleep_minutes'] / d['sleep_minutes_asleep']  # deep share of sleep (no % column in export)
F['hrbr']        = d['sleep_hr_below_resting_hr']                      # already a fraction
F['hours_rem']   = F.hours * F.rem
F['hours_deep']  = F.hours * F.deep
F['hours_hrbr']  = F.hours * F.hrbr
F['total_sleep'] = d['sleep_minutes_in_sleep_period'] / 60             # time in bed / sleep period
F['hours_exercise']  = d.active_minutes_moderate_max / 60
F['hr_zone']  = d.hr_zone_vigorous_max_bpm
F['sleep_rate']  = F.hours / F.total_sleep
F = F.join(pd.get_dummies(d.index.month, prefix='month', drop_first=True, dtype=float).set_index(d.index))
F = F.join(pd.get_dummies(d.index.weekday, prefix='dow', drop_first=True, dtype=float).set_index(d.index))
# F = F.join(pd.DataFrame(dict(month = d.index.month), index = d.index))
# F = F.join(pd.DataFrame(dict(day = d.index.weekday), index = d.index))

F[y_name] = d[y_src]

D = F.dropna()
D = D.loc[:, D.nunique() > 1]                         # drop constant columns
D = (D - D.mean()) / D.std()                          # z-score; intercept ~ 0
n,p = D.shape

lev = np.diag(D.values @ np.linalg.inv(D.values.T @ D.values) @ D.values.T)
hi_lev = 2 * (p+1) / n
plt.plot(np.arange(len(lev)),lev);
plt.axhline(hi_lev);
for x,(y,l) in enumerate(zip(lev,D.index)):
    if y > hi_lev:
        plt.text(x,y,s = l)

D=D.loc[lev<=hi_lev, :]

# sns.pairplot(D)

y = D[y_name].to_numpy()
Z = D.drop(columns=[y_name])
x_names = Z.columns.to_list()

spl = SplineTransformer(n_knots=3, degree=2, include_bias=False)
gam = make_pipeline(make_column_transformer((spl, x_names)), RidgeCV(scoring = 'r2',alphas=np.logspace(-2, 3, 100)))

_ = gam.fit(Z,y)
print("R2=",np.round(gam.score(Z,y),2))

def lstsq(X,y,lam):
    n,p = X.shape
    X -=X.mean()
    MM = np.column_stack([np.ones(n), X])
    GRAM =MM.T@MM
    S = GRAM / n - 1
    target = (np.trace(S)/p) * lam * np.eye(p+1) # scale gram by lam proportion of average eigenvalue
    target[0,0] = 0 # intercept
    B = np.linalg.solve(GRAM +target,MM.T@y)
    return MM,B
def r2(MM,B,y):
    n,p = len(MM), MM.shape[1]-1
    y_hat = MM@B
    resid = y- y_hat
    RSS = (resid**2).sum()
    TSS = np.sum((y - y.mean())**2)
    R2 = 1-(RSS/TSS)
    n,p = len(MM), MM.shape[1]-1
    df = n - p - 1
    R2_adj = 1 - (RSS / df) / (TSS / (n - 1))
    return R2,R2_adj

# lams = np.linspace(1e-5,1,100)
# r2s = np.array([r2(*lstsq(Z,y,lam),y)[0] for lam in lams])
# betas = np.array([lstsq(Z,y,lam)[1] for lam in lams])
# plt.plot(lams,betas); plt.show()
# plt.plot(lams,r2s)

MM,B = lstsq(Z,y,gam.steps[1][1].alpha_)
print("Least Squares R2 =",r2(MM,B,y)[0].round(2))
resid_lstsq = y - MM@B
resid_gam = y - gam.predict(Z)

fig,ax = plt.subplots(1,2, width_ratios = (3,1), figsize = (10,5))
for resid in [resid_gam,resid_lstsq]:
    p = ax[0].scatter(np.arange(len(resid)),resid, alpha = .7);
    std = resid.std()
    mu = resid.mean()
    ax[0].axhspan(mu+std,mu-std, color =p.get_facecolor()[0] , zorder = 0, alpha = .3);
    ax[1].hist(x = resid, orientation = 'horizontal', alpha = .4)
ax[0].axhline(0, linestyle = '--', color = 'gray', zorder = 0);
fig.figure.show()

d = d.drop(columns = 'resid')
d= d.join(pd.Series(resid_gam,name = 'resid',index = D.index))

d.select_dtypes('number').corr()[['resid']].join(pd.Series(d.isna().mean(axis = 0),name = 'missing')).sort_values(['missing','resid'],key = np.abs, ascending = [True,False]).dropna().head(40)

# plot fits
ct   = gam.steps[0][1]
spl  = ct.named_transformers_['splinetransformer']
nb   = spl.n_features_out_ // len(x_names)          # basis cols per feature
W    = gam.steps[-1][1].coef_.reshape(len(x_names), nb)          # row j = weights for feature j

curves = {}
for j, name in enumerate(x_names):
    g = np.linspace(Z[name].min(), Z[name].max(), 100)
    # evaluate feature j's spline alone (other columns of the input are irrelevant)
    base = np.tile(Z.mean().to_numpy(), (100, 1))   # every feature at its mean
    base[:, j] = g                                    # feature j sweeps the grid
    Bj = spl.transform(base)[:, j*nb:(j+1)*nb]        # only feature j's basis block
    f  = Bj @ W[j]
    curves[name] = (g, f - f.mean())                # centered: effect relative to average


# nm = x_names[0]
for nm in x_names:
    g, f   = curves[nm]
    fj_obs = np.interp(Z[nm], g, f)           # f_j evaluated at observed x
    fj_obs_cen = fj_obs - fj_obs.mean()           # center over the data, not the grid
    f_c    = f - fj_obs.mean()
    plt.figure()
    plt.plot(Z[nm], fj_obs_cen+resid_gam , 'o', alpha=.6)   # partial residuals
    plt.plot(g, f_c, label=nm)
    plt.xlabel(nm); plt.ylabel('partial effect on score (z)'); plt.legend()
