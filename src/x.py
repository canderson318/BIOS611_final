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
