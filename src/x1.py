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
