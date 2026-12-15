import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from scipy import stats
import pandas as pd

class OLS(BaseEstimator, RegressorMixin):

    def fit(self, X, y):
        self.x_names_ = X.columns.to_list() if isinstance(X, pd.DataFrame) else [i for i in range(X.shape[1])]
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.n_, self.p_ = X.shape
        self.xm_, self.ym_ = X.mean(axis=0), y.mean()
        self.xsd_, self.ysd_ = X.std(axis = 0), y.std(axis = 0)
        self.xsd_[self.xsd_==0] = 1 # constant column, fix to avoid div/0
        # center and scale
        Xc, yc = X - self.xm_, y - self.ym_ # center
        Xs, ys = Xc/self.xsd_, yc/self.ysd_ # scale

        G = Xs.T @ Xs # gram matrix
        A = np.linalg.inv(G) # precision on gram
        Bs = A @ Xs.T @ ys       # solve for coefficients. ysd_ per unit xsd_
        self.coef_ = Bs * self.ysd_ / self.xsd_ # rescale coefficients back to x-scale. y per unit X
        self.intercept_ = self.ym_ - self.xm_ @ self.coef_ # intercept is what's left over from centered fit

        self.resid_ = y - (self.intercept_ + X @ self.coef_)
        rss = self.resid_ @ self.resid_
        tss = yc @ yc # yc**2 .sum
        self.s2_ = rss / (self.n_ - self.p_)
        self.cov_coef_ = self.s2_ * A @ G @ A / np.outer(self.xsd_,self.xsd_)
        self.se_intercept_ = np.sqrt(self.s2_ / self.n_ + self.xm_ @ self.cov_coef_ @ self.xm_)
        self.se_ = np.sqrt(np.diag(self.cov_coef_))
        self.R2_ = 1 - rss / tss
        self.R2_adj_ = 1 - (rss / (self.n_ - self.p_)) / (tss / (self.n_ - 1))
        return self

    def predict(self, X):
        return np.asarray(X, float).dot(self.coef_) + self.intercept_

    def summary(self):
        B = np.r_[self.intercept_,self.coef_]
        SE = np.r_[self.se_intercept_, self.se_]
        t = B / SE
        p = stats.t.sf(np.abs(t), df = self.n_-1) * 2
        summ = pd.DataFrame(dict(coef = B, se = SE, t =t, p = p),  ['intercept'] + self.x_names_)
        return summ

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    N,P = 100,10
    rng = np.random.default_rng(134)
    X = np.array([rng.normal(size = N) for _ in range(P)]).T
    w = rng.normal(size = 10)
    y = X.dot(w) + rng.normal(0,2,size = N)
    X,y = X-X.mean(0), y - y.mean(0)
    mod = OLS()
    _ = mod.set_params()
    _ = mod.fit(X,y)
    mod.score(X,y)
    mod.summary()
