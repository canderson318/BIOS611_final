import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class Ridge(BaseEstimator, RegressorMixin):
    def __init__(self, lam=0.5):
        self.lam = lam

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.n_, self.p_ = X.shape
        self.xm_, self.ym_ = X.mean(axis=0), y.mean()
        self.xsd_, self.ysd_ = X.std(axis = 0), y.std(axis = 0)
        self.xsd_[self.xsd_==0] = 1 # constant column, fix to avoid div/0
        # center and scale
        Xc, yc = X - self.xm_, y - self.ym_
        Xs, ys = Xc/self.xsd_, yc/self.ysd_

        G = Xs.T @ Xs                      # gram matrix
        mu = np.trace(G) / self.p_         # average eigenvalue of G (average variance)
        A = np.linalg.inv(G + self.lam * mu * np.eye(self.p_)) # precision on shrunk gram (scale diagonal by avg_gram * lam)
        Bs = A @ Xs.T @ ys       # solve for coefficients. ysd_ per unit xsd_
        self.coef_ = Bs * self.ysd_ / self.xsd_ # rescale coefficients back to x-scale. y per unit X
        self.intercept_ = self.ym_ - self.xm_ @ self.coef_ # intercept is what's left over from centered fit

        self.H_ = Xs @ A @ Xs.T            # hat matrix (slopes): yhat = H y
        self.edf_ = np.trace(self.H_) + 1  # +1 intercept
        self.edf_res_  = self.n_ - (np.trace(2*self.H_ - self.H_.T@self.H_) + 1)  # +1 intercept

        self.resid_ = y - (self.intercept_ + X @ self.coef_)
        rss = self.resid_ @ self.resid_
        tss = yc @ yc
        self.s2_ = rss / (self.n_ - self.edf_)
        self.cov_coef_ = self.s2_ * A @ G @ A / np.outer(self.xsd_,self.xsd_)
        self.se_ = np.sqrt(np.diag(self.cov_coef_))
        self.R2_ = 1 - rss / tss
        self.R2_adj_ = 1 - (rss / (self.n_ - self.edf_)) / (tss / (self.n_ - 1))
        return self

    def predict(self, X):
        return self.intercept_ + np.asarray(X, float) @ self.coef_
