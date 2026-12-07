from warnings import warn
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data


class Lasso(RegressorMixin, BaseEstimator):
    """Lasso by coordinate descent, minimizing ||y - Xw||^2 + c * ||w||_1."""

    def __init__(self, c=1.0,tol = 1e-6, max_iter=100):
        self.c = c
        self.tol = tol
        self.max_iter = max_iter

    def fit(self, X, y):
        """Calculate sparse coefficients using coordinate descent"""
        X, y = validate_data(self, X, y, y_numeric=True)
        x_mean, y_mean = X.mean(axis=0), y.mean()

        self.coef_ = self._coordinate_descent(X - x_mean, y - y_mean)
        self.intercept_ = y_mean - (x_mean @ self.coef_)
        return self

    def predict(self, X):
        """Calculate yhat using X on fit coefficients"""
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        return (X @ self.coef_) + self.intercept_

    def _coordinate_descent(self, X, y):
        """Coordinate descent on coefficients.
        repeatedly
        """
        n_features = X.shape[1]
        w = np.zeros(n_features) # starting values
        for i in range(self.max_iter):
            last_w = w.copy()
            for j in range(n_features):
                idx = np.arange(n_features) != j
                partial_residual = y - X[:, idx] @ w[idx]
                rho = X[:, j] @ partial_residual # correlation of resid with with left out term
                z = X[:, j] @ X[:, j] # variance of Xj
                if z == 0:
                    continue # keep w[j] as 0
                w[j] = self._soft_threshold(rho, self.c / 2, z)
            if np.abs(last_w - w).sum() < self.tol: # if not changing break
                break
        self.n_iter_ = i+1
        if self.n_iter_ == self.max_iter:
            warn("Early stopping criteria not met at max_iter")
        return w

    @staticmethod
    def _soft_threshold(rho, thresh, z):
        return np.sign(rho) * max(abs(rho) - thresh, 0.0) / z


if __name__ == "__main__":

    import matplotlib.pyplot as plt
    from sklearn.model_selection import KFold
    from sklearn.datasets import load_wine
    import seaborn as sns
    import pandas as pd

    rng = np.random.default_rng(1234)
    D = load_wine()
    feats = D.feature_names
    feats[-1]
    X= D['data']
    X = (X-X.mean(0)) / X.std(axis = 0,ddof = 0)
    y = X[:,-1]
    X = X[:,:-1]

    model = Lasso(c = 1,tol = 1e-5)
    model.fit(X,y)
    model.score(X,y)
