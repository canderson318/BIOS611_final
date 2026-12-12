from warnings import warn
from sklearn.exceptions import ConvergenceWarning
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data

class Lasso(RegressorMixin, BaseEstimator):
    """Lasso by coordinate descent, minimizing ||y - Xw||^2 + c * ||w||_1."""

    def __init__(self, c=1.0,tol = 1e-6, max_iter=100, warn = False):
        self.c = c
        self.tol = tol
        self.max_iter = max_iter
        self.warn = warn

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
        G, Xy = X.T @ X, X.T @ y
        w = np.zeros(len(G)) # starting values
        thresh = self.c / 2          # objective is ||y-Xw||^2 + c||w||_1 (no 1/n), so no n here
        for i in range(self.max_iter):
            max_step = 0.0
            for j in range(len(w)):
                z = G[j, j]
                if z == 0:
                    continue
                rho = Xy[j] - G[j] @ w + z * w[j]
                new = self._soft_threshold(rho, thresh, z)
                max_step = max(max_step, abs(new - w[j]))
                w[j] = new
            if max_step < self.tol:
                break
        else:
            if self.warn:
                warn(f"Early stopping criteria not met at max_iter = {self.max_iter}", ConvergenceWarning)
        self.n_iter_ = i + 1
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
