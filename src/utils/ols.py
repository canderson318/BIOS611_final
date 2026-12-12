import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class OLS(BaseEstimator, RegressorMixin):
    def __init__(self, learning_rate = 1e-2, n_iter = 1000):
        self.learning_rate = learning_rate
        self.n_iter = n_iter

    def fit(self, X, y):
        self.lr_ = np.atleast_1d(np.asarray(self.learning_rate)).ravel()
        if len(self.lr_)==1: self.lr_ = np.repeat(self.lr_,self.n_iter)

        self.X, self.Y = np.asarray(X, float), np.asarray(y, float)
        Xm, Ym = self.X.mean(0), self.Y.mean(0)
        Xs, Ys = self.X.std(0,ddof = 0), self.Y.std(0,ddof = 0)
        Xscl, Yscl = (self.X - Xm) / Xs, (self.Y - Ym) / Ys
        self.n_, self.p_ = self.X.shape

        self.intercept_ = 0
        beta = np.zeros(self.p_)

        self.loss_ = []
        for i,lr in enumerate(self.lr_):
            resid = (Yscl - (Xscl@beta))
            self.loss_.append( (2/self.n_) * (resid**2).mean()) # mean square error
            dW = -(2/self.n_) * (Xscl.T @ resid) # how each variable correlates to error, d`/slope: negative, increase parameter, positive, decrease parameter
            beta -= lr * dW

        self.coef_ = beta * Ys  / Xs
        self.intercept_ = Ym -  (Xm @ self.coef_)
        return self

    def predict(self, X):
        return np.asarray(X, float).dot(self.coef_) + self.intercept_

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    N,P = 100,10
    rng = np.random.default_rng(134)
    X = np.array([rng.normal(size = N) for _ in range(P)]).T
    w = rng.normal(size = 10)
    y = X.dot(w) + rng.normal(0,2,size = N)
    X,y = X-X.mean(0), y - y.mean(0)
    mod = OLS(n_iter = 50, )
    _ = mod.set_params(learning_rate = np.geomspace(.001,.5,num = mod.n_iter)[::-1])
    _ = mod.fit(X,y)
    mod.score(X,y)

    plt.figure().gca().plot(mod.loss_, '.-'); plt.xscale("log"); plt.yscale("linear")
    plt.figure().gca().scatter(y, mod.predict(X)); plt.axline((0,0), slope = 1, linestyle = '--', color = 'grey', zorder = 0)
