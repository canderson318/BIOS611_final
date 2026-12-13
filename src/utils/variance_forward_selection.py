import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.utils.validation import check_is_fitted, validate_data


class TotalVarianceForwardSelector(SelectorMixin, BaseEstimator):
    """Greedy forward selection: add the feature that explains the most remaining variance of the whole matrix, regress it
    out of every feature, and repeat until the selected features explain `variance_thresh` of the total variance.
    Label-free (y is ignored).

    selected_indices_: feature indices in the order picked
    explained_variance_ratio_: cumulative fraction of total variance explained after each pick
    """
    def __init__(self, variance_thresh=0.95):
        self.variance_thresh = variance_thresh

    def fit(self, X, y=None):
        if not 0 < self.variance_thresh <= 1:
            raise ValueError("variance_thresh must be in (0, 1]")
        X = validate_data(self, X, dtype=float)
        # residual matrix
        R = X - np.mean(X, axis=0)
        sd = np.std(R, 0, ddof=1)
        R = R / np.where(sd > 0, sd, 1) # constant features stay 0 and are never picked

        total_var = np.sum(R ** 2)
        if total_var == 0:
            raise ValueError("X has no variance")
        n_features = X.shape[1]
        min_ss = 1e-10 * np.sum(R ** 2, axis=0) # a feature with less than this left is already explained

        self.selected_indices_ = []
        self.explained_variance_ratio_ = []
        for _ in range(n_features):
            gram = R.T @ R
            numerators = np.sum(gram ** 2, axis=0)
            denominators = np.diag(gram)
            ok = denominators > min_ss
            if not ok.any(): # is every feature explained by the picks?
                break
            gains = np.where(ok, np.divide(numerators, denominators, out=np.zeros(n_features), where=ok), -1.0)

            best_j = int(np.argmax(gains)) # pick the one that best explains remaining variance
            self.selected_indices_.append(best_j)

            u = R[:, [best_j]]
            u = u / np.linalg.norm(u) # unit norm 1-predictor
            R = R - u @ (u.T @ R) # update residual matrix

            self.explained_variance_ratio_.append(1.0 - (np.sum(R ** 2) / total_var)) # compute remaning variance explained, minus 1 is what this var explained
            if self.explained_variance_ratio_[-1] >= self.variance_thresh - 1e-12:
                break

        self.support_mask_ = np.zeros(n_features, dtype=bool)
        self.support_mask_[self.selected_indices_] = True
        return self

    def _get_support_mask(self):
        check_is_fitted(self, "support_mask_")
        return self.support_mask_
    def _get_explained_variance_ratio(self):
        check_is_fitted(self, "explained_variance_ratio_")
        return np.array(self.explained_variance_ratio_)


def forward_var_selection(X, var_thresh):
    """Column indices (in pick order) that reach var_thresh, and the cumulative variance explained by every possible pick
    (the full curve, past the threshold, for plotting)."""
    f = TotalVarianceForwardSelector(variance_thresh=1.0).fit(np.asarray(X, float))
    cum = np.array(f.explained_variance_ratio_)
    k = min(np.searchsorted(cum, var_thresh - 1e-12) + 1, len(cum))
    return np.array(f.selected_indices_)[:k], cum


if __name__ == "__main__":
    from sklearn.datasets import load_wine
    import matplotlib.pyplot as plt
    d = load_wine(as_frame=True)['data']
    d = d - d.mean(0) / d.std(0)
    f = TotalVarianceForwardSelector(variance_thresh=1).fit(d)
    print(f.get_support())
