import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


def get_interval(draws, prob=0.95, kind="CI"):
    """Interval holding `prob` of the draws. kind='HDI': shortest interval; kind='CI': equal-tailed quantile interval."""
    if kind == 'HDI':
        s = np.sort(np.asarray(draws, float))
        k = int(np.ceil(prob * len(s)))
        w = s[k - 1:] - s[:len(s) - k + 1]
        i = w.argmin()
        return s[i], s[i + k - 1]
    elif kind == 'CI':
        d = 1 - prob
        return tuple(np.quantile(draws, [d / 2, 1 - d / 2]))   # (lower, upper)
    else:
        raise ValueError(f"kind must be 'HDI' or 'CI', got {kind!r}")

def ridgeline(draws, names, order=None, prob=0.95, height=1.5, color='C0', ref=0,
              title=None, figsize=None, ax=None, show=0.99, interval = 'CI'):
    """Ridgeline plot of bootstrap/posterior draws, one density per variable.
    draws : (n_draws, p) array, column j holds draws for names[j]
    names : list of p labels
    order : labels top-to-bottom (default: the order in `names`)
    prob  : mass of the shaded HDI
    height: peak height of each ridge in row units (>1 overlaps neighbours)
    ref   : x position of a dashed reference line (None to skip)
    show  : central mass of the pooled draws (all variables together) the x-axis covers (0.99 = 0.5%..99.5% quantiles)
    Shades the `prob` HDI darker, marks the median with a white point. Returns (fig, ax).
    """
    draws = np.asarray(draws, float)
    names = list(names)
    order = names if order is None else list(order)
    tail = (1 - show) / 2                                       # x-range = central `show` mass of ALL draws pooled together,
    lo_x, hi_x = np.quantile(draws.ravel(), [tail, 1 - tail])   # so one wide parameter can't set the bounds
    pad = 0.05 * (hi_x - lo_x)
    xs = np.linspace(lo_x - pad, hi_x + pad, 400)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize or (8, 0.45 * len(order) + 1.5))
    else:
        fig = ax.figure
    top = len(order) - 1
    for k, n in enumerate(order):
        s = draws[:, names.index(n)]
        base = top - k                                          # first in `order` plotted at the top
        z = k + 1                                               # lower rows drawn in front
        lo, hi = get_interval(s, prob, interval)
        if s.std() > 0:
            dens = stats.gaussian_kde(s)(xs)
            dens = dens / dens.max() * height
        else:                                                   # all draws identical (e.g. a lasso zero): no KDE
            dens = np.zeros_like(xs)
        ax.fill_between(xs, base, base + dens, color=color, alpha=.25, lw=0, zorder=z)
        ax.fill_between(xs, base, base + dens, where=(xs >= lo) & (xs <= hi), color=color, alpha=.6, lw=0, zorder=z)
        ax.plot(xs, base + dens, color=color, lw=.8, zorder=z)
        med   = np.median(s)
        med_y = np.interp(med, xs, dens)                  # density height at the median (already scaled to `height`)
        ax.vlines(med, base, base + med_y, color='w', ls='--', lw=1.2, zorder=len(order) + 1)
    ax.set_xlim(xs[0], xs[-1])
    ax.set_yticks(range(len(order)), order[::-1])
    if ref is not None:
        ax.axvline(ref, ls='--', color='grey', alpha=.5, zorder=0)
    ax.set_title(title or f'{prob:.0%} HDI shaded, median point')
    for sp in ['top', 'right', 'left']:
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis='y', length=0)
    fig.tight_layout()
    return fig, ax
