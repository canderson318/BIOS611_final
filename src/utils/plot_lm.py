from pygam import LinearGAM, s
import statsmodels.api as sm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def get_line(x, y, k = 10, method = 'gam'):
    x,y = np.array(x), np.array(y)
    notna =~np.isnan(x) & ~np.isnan(y)
    x = x[notna]
    y = y[notna]
    if method == 'lm':
        x = sm.add_constant(x)
        mod = sm.OLS(y,x).fit()
        new_x = np.linspace(x.min(), x.max(), 100)
        line_pred_d = mod.get_prediction(sm.add_constant(new_x)).summary_frame(alpha=0.05)
        line_pred_d['x'] = new_x
    elif method == 'gam':
        mod = LinearGAM(s(0, n_splines= k)).fit(x, y)
        new_x = np.linspace(x.min(), x.max(), 100)
        line_pred = mod.predict(new_x)
        ci = mod.confidence_intervals(new_x, width=.95)
        line_pred_d = pd.DataFrame({
            'x': new_x,
            'mean': line_pred,
            'mean_ci_lower': ci[:, 0],
            'mean_ci_upper': ci[:, 1],
        })
    else:
        raise ValueError("method must be `gam` or `lm`")
    TSS = ((y - y.mean())**2).sum()
    RSS = ((y - mod.predict(x))**2).sum()
    R2 = 1 - (RSS/TSS)
    return line_pred_d, R2

def plot_lm(x, y, ax =None, color = 'grey', k = 10, method = 'lm', return_r2 =False ):
    line, R2 = get_line(x,y, k =k, method = method)
    if ax is not None:
        ax.plot(line['x'], line['mean'],color = color)
        ax.fill_between(line['x'], line['mean_ci_lower'], line['mean_ci_upper'], color = color, alpha = .5)
    else:
        plt.plot(line['x'], line['mean'],color = color)
        plt.fill_between(line['x'], line['mean_ci_lower'], line['mean_ci_upper'], color = color, alpha = .5)
    if return_r2:
        return R2


if __name__ == '__main__':
    X = np.random.standard_normal(100)
    Y = X + (np.random.normal(0,10,100) * .1)
    plt.scatter(X,Y)
    ax = plt.gca()
    r2 = plot_lm(X,Y, return_r2 = True, ax = ax)
    ax.text(.01,.90,s = f"R2 = {r2:.2e}",transform = ax.transAxes)
