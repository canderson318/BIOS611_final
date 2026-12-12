import numpy as np
import scipy as sp

d = np.random.normal(size = 100)
KDE = sp.stats.gaussian_kde(d)
min,max = d.min(), d.max()
buff = max-min * .1
x = np.linspace(min - buff, max+buff, num = 500)

y = KDE(x)

med = np.median(d)

xmed = x[np.abs(x-med).argmin()]
ymed = np.interp(xmed, x,y)

import matplotlib.pyplot as plt

plt.plot(x,y)
plt.plot([xmed,0],[xmed,ymed], )
