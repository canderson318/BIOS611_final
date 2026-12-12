"""Stage 3: SVD + feature clustering.

in : out/02.parquet
out: out/03.parquet               (02 columns + PC score columns PC0..PCk)
     out/03_loadings.parquet      (right singular vectors, PCs x features)
     out/03_feature_clusters.csv  (feature -> cluster)
     out/loadings.pdf, dendrogram.pdf, biplot.pdf
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score

import matplotlib as mpl
# mpl.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path("/Users/canderson/Documents/school/BIOS6011/assignments/final")
OUT = ROOT / "out"
sys.path.insert(0, str(ROOT))


def cluster_features(X, method='average', k_range=range(2, 30), how='silhouette'):
    # 1) correlation distance between features (sign-agnostic: 1-|r|)
    C = X.corr().abs().fillna(0).values
    D = 1 - C
    np.fill_diagonal(D, 0)
    D = (D + D.T) / 2                                   # remove float asymmetry
    Z = hierarchy.linkage(squareform(D, checks=False), method=method)
    # 2) pick k
    kmax = min(max(k_range), len(D) - 1)
    ks = [k for k in k_range if 2 <= k <= kmax]
    if how == 'silhouette':
        scores = [silhouette_score(D, hierarchy.fcluster(Z, k, 'maxclust'), metric='precomputed') for k in ks]
        k = ks[int(np.argmax(scores))]
        val = scores
    elif how == 'gap':                                  # biggest jump in merge height
        h = Z[:, 2]
        gaps = np.diff(h)[::-1][:kmax - 1]              # gap before the (j+1)-th last merge
        val = gaps
        k = int(np.argmax(gaps)) + 2
    labels = hierarchy.fcluster(Z, k, 'maxclust')
    return pd.Series(labels, index=X.columns, name='cluster'), Z, k, (ks,val)

def biplot(Vt, names, s=None, pcs=(0, 1), scl=1.0, top=25, figsize=(15, 15), pad=0.15,
            clusters=None, cmap='tab10'):
    top = Vt.shape[1] if top is None else top
    i, j = pcs
    L = Vt[[i, j], :].T * scl
    L = L * (s[[i, j]] / s[[i, j]].max()) if s is not None else L
    names = np.asarray(names)
    # color per feature from its cluster label (aligned by name)
    if clusters is not None:
        lab = clusters.reindex(names).to_numpy()
        uniq = pd.unique(lab[~pd.isna(lab)])
        pal = plt.get_cmap(cmap if len(uniq) <= 10 else 'tab20')
        cmap_d = {c: pal(n % pal.N) for n, c in enumerate(sorted(uniq))}
        colors = [cmap_d.get(c, 'lightgrey') for c in lab]
    else:
        colors = ['C0'] * len(names)
    length = np.hypot(L[:, 0], L[:, 1])
    idx = np.argsort(length)[::-1][:top]
    fig, ax = plt.subplots(figsize=figsize)
    ax.axhline(0, ls='--', c='grey', lw=.8, zorder=0)
    ax.axvline(0, ls='--', c='grey', lw=.8, zorder=0)
    for k in idx:
        x, y = L[k]
        ax.annotate("", xy=(x, y), xytext=(0, 0), zorder=2,
                    arrowprops=dict(arrowstyle='-|>', lw=1.2, alpha=.85, color=colors[k]))
        ax.annotate(names[k], xy=(x, y), xytext=(4 * np.sign(x), 4 * np.sign(y)),
                    textcoords='offset points', fontsize=9, color=colors[k],
                    ha='left' if x >= 0 else 'right', va='bottom' if y >= 0 else 'top',
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=.7), zorder=3)
    if clusters is not None:                        # legend only for clusters actually drawn
        shown = sorted({lab[k] for k in idx if not pd.isna(lab[k])})
        ax.legend(handles=[mpl.lines.Line2D([0], [0], color=cmap_d[c], lw=2, label=f'cluster {c}') for c in shown],
                loc='upper right', fontsize=9, title='feature cluster')
    m = np.abs(L[idx]).max() * (1 + pad)
    ax.set_xlim(-m, m); ax.set_ylim(-m, m)
    ax.set_aspect('equal')
    ax.set_xlabel(f'PC{i}' + (f' ({s[i]**2 / (s**2).sum():.0%})' if s is not None else ''))
    ax.set_ylabel(f'PC{j}' + (f' ({s[j]**2 / (s**2).sum():.0%})' if s is not None else ''))
    fig.tight_layout()
    return fig, ax


# ——— load, standardize ———
df = pd.read_parquet(OUT / "02.parquet")
X = df.select_dtypes("number").copy()                # excludes dow / sleep_observed
X = X.sub(X.mean(axis=0), axis=1).div(X.std(axis=0), axis=1)
mask = X.var().notna() & X.var().gt(1e-16)
print((~mask).sum(), "variables with deficient variance")
X = X.loc[:, mask.values]

# ——— SVD ———
U, s, Vt = svds(X.values, k=min(X.shape) - 1)
ord = np.argsort(s)[::-1]
s, U, Vt = s[ord], U[:, ord], Vt[ord, :]
prop_var = np.cumsum(s**2) / (s**2).sum()
k_comp = np.argmin(np.abs(prop_var - 0.8))
U, s, Vt = U[:, :k_comp], s[:k_comp], Vt[:k_comp, :]

PCs = pd.DataFrame(U * s, X.index, [f"PC{i}" for i in range(k_comp)])

# ——— cluster features on right singular vectors ———
L = pd.DataFrame(Vt, ["PC" + str(i) for i in range(Vt.shape[0])], X.columns)

g = sns.clustermap(L, center=0, cmap="RdBu_r", figsize=(20, 10), xticklabels=1)
g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(), ha="right", rotation=60, fontsize=10)
g.fig.savefig(OUT / "loadings.pdf")

feature_clusters, Z, k, (ks, value) = cluster_features(L, how="silhouette")

plt.figure(figsize=(10, 7))
hierarchy.dendrogram(Z)
plt.title("Dendrogram")
plt.xlabel("Sample Index")
plt.ylabel("Distance")
plt.savefig(OUT / "dendrogram.pdf", bbox_inches="tight")

fig, ax = biplot(L.values, X.columns, s=s, top=100, pcs=(0, 1), clusters=feature_clusters)
fig.savefig(OUT / "biplot.pdf", bbox_inches="tight")

# ——— write ———
feature_clusters.sort_values().to_csv(OUT / "03_feature_clusters.csv")
L.to_parquet(OUT / "03_loadings.parquet")
out = df.join(PCs)
out.to_parquet(OUT / "03.parquet")
print(f"wrote {OUT / '03.parquet'}  shape={out.shape}  k_comp={k_comp}  n_feature_clusters={k}")
