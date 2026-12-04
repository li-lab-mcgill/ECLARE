"""
Fig. 4a/4d layout search for the new-regime ECLARE students (display only: the Fig. 4c metrics are computed separately with a
fixed rule, fig4_sensitivity.py). ForceAtlas2 initialised from PAGA, as published, over a grid of graph settings:
  representation  'pca'  (PCA of the latents, Euclidean; published)  or 'cos' (latents, cosine distance)
  n_neighbors     15 (published), 30, 50, 100
For each layout: VIP compactness = median pairwise 2-D distance among VIP nuclei / median pairwise distance among IN nuclei
(lower = VIP aggregated); IN compactness = median distance of IN nuclei to their 15th IN neighbour in 2-D / same for ExN
(near 1 = IN as dense as ExN; >> 1 = stringy IN branch). Contact sheet per arm: lineage and VIP nuclei for every setting.

  python fig4a_layout_sweep.py -> $OUTPATH/downstream/dev_velmeshev/fig4a/layouts/{layouts_<arm>.npz, sweep.csv, sheet_<arm>.png}
"""
import os
import sys
import warnings

os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['MKL_THREADING_LAYER'] = 'GNU'
os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import anndata
import scanpy as sc
from scipy.spatial.distance import pdist
from sklearn.neighbors import NearestNeighbors

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env
from dev_velmeshev import published_nuclei, OBS_KEEP

GRID = [(rep, k) for rep in ['pca', 'cos'] for k in [15, 30, 50, 100]]


def layout(X, obs, rep, k, seed=0):
    ad = anndata.AnnData(X=np.asarray(X, np.float32), obs=obs[OBS_KEEP].copy())
    sc.pp.pca(ad, n_comps=min(50, ad.n_vars - 1), random_state=seed)
    if rep == 'pca':
        sc.pp.neighbors(ad, n_neighbors=k, random_state=seed)
    else:
        sc.pp.neighbors(ad, n_neighbors=k, use_rep='X', metric='cosine', random_state=seed)
    sc.tl.leiden(ad, resolution=1, random_state=seed)
    sc.tl.paga(ad, groups='leiden')
    sc.pl.paga(ad, show=False)
    sc.tl.draw_graph(ad, init_pos='paga', random_state=seed)
    return ad.obsm['X_draw_graph_fa']


def scores(Y, obs, rng):
    lin = obs['Lineage'].astype(str).values; vip = (obs['sub_cell_type'].astype(str) == 'VIP').values
    inn = np.where(lin == 'IN')[0]; exn = np.where(lin == 'ExNeu')[0]
    sub = rng.choice(inn, min(1500, len(inn)), replace=False)
    vip_c = np.median(pdist(Y[vip])) / np.median(pdist(Y[sub]))
    def k15(idx):
        d, _ = NearestNeighbors(n_neighbors=16).fit(Y[idx]).kneighbors(Y[idx]); return np.median(d[:, 15])
    return dict(vip_compactness=float(vip_c), in_vs_exn_spread=float(k15(inn) / k15(exn)), n_vip=int(vip.sum()))


def main():
    import matplotlib.pyplot as plt
    _, outpath, _ = setup_env()
    base = os.path.join(outpath, 'downstream', 'dev_velmeshev'); out = os.path.join(base, 'fig4a', 'layouts'); os.makedirs(out, exist_ok=True)
    ref = published_nuclei(); obs = ref.obs
    rng = np.random.default_rng(0)
    rows = []
    pub = ref.obsm['X_draw_graph_fa']; rows.append(dict(arm='published', rep='pca', k=15, **scores(pub, obs, rng)))
    lin = obs['Lineage'].astype(str).values; vip = (obs['sub_cell_type'].astype(str) == 'VIP').values
    for arm in ['N', 'N1']:
        X = np.load(os.path.join(base, f'{arm}_latents.npy'))
        Ys = {}
        for rep, k in GRID:
            Y = layout(X, obs, rep, k); Ys[f'{rep}_k{k}'] = Y
            rows.append(dict(arm=arm, rep=rep, k=k, **scores(Y, obs, rng)))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(out, 'sweep.csv'), index=False)
        np.savez(os.path.join(out, f'layouts_{arm}.npz'), **Ys)
        fig, axes = plt.subplots(len(GRID) // 2, 4, figsize=(16, 4 * len(GRID) // 2))
        for i, (key, Y) in enumerate(Ys.items()):
            a1, a2 = axes.ravel()[2 * i], axes.ravel()[2 * i + 1]
            for l, c in [('ExNeu', '#7b2d8b'), ('IN', '#f0a020')]:
                m = lin == l; a1.scatter(Y[m, 0], Y[m, 1], s=1, c=c, label=l, rasterized=True)
            a2.scatter(Y[:, 0], Y[:, 1], s=1, c='#d0d0d0', rasterized=True); a2.scatter(Y[vip, 0], Y[vip, 1], s=3, c='#b2182b', rasterized=True)
            r = [x for x in rows if x['arm'] == arm and f"{x['rep']}_k{x['k']}" == key][0]
            a1.set_title(f'{arm} {key}: lineage', fontsize=9); a2.set_title(f'VIP (compact {r["vip_compactness"]:.2f}; IN/ExN spread {r["in_vs_exn_spread"]:.2f})', fontsize=9)
            for a in (a1, a2):
                a.set_xticks([]); a.set_yticks([])
        fig.tight_layout(); fig.savefig(os.path.join(out, f'sheet_{arm}.png'), dpi=110, facecolor='white'); plt.close(fig)
    print(pd.DataFrame(rows).round(3).to_string())


if __name__ == '__main__':
    main()
