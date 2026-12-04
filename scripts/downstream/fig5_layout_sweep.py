"""
Fig. 5b display-recipe sweep for candidate embeddings (2026-11-14). The Fig. 5 statistics use the published recipe (dev_mdd.build_graph);
this sweep only changes the display (graph used for Leiden / PAGA / UMAP), to see how close a non-collapsed embedding can look to the
published Fig. 5b. Recipes (name: n_pcs, n_neighbors, UMAP init):
  pub     66%-variance rule, 200, spectral   (published)
  pc8     8 PCs (as the published graph), 200, spectral
  pc15    15 PCs, 200, spectral
  nn50    66% rule, 50, spectral
  paga    66% rule, 200, PAGA-initialised UMAP
  pc8paga 8 PCs, 200, PAGA-initialised UMAP
  pc20, pc30            20 / 30 PCs (2026-11-28; for dropout-off embeddings)
  pc8w, pc15w, pc30w    8 / 15 / 30 whitened PCs (each scaled to unit variance)
Scores per layout: layout_rho (UMAP centroid distances of the published Leiden clusters, by dataset, vs the published UMAP), paga_rho, Leiden
ARI vs published, plus a Fig. 5b-style panel.
  python fig5_layout_sweep.py --arms dmp3c0_mc ... [--workers 6] -> $OUTPATH/downstream/dev_mdd/collapse/layouts/{<arm>__<recipe>.png, sweep.csv}
"""
import os
import sys
import json
import argparse
import warnings

os.environ['OPENBLAS_NUM_THREADS'] = '2'; os.environ['OMP_NUM_THREADS'] = '2'; os.environ['MKL_NUM_THREADS'] = '2'
os.environ['MKL_THREADING_LAYER'] = 'GNU'; os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import anndata
import scanpy as sc
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig5_candidates as fc
from dev_mdd import load_reference

RECIPES = {'pub': (None, 200, 'spectral'), 'pc8': (8, 200, 'spectral'), 'pc15': (15, 200, 'spectral'), 'nn50': (None, 50, 'spectral'),
           'paga': (None, 200, 'paga'), 'pc8paga': (8, 200, 'paga'),
           ## 2026-11-28, for dropout-off (eval-mode) embeddings, whose variance sits in 2-5 PCs: more PCs; 'w' = whitened PCs (each PC scaled
           ## to unit variance, so minor directions count as much as the first, roughly what dropout noise does to the published embedding)
           'pc20': (20, 200, 'spectral'), 'pc30': (30, 200, 'spectral'), 'pc8w': (8, 200, 'spectral'), 'pc15w': (15, 200, 'spectral'),
           'pc30w': (30, 200, 'spectral')}
OUT = os.path.join(fc.OUT, 'layouts')


def run(item):
    arm, rec = item
    js = os.path.join(OUT, f'{arm}__{rec}.json')
    if os.path.exists(js):
        return json.load(open(js))
    n_pcs, nn, init = RECIPES[rec]
    X = np.load(os.path.join(fc.ARMS_DIR, f'{arm}.npy'))
    R = fc.R
    ad = anndata.AnnData(X=X, obs=R.obs[['ClustersMapped', 'modality', 'source_or_target']].copy()); ad.obs_names = np.arange(ad.n_obs).astype(str)
    sc.pp.pca(ad, n_comps=30, random_state=0)
    if n_pcs is None:
        n_pcs = int(np.abs(ad.uns['pca']['variance_ratio'].cumsum() - 0.66).argmin())
    if rec.endswith('w'):
        ad.obsm['X_pca'] = ad.obsm['X_pca'] / ad.obsm['X_pca'].std(0, keepdims=True)
    sc.pp.neighbors(ad, n_neighbors=nn, n_pcs=max(n_pcs, 2), use_rep='X_pca', method='umap', random_state=0)
    sc.tl.leiden(ad, resolution=0.6, random_state=0)
    if init == 'paga':
        sc.tl.paga(ad, groups='leiden'); sc.pl.paga(ad, plot=False, random_state=0)
        sc.tl.umap(ad, init_pos='paga', random_state=0)
    else:
        sc.tl.umap(ad, random_state=0)
    lei = ad.obs.leiden.astype(str).values; tgt = ~R.src
    imp = fc.label_transfer(ad.obsp['distances'], R.src, R.lab)
    _, Cd = fc.centroid_dist(ad.obsm['X_umap'], R.groups)
    keys, Pc = fc.paga_conn(ad[tgt], R.leiden[tgt]); iu = np.triu_indices(len(keys), 1)
    U = ad.obsm['X_umap']; A, B = R.umap - R.umap.mean(0), U - U.mean(0)
    u, s, vt = np.linalg.svd(B.T @ A); Ua = (s.sum() / (B ** 2).sum()) * B @ (u @ vt) + R.umap.mean(0)
    res = dict(arm=arm, recipe=rec, n_pcs=n_pcs, n_neighbors=nn, init=init, n_leiden=int(len(set(lei))),
               layout_rho=float(spearmanr(Cd, R.cent).correlation), paga_rho=float(spearmanr(Pc[iu], R.paga[iu]).correlation),
               leiden_ari=float(adjusted_rand_score(R.leiden, lei)),
               label_agree=float((imp[tgt & pd.notna(R.imputed)] == R.imputed[tgt & pd.notna(R.imputed)]).mean()))
    t = np.where(tgt)[0]; own = fc.paga_conn(ad[t], lei[t])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    fc.panel(axes, Ua, lei, imp, R, tgt, own)
    fig.suptitle(f'{arm}, recipe {rec} ({n_pcs} PCs, {nn}-NN, UMAP init {init}): layout rho {res["layout_rho"]:.2f}, PAGA rho '
                 f'{res["paga_rho"]:.2f}, Leiden ARI {res["leiden_ari"]:.2f}', fontsize=8, x=0.01, ha='left')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f'{arm}__{rec}.png'), dpi=150); plt.close(fig)
    json.dump(res, open(js, 'w'), indent=1)
    print(res, flush=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arms', nargs='+', required=True)
    p.add_argument('--recipes', nargs='+', default=list(RECIPES))
    p.add_argument('--workers', type=int, default=6)
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    fc.R = fc.Reference(load_reference())
    import multiprocessing as mp
    with mp.get_context('fork').Pool(a.workers) as pool:
        pool.map(run, [(arm, r) for arm in a.arms for r in a.recipes], chunksize=1)
    rows = [json.load(open(os.path.join(OUT, f))) for f in sorted(os.listdir(OUT)) if f.endswith('.json')]
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, 'sweep.csv'), index=False)
    print(df.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
