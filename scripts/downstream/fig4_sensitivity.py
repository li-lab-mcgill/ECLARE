"""
Fig. 4 trajectory sensitivity: DPT root rule and kNN graph density, applied identically to every embedding.

Root rules (both use only the embedding and the age-range labels, as the published rule does):
  centroid  published: the nucleus closest (PCA space) to the centroid of the 2nd-trimester nuclei
  tip       the early extreme: among 2nd-trimester nuclei, the 1% farthest (PCA space) from the centroid of the adult nuclei;
            root = the one closest to their mean (robust to a single outlier)
Graph density: n_neighbors in {15 (published), 30, 50} for the kNN graph behind Leiden, PAGA, the diffusion map, DPT and the
ForceAtlas2 layout.
Embeddings: published ECLARE (stored), scJoint and GLUE (stored; nuclei shared with ECLARE), ECLARE new regime (seeds 0, 1),
ECLARE published-regime retrain (seed 0); ECLARE arms also on the shared nuclei.
Metrics (dev_velmeshev.metrics): Spearman of DPT with ordinal pseudotime and age range (bootstrap CI), iLISI (modality), cLISI
(lineage), NMI / ARI of Leiden (resolution 0.25, on the same graph) with sub cell type and age range; plus within-cell-type
Spearman (fig4a_new_regime.shortcut_rows).

  python fig4_sensitivity.py  -> $OUTPATH/downstream/dev_velmeshev/fig4a/{sensitivity.csv, fig4a_<arm>_k<k>_<root>.png}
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env
from dev_velmeshev import published_nuclei, metrics, OBS_KEEP
from fig4a_new_regime import plot_panels, shortcut_rows

KS = [15, 30, 50]
ROOTS = ['centroid', 'tip']


def _tip(X, idx, adult_c):
    d = np.linalg.norm(X[idx] - adult_c, axis=1)
    top = idx[d >= np.quantile(d, 0.99)]
    return int(top[np.argmin(np.linalg.norm(X[top] - X[top].mean(0), axis=1))])


def pick_root(ad, rule):
    """DPT root. centroid / tip: age labels only (see module docstring). Branch-point rules (age + lineage labels; 2026-11-15):
      junction  among 2nd-trimester nuclei, the one whose 30 nearest neighbours (PCA space) mix IN and ExNeu most evenly
                (max of min(IN share, ExNeu share)); ties -> farthest from the adult centroid
      midpoint  middle node of the shortest kNN-graph path (ad.obsp['distances']) between the early IN tip and the early ExNeu tip
                (tip rule applied within each lineage's 2nd-trimester nuclei)"""
    X = ad.obsm['X_pca']; age = ad.obs['Age_Range'].astype(str).values
    early = np.where(age == '2nd trimester')[0]
    if rule == 'centroid':
        return int(early[np.argmin(np.linalg.norm(X[early] - X[early].mean(0), axis=1))])
    adult_c = X[age == 'Adult'].mean(0)
    if rule == 'tip':
        return _tip(X, early, adult_c)
    lin = ad.obs['Lineage'].astype(str).values
    if rule == 'junction':
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=31).fit(X).kneighbors(X[early], return_distance=False)[:, 1:]
        f = (lin[nn] == 'IN').mean(1); mix = np.minimum(f, 1 - f)
        cand = early[mix >= mix.max() - 1e-9]
        return int(cand[np.argmax(np.linalg.norm(X[cand] - adult_c, axis=1))])
    if rule == 'midpoint':
        from scipy.sparse.csgraph import dijkstra
        t_in = _tip(X, early[lin[early] == 'IN'], adult_c); t_ex = _tip(X, early[lin[early] == 'ExNeu'], adult_c)
        D = ad.obsp['distances']; D = D.maximum(D.T)
        dist, pred = dijkstra(D, directed=False, indices=t_in, return_predecessors=True)
        if not np.isfinite(dist[t_ex]):
            return _tip(X, early, adult_c)  # disconnected graph: fall back to the tip rule
        path = [t_ex]
        while path[-1] != t_in:
            path.append(int(pred[path[-1]]))
        return int(path[::-1][len(path) // 2])
    raise ValueError(rule)


def trajectory_variant(X, obs, k, rule, seed=0, layout=False):
    ad = anndata.AnnData(X=np.asarray(X, np.float32), obs=obs[OBS_KEEP].copy())
    np.random.seed(seed)
    sc.pp.pca(ad, n_comps=min(50, ad.n_vars - 1), random_state=seed)
    sc.pp.neighbors(ad, n_neighbors=k, random_state=seed)
    sc.tl.leiden(ad, resolution=1, random_state=seed)
    sc.tl.paga(ad, groups='leiden')
    ad.uns['iroot'] = pick_root(ad, rule)
    sc.tl.diffmap(ad, n_comps=15)
    sc.tl.dpt(ad)
    if layout:
        sc.pl.paga(ad, show=False)
        sc.tl.draw_graph(ad, init_pos='paga', random_state=seed)
    return ad


def main():
    _, outpath, _ = setup_env()
    base = os.path.join(outpath, 'downstream', 'dev_velmeshev'); out = os.path.join(base, 'fig4a')
    ref = published_nuclei(); colours = {k: v for k, v in ref.uns.items() if k.endswith('_colors')}
    stored = {}
    for b in ['scJoint', 'glue']:
        stored[b] = anndata.read_h5ad(os.path.join(outpath, 'dev_post_hoc_results', f'{b}_adata.h5ad'))
    shared = ref.obs_names.intersection(stored['scJoint'].obs_names).intersection(stored['glue'].obs_names)
    emb = {'ECLARE published': (ref.X, ref.obs), 'ECLARE published (shared)': (ref[shared].X, ref[shared].obs)}
    for b, name in [('scJoint', 'scJoint (shared)'), ('glue', 'GLUE (shared)')]:
        s = stored[b][shared]; o = s.obs.copy(); o['ordinal_pseudotime'] = ref.obs.loc[shared, 'ordinal_pseudotime'].values
        emb[name] = (s.X, o)
    for arm, name in [('N', 'ECLARE new regime s0'), ('N1', 'ECLARE new regime s1'), ('R', 'ECLARE published-regime retrain s0')]:
        X = np.load(os.path.join(base, f'{arm}_latents.npy')); emb[name] = (X, ref.obs)
        if arm in ('N', 'N1'):
            emb[name + ' (shared)'] = (X[ref.obs_names.isin(shared)], ref.obs.loc[ref.obs_names.isin(shared)])
    sc_obs = ref.obs[['sub_cell_type', 'Lineage', 'Age_Range', 'ordinal_pseudotime']].copy(); sc_obs['sub_cell_type'] = sc_obs['sub_cell_type'].astype(str)
    rows = []
    for name, (X, obs) in emb.items():
        for k in KS:
            for rule in ROOTS:
                arm = {'ECLARE new regime s0': 'N', 'ECLARE new regime s1': 'N1', 'ECLARE published': 'P'}.get(name)
                ad = trajectory_variant(X, obs, k, rule, layout=arm is not None)
                m = metrics(ad, n_boot=100)
                w, _ = shortcut_rows(name, sc_obs, ad.obs['dpt_pseudotime'])
                rows.append(dict(embedding=name, n_neighbors=k, root=rule, **m,
                                 within_celltype_ordinal=w['rho_ordinal_pseudotime_within_celltype'],
                                 within_celltype_age=w['rho_age_rank_within_celltype'],
                                 root_ordinal_pt=float(ad.obs['ordinal_pseudotime'].iloc[ad.uns['iroot']]),
                                 dpt_frac_above_0_8=float((ad.obs['dpt_pseudotime'] > 0.8).mean())))
                print(name, k, rule, f"ord {m['spearman_ordinal']:.3f} age {m['spearman_age']:.3f} ari_ct {m['ari_sub_cell_type']:.3f}", flush=True)
                if arm is not None:
                    ad.uns.update(colours)
                    ad.obs['root'] = pd.Categorical(np.where(np.arange(ad.n_obs) == ad.uns['iroot'], 'root', np.nan))
                    plot_panels(ad, os.path.join(out, f'fig4a_{arm}_k{k}_{rule}.png'), f'{name}; {k}-NN graph; DPT root = {rule}', root=ad.uns['iroot'])
                pd.DataFrame(rows).to_csv(os.path.join(out, 'sensitivity.csv'), index=False)
    res = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    res = res.drop(columns=[c for c in res if c.endswith('_ci')])
    print(res[['embedding', 'n_neighbors', 'root', 'spearman_ordinal', 'spearman_age', 'within_celltype_ordinal', 'within_celltype_age',
               'ilisi_modality', 'clisi_lineage', 'nmi_sub_cell_type', 'ari_sub_cell_type', 'nmi_Age_Range', 'ari_Age_Range']].round(3).to_string())


if __name__ == '__main__':
    main()
