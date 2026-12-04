"""
Fig. 4a under the new ECLARE regime, and a cell-type shortcut check for Fig. 4c.

1. Fig. 4a panels (ForceAtlas2 on the PAGA-initialised kNN graph, as published: PCA, 15-NN, Leiden 1, PAGA, draw_graph
   init_pos='paga'; DPT rooted at the 2nd-trimester centroid) for the new-regime students (dev_velmeshev.py arms N, N1 =
   eclare_cortex_velmeshev_dvnew0, seeds 0 and 1), on the 6,643 published nuclei, next to the published layout (stored
   X_draw_graph_fa). Colours as stored in the published AnnData.
2. Shortcut check: could an embedding score well in Fig. 4c just by separating cell types, given that sub cell types are
   age-stratified? For each embedding: Spearman of DPT with ordinal pseudotime and with age range (overall, and within each
   sub cell type, n-weighted mean over types with >= 30 nuclei); and a cell-type-only "oracle" that gives every nucleus the mean
   ordinal pseudotime / age rank of its sub cell type (the best an embedding could do from cell identity alone).

  python fig4a_new_regime.py  -> $OUTPATH/downstream/dev_velmeshev/fig4a/{fig4a_<arm>.png, fig4a_<arm>.h5ad, shortcut.csv}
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
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env
from dev_velmeshev import published_nuclei, trajectory, AGE_RANGES, OBS_KEEP

PANELS = [('modality', 'modality'), ('Lineage', 'lineage'), ('sub_cell_type', 'cell type'),
          ('dpt_pseudotime', 'DPT pseudotime'), ('ordinal_pseudotime', 'ordinal pseudotime'), ('Age_Range', 'age range')]


def plot_panels(ad, path, title, root=None):
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0); idx = rng.permutation(ad.n_obs)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (key, label) in zip(axes.ravel(), PANELS):
        sc.pl.draw_graph(ad[idx], color=key, ax=ax, show=False, title=label, frameon=True, size=12,
                         cmap='Spectral_r' if key.endswith('pseudotime') else None, legend_fontsize=7)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel('FA1'); ax.set_ylabel('FA2')
        if root is not None and key in ('dpt_pseudotime', 'ordinal_pseudotime', 'Age_Range'):
            xy = ad.obsm['X_draw_graph_fa'][root]
            ax.scatter(*xy, s=160, marker='*', c='black', edgecolors='white', linewidths=1.2, zorder=10)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=200, facecolor='white'); plt.close(fig)


def shortcut_rows(name, obs, dpt):
    d = obs.join(dpt.rename('dpt'), how='inner').dropna(subset=['dpt'])
    d['age_rank'] = pd.Categorical(d['Age_Range'].astype(str), categories=AGE_RANGES, ordered=True).codes
    d = d[d['age_rank'] >= 0]
    row = dict(embedding=name, n=len(d))
    for ref in ['ordinal_pseudotime', 'age_rank']:
        row[f'rho_{ref}'] = spearmanr(d['dpt'], d[ref])[0]
        w, r = [], []
        for _, g in d.groupby('sub_cell_type', observed=True):
            if len(g) >= 30 and g[ref].nunique() > 1:
                w.append(len(g)); r.append(spearmanr(g['dpt'], g[ref])[0])
        row[f'rho_{ref}_within_celltype'] = float(np.average(r, weights=w))
        for grp in ['Lineage']:
            w, r = [], []
            for _, g in d.groupby(grp, observed=True):
                w.append(len(g)); r.append(spearmanr(g['dpt'], g[ref])[0])
            row[f'rho_{ref}_within_lineage'] = float(np.average(r, weights=w))
    return row, d


def main():
    _, outpath, _ = setup_env()
    base = os.path.join(outpath, 'downstream', 'dev_velmeshev'); out = os.path.join(base, 'fig4a'); os.makedirs(out, exist_ok=True)
    ref = published_nuclei()
    colours = {k: v for k, v in ref.uns.items() if k.endswith('_colors')}

    ## published layout as stored
    pub = anndata.AnnData(X=np.zeros((ref.n_obs, 1), np.float32), obs=ref.obs[OBS_KEEP + ['dpt_pseudotime']].copy())
    pub.obsm['X_draw_graph_fa'] = ref.obsm['X_draw_graph_fa']; pub.uns.update(colours)
    pub.uns['draw_graph'] = ref.uns['draw_graph']
    plot_panels(pub, os.path.join(out, 'fig4a_published.png'), 'Published ECLARE (eclare_cortex_velmeshev_04164533, stored layout)')

    for arm, label in [('N', 'New regime, seed 0 (eclare_cortex_velmeshev_dvnew0)'), ('N1', 'New regime, seed 1')]:
        X = np.load(os.path.join(base, f'{arm}_latents.npy'))
        assert X.shape[0] == ref.n_obs
        ad = anndata.AnnData(X=X.astype(np.float32), obs=ref.obs[OBS_KEEP].copy())
        ad = trajectory(ad, seed=0)
        sc.pl.paga(ad, show=False)  # sets uns['paga']['pos'], as sc.pl.paga does in the published paga_analysis
        sc.tl.draw_graph(ad, init_pos='paga', random_state=0)
        ad.uns.update(colours)
        stored = pd.read_csv(os.path.join(base, f'{arm}_dpt.csv.gz'), index_col=0)['dpt_pseudotime']
        print(arm, 'DPT agreement with dev_velmeshev run (Spearman):', round(spearmanr(stored.loc[ad.obs_names], ad.obs['dpt_pseudotime'])[0], 4), flush=True)
        plot_panels(ad, os.path.join(out, f'fig4a_{arm}.png'), label)
        ad.write_h5ad(os.path.join(out, f'fig4a_{arm}.h5ad'))

    ## shortcut check
    obs = ref.obs[['sub_cell_type', 'Lineage', 'Age_Range', 'ordinal_pseudotime']].copy()
    obs['sub_cell_type'] = obs['sub_cell_type'].astype(str)
    rows = []
    for name, f in [('ECLARE published (all nuclei)', 'P_dpt.csv.gz'), ('ECLARE published (shared)', 'published_ECLARE_stored_shared_dpt.csv.gz'),
                    ('scJoint (shared)', 'scJoint_stored_shared_dpt.csv.gz'), ('GLUE (shared)', 'glue_stored_shared_dpt.csv.gz'),
                    ('ECLARE new regime s0', 'N_dpt.csv.gz'), ('ECLARE new regime s1', 'N1_dpt.csv.gz'),
                    ('ECLARE published-regime retrain s0', 'R_dpt.csv.gz')]:
        p = os.path.join(base, f)
        if os.path.exists(p):
            r, d = shortcut_rows(name, obs, pd.read_csv(p, index_col=0)['dpt_pseudotime'])
            rows.append(r)
    ## cell-type-only oracle (on all published nuclei)
    d = obs.copy(); d['age_rank'] = pd.Categorical(d['Age_Range'].astype(str), categories=AGE_RANGES, ordered=True).codes
    for ref_col in ['ordinal_pseudotime', 'age_rank']:
        for grp in ['sub_cell_type', 'Lineage']:
            m = d.groupby(grp)[ref_col].transform('mean')
            rows.append(dict(embedding=f'oracle: {grp} mean of {ref_col}', n=len(d), **{f'rho_{ref_col}': spearmanr(m, d[ref_col])[0]}))
    from sklearn.metrics import normalized_mutual_info_score as nmi
    print('NMI(sub_cell_type, Age_Range) =', round(nmi(d['sub_cell_type'], d['Age_Range'].astype(str)), 3))
    res = pd.DataFrame(rows); res.to_csv(os.path.join(out, 'shortcut.csv'), index=False)
    pd.set_option('display.width', 250); print(res.round(3).to_string())


if __name__ == '__main__':
    main()
