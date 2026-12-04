"""
Fig. 4 panels for the consensus-OT ECLARE students (display; metrics in fig4_consensus.py):
  4a  final display recipe of the new-regime candidate (REVISION_FINDINGS addendum, 2026-11-12): PCA of the latents, 100-NN graph,
      Leiden (resolution 1), PAGA, ForceAtlas2 initialised from PAGA with unweighted edges (500 iterations); DPT on the same graph,
      rooted at the 2nd-trimester tip (fig4_sensitivity.pick_root 'tip'); panels as fig4a_new_regime.PANELS
  4d  SCENIC+ eRegulon cell scores (DLX5, POU2F1; fig4d_velmeshev_eregulons.py) and VIP nuclei on the same layout
  4c  bar chart: DPT vs ordinal pseudotime / age range (overall, within cell type), 15-NN graph, tip root, applied identically to every
      embedding; ECLARE arms as mean over seeds with the seeds as points; published-root values as open markers
Representative seed per rule = the seed with the median tip-root Spearman (not the best one).

  python fig4_panels.py -> $OUTPATH/downstream/dev_velmeshev/consensus/{fig4a_<arm>.png, fig4d_<arm>.png, fig4c.png}
"""
import os
import sys
import warnings

os.environ['OPENBLAS_NUM_THREADS'] = '2'; os.environ['OMP_NUM_THREADS'] = '2'; os.environ['MKL_NUM_THREADS'] = '2'
os.environ['MKL_THREADING_LAYER'] = 'GNU'; os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import anndata
import scanpy as sc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env
from dev_velmeshev import published_nuclei, OBS_KEEP
from fig4a_new_regime import plot_panels
from fig4_sensitivity import pick_root
from scanpy.tools._utils import get_init_pos_from_paga
from fa2_modified import ForceAtlas2
import matplotlib.pyplot as plt

RULES = {'argmax (current code)': ['N', 'N1', 'N2'], 'consensus OT': ['C0', 'C1', 'C2'], 'consensus OT, LOSO weights': ['L0', 'L1', 'L2']}
RULES_DROPCLEAN = {'consensus OT, dropout + clean MMD': ['K'], 'consensus OT, LOSO weights, dropout + clean MMD': ['KL']}  # 1 seed each
BG = '#fcfcfb'


def final_layout(X, obs, k=100, seed=0):
    ad = anndata.AnnData(X=np.asarray(X, np.float32), obs=obs[OBS_KEEP].copy())
    sc.pp.pca(ad, n_comps=50, random_state=seed); sc.pp.neighbors(ad, n_neighbors=k, random_state=seed)
    sc.tl.leiden(ad, resolution=1, random_state=seed); sc.tl.paga(ad, groups='leiden'); sc.pl.paga(ad, show=False)
    adj = ad.obsp['connectivities']
    init = get_init_pos_from_paga(ad, adj, random_state=seed)
    fa = ForceAtlas2(outboundAttractionDistribution=False, linLogMode=False, adjustSizes=False, jitterTolerance=1.0, barnesHutOptimize=True,
                     barnesHutTheta=1.2, multiThreaded=False, verbose=False, scalingRatio=2.0, strongGravityMode=False, gravity=1.0,
                     edgeWeightInfluence=0.0)
    ad.obsm['X_draw_graph_fa'] = np.array(fa.forceatlas2(adj, pos=init.copy(), iterations=500))
    ad.uns['draw_graph'] = {'params': {'layout': 'fa', 'random_state': seed}}
    ad.uns['iroot'] = pick_root(ad, 'tip')
    sc.tl.diffmap(ad, n_comps=15); sc.tl.dpt(ad)
    return ad


def fig4d(ad, er, path, title):
    Y = ad.obsm['X_draw_graph_fa']; obs = ad.obs
    vip = (obs['sub_cell_type'].astype(str) == 'VIP').values
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), facecolor=BG)
    axes[0].scatter(Y[:, 0], Y[:, 1], s=2, c='#d0d0d0', rasterized=True); axes[0].scatter(Y[vip, 0], Y[vip, 1], s=4, c='#b2182b', rasterized=True)
    axes[0].set_title('VIP nuclei', fontsize=10, loc='left')
    for ax, tf in zip(axes[1:], ['DLX5', 'POU2F1']):
        v = er[tf].reindex(obs.index).values; ok = np.isfinite(v); o = np.argsort(v[ok])
        ax.scatter(Y[~ok, 0], Y[~ok, 1], s=2, c='#eeeeee', rasterized=True)
        s = ax.scatter(Y[ok][o, 0], Y[ok][o, 1], s=3, c=v[ok][o], cmap='plasma', vmin=-0.75, vmax=3.1, rasterized=True)
        ax.set_title(f'{tf} eRegulon score', fontsize=10, loc='left'); fig.colorbar(s, ax=ax, fraction=0.04)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor(BG)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11); fig.tight_layout(); fig.savefig(path, dpi=180, facecolor=BG); plt.close(fig)


def fig4c(m, path, root='tip', extra=None):
    """root: DPT root rule of the bars (fig4_sensitivity.pick_root); extra: further {label: arms} groups."""
    tip = m[(m.n_neighbors == 15) & (m.root == root)]; cen = m[(m.n_neighbors == 15) & (m.root == 'centroid')]
    groups = [('published ECLARE', ['P']), ('scJoint', ['scJoint']), ('GLUE', ['glue'])] + [(r, a) for r, a in RULES.items()] + list((extra or {}).items())
    metrics = [('spearman_ordinal', 'DPT vs ordinal pseudotime'), ('spearman_age', 'DPT vs age range'),
               ('within_celltype_ordinal', 'within cell type: vs ordinal'), ('within_celltype_age', 'within cell type: vs age')]
    cols = ['#0b0b0b', '#898781', '#c3c2bd', '#eb6834', '#2a78d6', '#1baf7a', '#7fb1ea', '#0b7a52']
    fig, axes = plt.subplots(1, len(metrics), figsize=(0.55 * len(groups) * len(metrics) + 1.5, 4.8), facecolor=BG, sharey=True)
    rng = np.random.default_rng(0)
    for ax, (key, label) in zip(axes, metrics):
        for i, ((name, arms), c) in enumerate(zip(groups, cols)):
            v = tip[tip.arm.isin(arms)][key].values; vc = cen[cen.arm.isin(arms)][key].values
            ax.bar(i, v.mean(), color=c, width=0.7, alpha=0.85)
            if len(v) > 1:
                ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=14, color='#0b0b0b', zorder=3)
            ax.scatter([i] * len(vc), vc, s=26, facecolors='none', edgecolors='#d03b3d', zorder=4)
        ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0].replace(' (current code)', '\n(current)').replace(', LOSO weights', '\n+ LOSO')
                                                              .replace('consensus OT', 'consensus').replace(', dropout + clean MMD', '\n+ dropout/clean MMD') for g in groups], rotation=60, ha='right', fontsize=7.5)
        ax.set_title(label, fontsize=9.5, loc='left'); ax.axhline(0, color='#898781', lw=0.8)
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
        ax.set_facecolor(BG)
    axes[0].set_ylabel('Spearman correlation')
    from matplotlib.lines import Line2D
    axes[-1].legend(handles=[Line2D([], [], marker='o', ls='', color='#0b0b0b', label='seed (bar = mean)'),
                             Line2D([], [], marker='o', ls='', mfc='none', mec='#d03b3d', label='published root rule (centroid)')],
                    fontsize=8, frameon=False, loc='upper right')
    rname = {'tip': '2nd-trimester tip', 'junction': 'IN/ExNeu branch point', 'midpoint': 'IN/ExNeu graph midpoint'}.get(root, root)
    fig.suptitle(f'Fig. 4c: DPT (15-NN graph, root = {rname}, same rule for every embedding); scJoint / GLUE on shared nuclei; dropout/clean-MMD students: 1 seed',
                 x=0.01, ha='left', fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=180, facecolor=BG); plt.close(fig)


def main():
    _, outpath, _ = setup_env()
    base = os.path.join(outpath, 'downstream', 'dev_velmeshev'); out = os.path.join(base, 'consensus'); os.makedirs(out, exist_ok=True)
    m = pd.read_csv(os.path.join(out, 'metrics.csv'))
    fig4c(m, os.path.join(out, 'fig4c.png')); print('fig4c written', flush=True)
    ref = published_nuclei(); obs = ref.obs
    er = pd.read_csv(os.path.join(base, 'fig4a', 'eregulon_scores.csv'), index_col=0)
    tip = m[(m.n_neighbors == 15) & (m.root == 'tip')].set_index('arm')['spearman_ordinal']
    for rule, arms in RULES.items():
        if rule.startswith('argmax'):
            continue  # final panels of the argmax candidate already exist (fig4a/fig4a_N1_final.png)
        v = tip.reindex(arms).dropna()
        arm = (v - v.median()).abs().idxmin()
        X = np.load(os.path.join(base, f'{arm}_latents.npy'))
        ad = final_layout(X, obs)
        root = ad.uns['iroot']
        title = f'{rule}, seed {arm[-1]} (median of 3 seeds); 100-NN graph, ForceAtlas2 from PAGA, DPT root = 2nd-trimester tip'
        plot_panels(ad, os.path.join(out, f'fig4a_{arm}.png'), title, root=root)
        fig4d(ad, er, os.path.join(out, f'fig4d_{arm}.png'), title)
        ad.write_h5ad(os.path.join(out, f'fig4a_{arm}.h5ad'))
        print(rule, arm, 'panels written', flush=True)


if __name__ == '__main__':
    main()
