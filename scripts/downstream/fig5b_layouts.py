"""
Fig. 5b layout options for one embedding (2026-12-01): the graph (published recipe), Leiden clusters (fig5eg_branch.py graph.csv.gz of the
arm, e.g. Lw01e8s0_off_k9) and PAGA are kept; only the 2-D drawing changes:
  umap         sc.tl.umap, spectral init, random_state 0 (published)
  umap_paga    UMAP initialised at the PAGA layout (sc.tl.paga + sc.pl.paga positions, init_pos='paga'; scanpy trajectory tutorial)
  umap_md05    UMAP min_dist 0.5 (published 0.5? scanpy default 0.5 -> here 1.0 and spread 1.5 for a smoother drawing)
  umap_paga_s  UMAP, PAGA init, min_dist 1.0, spread 1.5
  fa_paga      ForceAtlas2 / Fruchterman-Reingold graph drawing initialised at PAGA (developmental_post_hoc.paga_analysis do_fa)
  pca          the first two principal components (the graph is built on the PCs explaining 66% of the variance)
  python fig5b_layouts.py --arm Lw01e8s0_off --tag Lw01e8s0_off_k9 -> $OUTPATH/downstream/dev_mdd/branch/fig5eg/<tag>/layouts.png
"""
import os, sys, argparse, warnings
os.environ.setdefault('MKL_THREADING_LAYER', 'GNU'); os.environ.setdefault('MPLBACKEND', 'Agg'); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, anndata, scanpy as sc, matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dev_mdd import load_reference, build_graph, label_transfer
from fig5_candidates import COL, DEV
from fig5_branch import ARMS_DIR, GROUP, LCOL
from fig5eg_branch import FIG


def main():
    p = argparse.ArgumentParser(); p.add_argument('--arm', required=True); p.add_argument('--tag', required=True); a = p.parse_args()
    ref = load_reference(); o = ref.obs
    g = pd.read_csv(os.path.join(FIG, a.tag, 'graph.csv.gz'), index_col=0, dtype={'leiden': str})
    X = np.load(os.path.join(ARMS_DIR, f'{a.arm}.npy')).astype(np.float32)
    ad = anndata.AnnData(X=X, obs=o[['ordinal_pseudotime', 'ClustersMapped', 'source_or_target']].copy())
    n_pcs = build_graph(ad)
    ad.obs['leiden'] = pd.Categorical(g['leiden'].values)   # clusters of the fig5eg_branch.py run (same arm and recipe)
    labs, _ = label_transfer(ad)
    src = (o.source_or_target == 'source').values; tgt = ~src
    imp = labs.reindex(ad.obs_names).values
    layer = o.SubClusters.astype(str).str.extract(r'_(L\d\d)_')[0].fillna('none').values
    sc.tl.paga(ad, groups='leiden'); sc.pl.paga(ad, show=False, plot=False, random_state=0)
    L = {}
    L['umap (published)'] = g[['umap1', 'umap2']].values
    sc.tl.umap(ad, init_pos='paga', random_state=0); L['umap, PAGA init'] = ad.obsm['X_umap'].copy()
    sc.tl.umap(ad, min_dist=1.0, spread=1.5, random_state=0); L['umap, min_dist 1, spread 1.5'] = ad.obsm['X_umap'].copy()
    sc.tl.umap(ad, init_pos='paga', min_dist=1.0, spread=1.5, random_state=0); L['umap, PAGA init, min_dist 1, spread 1.5'] = ad.obsm['X_umap'].copy()
    try:
        sc.tl.draw_graph(ad, init_pos='paga', random_state=0); L['force-directed (FA2), PAGA init'] = ad.obsm['X_draw_graph_fa'].copy()
    except Exception as e:
        print('draw_graph failed', e)
    L[f'PC1 vs PC2 (graph built on {n_pcs} PCs)'] = ad.obsm['X_pca'][:, :2]
    out = os.path.join(FIG, a.tag); np.savez(os.path.join(out, 'layouts.npz'), **{k.replace(' ', '_'): v for k, v in L.items()})
    fig, axes = plt.subplots(len(L), 3, figsize=(12, 3.9 * len(L)), layout='constrained')
    r0 = np.random.default_rng(0).permutation(np.where(src)[0]); r1 = np.random.default_rng(1).permutation(np.where(tgt)[0])
    for ax3, (name, U) in zip(axes, L.items()):
        ax3[0].scatter(U[r0, 0], U[r0, 1], c=[COL.get(x, '#bbb') for x in o.ClustersMapped.astype(str).values[r0]], s=0.5, lw=0, rasterized=True)
        ax3[1].scatter(U[r1, 0], U[r1, 1], c=[COL.get(x, '#bbb') if isinstance(x, str) else '#bbb' for x in imp[r1]], s=0.5, lw=0, rasterized=True)
        ax3[2].scatter(U[r1, 0], U[r1, 1], c=[LCOL[x] for x in layer[r1]], s=0.5, lw=0, rasterized=True)
        ax3[0].set_title(f'{name}: developmental data', fontsize=9, loc='left'); ax3[1].set_title('MDD (imputed)', fontsize=9, loc='left')
        ax3[2].set_title('MDD: layer of original subcluster', fontsize=9, loc='left')
        for ax in ax3:
            ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].legend(handles=[plt.Line2D([], [], ls='', marker='o', color=COL[d], label=d) for d in DEV], fontsize=6.5, frameon=False)
    axes[0, 2].legend(handles=[plt.Line2D([], [], ls='', marker='o', color=LCOL[l], label=l) for l in ['L23', 'L24', 'L35', 'L46', 'L56', 'none']], fontsize=6.5, frameon=False)
    fig.savefig(os.path.join(out, 'layouts.png'), dpi=110); print('saved', os.path.join(out, 'layouts.png'))


if __name__ == '__main__':
    main()
