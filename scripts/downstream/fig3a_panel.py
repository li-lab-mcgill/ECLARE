"""
Fig. 3a in the published two-panel layout: UMAP of all held-out MDD nuclei, coloured by modality (left) and cell type (right).
2026-11-22 (user canvas notes): layout chosen from the grid of fig3a_grid.py (--layout <cfg>, e.g. k30_d0.5_cosine; default = the
fig3a_umap.py coordinates), RNA and ATAC nuclei drawn in one scatter call in a random order (neither modality painted on top), larger
markers, no title stamps. 2026-11-23: --balance draws equal RNA/ATAC counts (random subsample of the larger modality), --alpha.
2026-11-30: --balance_ct draws equal RNA/ATAC counts within every cell type (composition-matched; coordinates unchanged).
2026-12-02 (canvas note fig3a-r3): larger panel titles (11 pt), legend items (9 pt, larger markers) and axis labels (8 pt).
  python fig3a_panel.py [--job eclare_mdd_ds4los0] [--layout CFG] -> $OUTPATH/downstream/mdd_grn/fig3a/fig3a_<job>_2panel.{png,pdf}
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import setup_env
from fig3a_umap import CT_COLORS, MOD_COLORS
plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42})
p = argparse.ArgumentParser(); p.add_argument('--job', default='eclare_mdd_ds4los0'); p.add_argument('--layout', default='')
p.add_argument('--s', type=float, default=1.6); p.add_argument('--suffix', default='')
p.add_argument('--alpha', type=float, default=0.8)
p.add_argument('--balance', action='store_true', help='subsample each modality to the smaller count (seed 0) before drawing')
p.add_argument('--balance_ct', action='store_true', help='composition-matched: within every cell type subsample the larger modality to the smaller count (seed 0) before drawing; the UMAP coordinates are unchanged')
a = p.parse_args()
_, outpath, _ = setup_env(); out = os.path.join(outpath, 'downstream', 'mdd_grn', 'fig3a')
if a.layout:
    z = np.load(os.path.join(out, 'grid', f'latent_{a.job}.npz'), allow_pickle=True)
    Y = np.load(os.path.join(out, 'grid', f'umap_{a.layout}.npy'))
    d = pd.DataFrame({'umap1': Y[:, 0], 'umap2': Y[:, 1], 'modality': z['modality'], 'cell_type': z['cell_type']}, index=z['index'])
    d.to_csv(os.path.join(out, f'umap_{a.job}_{a.layout}.csv.gz'))
else:
    d = pd.read_csv(os.path.join(out, f'umap_{a.job}.csv.gz'), index_col=0)
if a.balance:  # equal RNA / ATAC counts so the larger modality does not dominate the overplotting
    n = d.modality.value_counts().min()
    d = pd.concat([g.sample(n=n, random_state=0) for _, g in d.groupby('modality')])
if a.balance_ct:  # equal RNA / ATAC counts within every cell type, so modality differences in the drawing are not composition
    parts = []
    for ct, g in d.groupby('cell_type'):
        n = int(g.modality.value_counts().reindex(['RNA', 'ATAC']).fillna(0).min())
        parts += [h.sample(n=n, random_state=0) for _, h in g.groupby('modality')]
    d = pd.concat(parts)
    print('composition-matched nuclei per modality and cell type:', d.groupby(['cell_type', 'modality']).size().unstack().to_dict('index'))
print(d.modality.value_counts().to_dict())
d = d.iloc[np.random.default_rng(0).permutation(len(d))]  # one random draw order over both modalities
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), constrained_layout=True)
for ax, key, cols, title in [(axes[0], 'modality', MOD_COLORS, 'modality'), (axes[1], 'cell_type', CT_COLORS, 'cell type')]:
    ax.scatter(d.umap1, d.umap2, s=a.s, c=[cols.get(v, '#999999') for v in d[key]], linewidths=0, alpha=a.alpha, rasterized=True)
    ax.set_title(title, fontsize=11); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel('UMAP1', fontsize=8); ax.set_ylabel('UMAP2', fontsize=8)
    ax.set_aspect('equal', adjustable='datalim')
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    levels = ['ATAC', 'RNA'] if key == 'modality' else list(cols)
    ax.legend(handles=[plt.Line2D([], [], marker='o', ls='', color=cols[k], markersize=6, label=k) for k in levels],
              frameon=False, fontsize=9, loc='center left', bbox_to_anchor=(1.0, 0.5), handletextpad=0.2)
for ext in ['png', 'pdf']:
    fig.savefig(os.path.join(out, f'fig3a_{a.job}_2panel{a.suffix}.{ext}'), dpi=300, bbox_inches='tight')
print('written')
