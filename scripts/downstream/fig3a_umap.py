"""
Fig. 3a regenerated (2026-11-20): UMAP of all held-out (validation) MDD nuclei embedded by the Fig. 2 / Fig. 3 student (no dropout +
modality MMD, LOSO consensus OT, 4 human brain teachers; eclare_mdd_ds4los<seed>, embedding with dropout off), in the layout of the
published panel: RNA & ATAC coloured by modality, then RNA and ATAC nuclei coloured by cell type (shared UMAP).
  python fig3a_umap.py [--job eclare_mdd_ds4los0] -> $OUTPATH/downstream/mdd_grn/fig3a/{fig3a_<job>.png, .pdf, umap_<job>.csv.gz}
"""
import os
import sys
import pickle
import argparse
import warnings
os.environ['OPENBLAS_NUM_THREADS'] = '4'; os.environ['OMP_NUM_THREADS'] = '4'; os.environ['MKL_NUM_THREADS'] = '4'
os.environ['MKL_THREADING_LAYER'] = 'GNU'; os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import anndata
import scanpy as sc
import matplotlib.pyplot as plt
from common import setup_env, load_student, embed
from mdd_data import KEYS, GENES_BY_PEAKS, CELLTYPES

plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42})
CT_COLORS = dict(zip(CELLTYPES, plt.get_cmap('Dark2').colors[:7]))  # same order as the package / published panel
MOD_COLORS = {'RNA': '#ff7f0e', 'ATAC': '#1f77b4'}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--job', default='eclare_mdd_ds4los0'); a = p.parse_args()
    _, outpath, datapath = setup_env()
    out = os.path.join(outpath, 'downstream', 'mdd_grn', 'fig3a'); os.makedirs(out, exist_ok=True)
    valid = pickle.load(open(os.path.join(outpath, a.job, 'MDD', '0', 'valid_cell_ids.pkl'), 'rb'))
    src = os.path.join(datapath, 'mdd_data')
    data = {}
    for m, key in [('RNA', 'valid_cell_ids_rna'), ('ATAC', 'valid_cell_ids_atac')]:
        ad = anndata.read_h5ad(os.path.join(src, f'{m.lower()}_{GENES_BY_PEAKS}.h5ad'), backed='r')
        keep = ad.obs_names.isin(valid[key])
        data[m] = ad[keep].to_memory(); ad.file.close()
        print(m, data[m].shape, flush=True)
    model, info = load_student(f'{a.job}:0')
    zr, za = embed(model, data['RNA'], data['ATAC'], dropout=False)
    X = np.vstack([zr.numpy(), za.numpy()])
    obs = pd.DataFrame({'modality': ['RNA'] * zr.shape[0] + ['ATAC'] * za.shape[0],
                        'cell_type': np.concatenate([data['RNA'].obs[KEYS['rna_celltype']].astype(str).values,
                                                     data['ATAC'].obs[KEYS['atac_celltype']].astype(str).values])},
                       index=np.concatenate([data['RNA'].obs_names, data['ATAC'].obs_names]))
    u = anndata.AnnData(X=X.astype(np.float32), obs=obs)
    sc.pp.neighbors(u, n_neighbors=15, use_rep='X', random_state=0); sc.tl.umap(u, random_state=0)
    Y = u.obsm['X_umap']
    pd.DataFrame(Y, index=obs.index, columns=['umap1', 'umap2']).join(obs).to_csv(os.path.join(out, f'umap_{a.job}.csv.gz'))
    order = np.random.default_rng(0).permutation(len(obs))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True)
    ax = axes[0]
    ax.scatter(Y[order, 0], Y[order, 1], s=0.6, c=[MOD_COLORS[m] for m in obs.modality.values[order]], linewidths=0, rasterized=True)
    ax.set_title('RNA & ATAC', fontsize=9, loc='left')
    ax.legend(handles=[plt.Line2D([], [], marker='o', ls='', color=c, markersize=4, label=m) for m, c in MOD_COLORS.items()],
              frameon=False, fontsize=7, loc='best', title='modality', title_fontsize=7)
    for ax, m in zip(axes[1:], ['RNA', 'ATAC']):
        sel = (obs.modality == m).values
        ax.scatter(Y[~sel, 0], Y[~sel, 1], s=0.4, c='#ececec', linewidths=0, rasterized=True)
        idx = np.flatnonzero(sel); idx = idx[np.random.default_rng(1).permutation(len(idx))]
        ax.scatter(Y[idx, 0], Y[idx, 1], s=0.6, c=[CT_COLORS.get(c, '#999999') for c in obs.cell_type.values[idx]], linewidths=0, rasterized=True)
        ax.set_title(f'{m} ({int(sel.sum()):,} nuclei)', fontsize=9, loc='left')
    axes[2].legend(handles=[plt.Line2D([], [], marker='o', ls='', color=c, markersize=4, label=k) for k, c in CT_COLORS.items()],
                   frameon=False, fontsize=7, loc='center left', bbox_to_anchor=(1.0, 0.5), title='cell type', title_fontsize=7)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel('UMAP 1', fontsize=7); ax.set_ylabel('UMAP 2', fontsize=7)
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(out, f'fig3a_{a.job}.{ext}'), dpi=300, bbox_inches='tight')
    print('written', out, flush=True)


if __name__ == '__main__':
    main()
