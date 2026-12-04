"""
Fig. 3a layout search (2026-11-22, user canvas notes: isolated InN patches; RNA and ATAC side by side within cell-type clusters).
Embeds all held-out MDD nuclei once with the Fig. 2 / Fig. 3 student (as fig3a_umap.py; cached), then runs UMAP over a small grid
(n_neighbors x min_dist x metric) on the same L2-normalised latent and scores each layout:
  mix_ct     modality mixing within cell type: among a nucleus' k = 30 nearest neighbours of the same cell type, fraction from the other
             modality / that cell type's other-modality share (1 = as mixed as possible; mean over nuclei); also in the latent itself
             (upper reference: a 2D layout can only lose structure relative to it)
  sil_ct     cell-type silhouette in 2D (10k subsample)
  inn_frag   number of connected pieces of the InN kNN graph in 2D (k = 15) holding >= 1% of InN nuclei; also in the latent
  python fig3a_grid.py [--job eclare_mdd_ds4los0] -> $OUTPATH/downstream/mdd_grn/fig3a/grid/{latent_<job>.npz, umap_<cfg>.npy, scores.csv,
                                                                                            contact_sheet.png}
"""
import os
import sys
import pickle
import argparse
import warnings
os.environ['OPENBLAS_NUM_THREADS'] = '8'; os.environ['OMP_NUM_THREADS'] = '8'; os.environ['MKL_NUM_THREADS'] = '8'
os.environ['MKL_THREADING_LAYER'] = 'GNU'; os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score
from common import setup_env

GRID = [(k, d, m) for m in ['euclidean', 'cosine'] for k in [15, 30, 50] for d in [0.1, 0.3, 0.5]]


def latent(job, outpath, datapath, f):
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        return z['X'], pd.DataFrame({'modality': z['modality'], 'cell_type': z['cell_type']}, index=z['index'])
    import anndata
    from common import load_student, embed
    from mdd_data import KEYS, GENES_BY_PEAKS
    valid = pickle.load(open(os.path.join(outpath, job, 'MDD', '0', 'valid_cell_ids.pkl'), 'rb'))
    data = {}
    for m, key in [('RNA', 'valid_cell_ids_rna'), ('ATAC', 'valid_cell_ids_atac')]:
        ad = anndata.read_h5ad(os.path.join(datapath, 'mdd_data', f'{m.lower()}_{GENES_BY_PEAKS}.h5ad'), backed='r')
        data[m] = ad[ad.obs_names.isin(valid[key])].to_memory(); ad.file.close()
    model, _ = load_student(f'{job}:0')
    zr, za = embed(model, data['RNA'], data['ATAC'], dropout=False)
    X = np.vstack([zr.numpy(), za.numpy()]).astype(np.float32)
    obs = pd.DataFrame({'modality': ['RNA'] * zr.shape[0] + ['ATAC'] * za.shape[0],
                        'cell_type': np.concatenate([data['RNA'].obs[KEYS['rna_celltype']].astype(str).values,
                                                     data['ATAC'].obs[KEYS['atac_celltype']].astype(str).values])},
                       index=np.concatenate([data['RNA'].obs_names, data['ATAC'].obs_names]))
    np.savez(f, X=X, modality=obs.modality.values, cell_type=obs.cell_type.values, index=obs.index.values)
    return X, obs


def mix_ct(Y, obs, k=30, kq=150):
    nn = NearestNeighbors(n_neighbors=kq + 1).fit(Y)
    _, idx = nn.kneighbors(Y)
    idx = idx[:, 1:]
    ct = obs.cell_type.values; mod = obs.modality.values
    same = ct[idx] == ct[:, None]
    other = mod[idx] != mod[:, None]
    # first k same-type neighbours
    rank = np.cumsum(same, 1)
    keep = same & (rank <= k)
    n = keep.sum(1)
    f = (keep & other).sum(1) / np.maximum(n, 1)
    share = obs.groupby('cell_type').modality.value_counts(normalize=True).unstack().fillna(0)
    exp = np.array([share.loc[c, 'ATAC' if m == 'RNA' else 'RNA'] for c, m in zip(ct, mod)])
    ok = (n >= 5) & (exp > 0.05)
    return float(np.mean(f[ok] / exp[ok]))


def inn_frag(Y, obs, k=15):
    sel = np.flatnonzero(obs.cell_type.values == 'InN')
    G = NearestNeighbors(n_neighbors=k + 1).fit(Y[sel]).kneighbors_graph(Y[sel])
    _, lab = connected_components(G, directed=False)
    c = np.bincount(lab)
    return int((c >= 0.01 * len(sel)).sum())


def main():
    p = argparse.ArgumentParser(); p.add_argument('--job', default='eclare_mdd_ds4los0'); a = p.parse_args()
    _, outpath, datapath = setup_env()
    out = os.path.join(outpath, 'downstream', 'mdd_grn', 'fig3a', 'grid'); os.makedirs(out, exist_ok=True)
    X, obs = latent(a.job, outpath, datapath, os.path.join(out, f'latent_{a.job}.npz'))
    print('latent', X.shape, flush=True)
    fs = os.path.join(out, 'scores.csv')
    done = pd.read_csv(fs).set_index('cfg') if os.path.exists(fs) else pd.DataFrame()
    if len(done) == len(GRID) + 1:  # all layouts scored: only redraw the contact sheet
        rows = done.reset_index().to_dict('records'); GRID_TODO = []
    else:
        rows = [dict(cfg='latent', mix_ct=mix_ct(X, obs), sil_ct=np.nan, inn_frag=inn_frag(X, obs))]; GRID_TODO = GRID
    print(rows[-1], flush=True)
    import umap
    sub = np.random.default_rng(0).choice(len(obs), 10000, replace=False)
    for k, d, m in GRID_TODO:
        cfg = f'k{k}_d{d}_{m}'
        f = os.path.join(out, f'umap_{cfg}.npy')
        if os.path.exists(f):
            Y = np.load(f)
        else:
            Y = umap.UMAP(n_neighbors=k, min_dist=d, metric=m, random_state=0, n_epochs=None).fit_transform(X)
            np.save(f, Y)
        rows.append(dict(cfg=cfg, mix_ct=mix_ct(Y, obs), sil_ct=float(silhouette_score(Y[sub], obs.cell_type.values[sub])),
                         inn_frag=inn_frag(Y, obs)))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(out, 'scores.csv'), index=False)
    ## contact sheet: modality (top) and cell type (bottom) for each layout
    from fig3a_umap import CT_COLORS, MOD_COLORS
    S = pd.DataFrame(rows).set_index('cfg')
    order = np.random.default_rng(0).permutation(len(obs))
    cm = np.array([MOD_COLORS[v] for v in obs.modality.values]); cc = np.array([CT_COLORS.get(v, '#999999') for v in obs.cell_type.values])
    fig, axes = plt.subplots(6, 6, figsize=(18, 18))
    for i, (k, d, m) in enumerate(GRID):
        cfg = f'k{k}_d{d}_{m}'; Y = np.load(os.path.join(out, f'umap_{cfg}.npy'))
        r, c = divmod(i, 3)
        for j, col in enumerate([cm, cc]):
            ax = axes[r, 2 * c + j]
            ax.scatter(Y[order, 0], Y[order, 1], s=0.3, c=col[order], linewidths=0, rasterized=True)
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                s = S.loc[cfg]
                ax.set_title(f'{cfg}\nmix {s.mix_ct:.2f}  sil {s.sil_ct:.2f}  InN pieces {int(s.inn_frag)}', fontsize=8, loc='left')
    fig.suptitle(f'Fig. 3a layout grid ({a.job}); latent reference: mix {S.loc["latent", "mix_ct"]:.2f}, '
                 f'InN pieces {S.loc["latent", "inn_frag"]}', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(os.path.join(out, 'contact_sheet.png'), dpi=110)
    print(S.round(3).to_string())


if __name__ == '__main__':
    main()
