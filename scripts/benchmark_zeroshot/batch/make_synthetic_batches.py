"""
Synthetic technical batch effects of increasing strength (Theme H, R2.6: "would batch effects become a major issue in datasets with
substantial technical variation?"), on paired targets, whose true pairing still scores cross-modal matching (1-FOSCTTM).
Half of the nuclei (random within each donor, so the batch is independent of biology; the same nuclei in both modalities, as one multiome
library) form batch B1, whose counts are binomially thinned with feature-specific capture probabilities
    p_f = min(1, d * exp(s * z_f)),  z_f ~ N(0, 1) per gene / peak (fixed per level),
i.e. a library-depth loss d and gene- / peak-specific capture efficiencies (log-normal, sd s), the main technical differences between
library preparations / chemistries. B0 keeps its original counts. Levels: L1 s 0.3 d 0.7, L2 s 0.6 d 0.5, L3 s 1.0 d 0.3; L0 = the same
batch labels with unperturbed counts (raw files symlinked: identical inputs, so the native-benchmark runs are the L0 runs). The B0 / B1
split and the per-feature z_f are the same at every level (levels differ only in s and d).
Output: $OUTPATH/zeroshot_inputs_synb<L>/ with the perturbed targets' raw files and batch_labels (donor, synbatch); every other input
(splits, feature maps, gene coordinates, other datasets) symlinked to $ZS_INPUTS.
  python make_synthetic_batches.py --targets DLPFC_Anderson Midbrain_Adams --levels 1 2 3
"""
import os
import sys
from argparse import ArgumentParser
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from io_utils import INPUTS_DIR, OUTPATH, DATASETS, raw_path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

LEVELS = {0: (0.0, 1.0), 1: (0.3, 0.7), 2: (0.6, 0.5), 3: (1.0, 0.3)}  # (s, d)


def link(src, dst):
    if not os.path.lexists(dst):
        os.symlink(src, dst)


def thin(X, rows, p, rng):
    """binomial thinning of the given rows of a CSR count matrix with per-column probabilities p"""
    X = sp.csr_matrix(X, dtype=np.float32, copy=True)
    in_rows = np.zeros(X.shape[0], dtype=bool); in_rows[rows] = True
    sel = np.repeat(in_rows, np.diff(X.indptr))  # stored entries of the selected rows
    X.data[sel] = rng.binomial(np.rint(X.data[sel]).astype(np.int64), p[X.indices[sel]]).astype(np.float32)
    X.eliminate_zeros()
    return X


def main():
    p = ArgumentParser()
    p.add_argument('--targets', nargs='+', default=['DLPFC_Anderson', 'Midbrain_Adams'])
    p.add_argument('--levels', nargs='+', type=int, default=[0, 1, 2, 3])
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    for L in a.levels:
        s, d = LEVELS[L]
        out = os.path.join(OUTPATH, f'zeroshot_inputs_synb{L}')
        for sub in ['raw', 'batch_labels']:
            os.makedirs(os.path.join(out, sub), exist_ok=True)
        for x in ['splits', 'features', 'gene_coords_grch38.tsv']:
            link(os.path.join(INPUTS_DIR, x), os.path.join(out, x))
        for T in DATASETS + ['MDD']:
            if T in a.targets:
                continue
            for m in ['rna', 'atac']:
                link(raw_path(T, m), raw_path(T, m, out))
                link(os.path.join(INPUTS_DIR, 'batch_labels', f'{T}_{m}.csv'), os.path.join(out, 'batch_labels', f'{T}_{m}.csv'))
        for T in a.targets:
            if all(os.path.exists(raw_path(T, m, out)) for m in ['rna', 'atac']):
                print(f'L{L} {T}: exists', flush=True); continue
            rng = np.random.default_rng(a.seed + DATASETS.index(T))  # batch split: the same at every level
            obs = ad.read_h5ad(raw_path(T, 'rna'), backed='r').obs.copy()
            batch = pd.Series('B0', index=obs.index.astype(str))
            for _, idx in obs.groupby('donor', observed=True).groups.items():  # random half within each donor
                idx = np.asarray(idx, dtype=str)
                batch.loc[rng.permutation(idx)[: len(idx) // 2]] = 'B1'
            lab = pd.DataFrame({'donor': obs['donor'].astype(str).values, 'synbatch': batch.values}, index=obs.index.astype(str))
            lab.index.name = 'barcode'
            for m in ['rna', 'atac']:
                if L == 0:
                    link(raw_path(T, m), raw_path(T, m, out)); continue
                full = ad.read_h5ad(raw_path(T, m))
                assert (full.obs_names.astype(str) == lab.index).all()
                zf = np.random.default_rng(a.seed + 100 + 10 * DATASETS.index(T) + (m == 'atac')).standard_normal(full.n_vars)  # same at every level
                pf = np.minimum(1.0, d * np.exp(s * zf))
                rng = np.random.default_rng(a.seed + 1000 * L + 10 * DATASETS.index(T) + (m == 'atac'))  # thinning draws
                rows = np.where(lab['synbatch'].values == 'B1')[0]
                lib0 = np.asarray(full.X[rows].sum(1)).ravel().mean()
                full.X = thin(full.X, rows, pf, rng)
                lib1 = np.asarray(full.X[rows].sum(1)).ravel().mean()
                full.uns['synthetic_batch'] = {'level': L, 's': s, 'd': d, 'mean_capture': float(pf.mean()), 'depth_ratio_B1': float(lib1 / lib0)}
                full.write_h5ad(raw_path(T, m, out) + '.tmp', compression='gzip')
                os.replace(raw_path(T, m, out) + '.tmp', raw_path(T, m, out))
                print(f'L{L} {T} {m}: B1 {len(rows)} nuclei, depth ratio {lib1 / lib0:.3f}, mean capture {pf.mean():.3f}', flush=True)
                del full
            lab.to_csv(os.path.join(out, 'batch_labels', f'{T}_rna.csv'))
            lab.to_csv(os.path.join(out, 'batch_labels', f'{T}_atac.csv'))


if __name__ == '__main__':
    main()
