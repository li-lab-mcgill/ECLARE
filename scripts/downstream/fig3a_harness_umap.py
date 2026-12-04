"""
Fig. 3a UMAP coordinates from a harness MDD student's evaluation-nucleus embedding (user request 2026-11-30: option B, full-pool student at 4 epochs).

Input: a latents npz with rna / atac / barcodes / atac_barcodes (student_native.py output: latents_target_eval.npz or a per-epoch snapshot
latents_target_eval_ep<E>.npz; the 5,000 RNA + 5,000 ATAC benchmark evaluation nuclei of rep 0, never seen in training). Latents are L2-normalised;
UMAP as in the earlier harness drafts: scanpy, 15 neighbours, min_dist 0.5, PCA initialisation (first two PCs), random_state 0. Cell types from the
harness metadata. --balance_ct fits the UMAP on a composition-matched subset (equal RNA / ATAC counts within every cell type). Writes $OUTPATH/downstream/mdd_grn/fig3a/umap_<job>.csv.gz (umap1, umap2, modality, cell_type), drawn by fig3a_panel.py --job <job>.
  python fig3a_harness_umap.py --latents <npz> --job <name>
"""
import os
import sys
import argparse
import warnings
os.environ['OPENBLAS_NUM_THREADS'] = '4'; os.environ['OMP_NUM_THREADS'] = '4'; os.environ['MKL_NUM_THREADS'] = '4'
os.environ['MKL_THREADING_LAYER'] = 'GNU'; os.environ.setdefault('MPLBACKEND', 'Agg'); os.environ['PYTHONNOUSERSITE'] = '1'
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(os.path.dirname(HERE), 'benchmark_zeroshot')
sys.path.insert(0, BENCH)
import numpy as np
import pandas as pd
import anndata
import scanpy as sc
from io_utils import native_splits

OUT = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
INPUTS = os.environ.get('ZS_INPUTS', os.path.join(OUT, 'zeroshot_inputs'))

p = argparse.ArgumentParser()
p.add_argument('--latents', required=True)
p.add_argument('--job', required=True)
p.add_argument('--rep', type=int, default=0)
p.add_argument('--n_neighbors', type=int, default=15)
p.add_argument('--min_dist', type=float, default=0.5)
p.add_argument('--balance_ct', action='store_true', help='fit the UMAP on a composition-matched set: within every cell type the larger modality is subsampled to the smaller count (seed 0)')
a = p.parse_args()

z = np.load(a.latents, allow_pickle=True)
rna, atac = z['rna'].astype(np.float32), z['atac'].astype(np.float32)
rna_bc, atac_bc = z['barcodes'].astype(str), z['atac_barcodes'].astype(str)
rna /= np.linalg.norm(rna, axis=1, keepdims=True).clip(1e-12); atac /= np.linalg.norm(atac, axis=1, keepdims=True).clip(1e-12)
_, evals, meta = native_splits('MDD', a.rep, INPUTS)
assert set(rna_bc) == set(evals['rna']) and set(atac_bc) == set(evals['atac']), 'latents are not the evaluation nuclei of this replicate'
obs = pd.DataFrame({'modality': ['RNA'] * len(rna_bc) + ['ATAC'] * len(atac_bc),
                    'cell_type': np.concatenate([meta['rna'].loc[rna_bc, 'cell_type'].astype(str).values, meta['atac'].loc[atac_bc, 'cell_type'].astype(str).values])},
                   index=np.concatenate([rna_bc, atac_bc]))
X = np.vstack([rna, atac])
if a.balance_ct:
    pos = pd.Series(np.arange(len(obs)), index=pd.MultiIndex.from_arrays([obs.cell_type.values, obs.modality.values]))
    keep = []
    for ct in sorted(set(obs.cell_type)):
        n = int(min((obs.cell_type.eq(ct) & obs.modality.eq(m)).sum() for m in ['RNA', 'ATAC']))
        for m in ['RNA', 'ATAC']:
            idx = np.flatnonzero((obs.cell_type.eq(ct) & obs.modality.eq(m)).values)
            keep += list(np.random.default_rng(0).choice(idx, size=n, replace=False))
    keep = np.sort(np.array(keep)); obs = obs.iloc[keep]; X = X[keep]
    print('composition-matched UMAP fit:', obs.groupby(['cell_type', 'modality']).size().unstack().to_dict('index'), flush=True)
u = anndata.AnnData(X=X, obs=obs)
sc.pp.neighbors(u, n_neighbors=a.n_neighbors, use_rep='X', random_state=0)
sc.pp.pca(u, n_comps=2, random_state=0)
sc.tl.umap(u, min_dist=a.min_dist, init_pos=u.obsm['X_pca'][:, :2].copy(), random_state=0)
Y = u.obsm['X_umap']
out = os.path.join(OUT, 'downstream', 'mdd_grn', 'fig3a')
pd.DataFrame(Y, index=obs.index, columns=['umap1', 'umap2']).join(obs).to_csv(os.path.join(out, f'umap_{a.job}.csv.gz'))
print('written', os.path.join(out, f'umap_{a.job}.csv.gz'), obs.modality.value_counts().to_dict())
