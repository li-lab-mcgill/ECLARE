"""
Inputs of the native-protocol benchmarks (eclare_env), in addition to prepare_inputs.py:
  raw/MDD_{rna,atac}.h5ad          MDD counts on the features of the published MDD students (17563 genes x 100000 peaks of
                                    mdd_data/*_17563_by_100000.h5ad, same nuclei and order). RNA counts are recovered exactly from the
                                    log-normalized mdd_rna.h5ad (round(expm1(X) * nCount_RNA / 1e4); checked: integer, row sums = nCount_RNA);
                                    ATAC counts are raw/X of atac_17563_by_100000.h5ad. obs: cell_type (ClustersMapped, harmonized across
                                    assays), donor, condition, sex.
  features/<S>__to__MDD.*          shared features of each brain dataset and MDD (retain_feature_overlap, as for the paired pairs)
  splits/MDD_{rna,atac}.csv        per replicate r: 'eval' = 5000 nuclei drawn (stratified by cell type, seed r) from the validation nuclei of
                                    the published Fig. 2c students of replicate r (rna/atac_valid_idx of kd_clip_mdd_20091454 / eclare_mdd_19154717,
                                    identical across students), 'train' = up to N_TRAIN_MDD nuclei (stratified, seed r) outside that validation set
Idempotent.
  python prepare_native.py
"""
import os
import sys
from argparse import ArgumentParser

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from io_utils import DATASETS, REPLICATE_SEEDS, N_HELDOUT, INPUTS_DIR, DATAPATH, OUTPATH, raw_path, features_prefix, splits_path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import h5py
import torch
from sklearn.model_selection import StratifiedShuffleSplit

from eclare.setup_utils import retain_feature_overlap

N_TRAIN_MDD = 40000
MDD_DIR = os.path.join(DATAPATH, 'mdd_data')
PUBLISHED_STUDENT = os.path.join(OUTPATH, 'kd_clip_mdd_20091454', 'mdd', 'AD_Anderson_et_al', '{rep}', 'student_model.pt')
PUBLISHED_ECLARE = os.path.join(OUTPATH, 'eclare_mdd_19154717', 'mdd', '{rep}', 'student_model.pt')

parser = ArgumentParser()
parser.add_argument('--inputs_dir', default=INPUTS_DIR)
args = parser.parse_args()


def read_csr_rows(group, rows, cols=None):
    """rows (sorted) of an h5ad CSR matrix group, optionally restricted to columns, read in chunks"""
    indptr = group['indptr'][:]
    out = []
    for start in range(0, len(rows), 10000):
        r = rows[start:start + 10000]
        lo, hi = indptr[r[0]], indptr[r[-1] + 1]
        data, indices = group['data'][lo:hi], group['indices'][lo:hi]
        local_ptr = indptr[r[0]:r[-1] + 2] - lo
        block = sp.csr_matrix((data, indices, local_ptr), shape=(r[-1] - r[0] + 1, group.attrs['shape'][1]))[r - r[0]]
        out.append(block[:, cols] if cols is not None else block)
    return sp.vstack(out).tocsr()


## ---- MDD counts on the published student features
if not all(os.path.exists(raw_path('MDD', m, args.inputs_dir)) for m in ['rna', 'atac']):
    proc = {m: ad.read_h5ad(os.path.join(MDD_DIR, f'{m}_17563_by_100000.h5ad'), backed='r') for m in ['rna', 'atac']}
    donor_col = {'rna': 'OriginalSub', 'atac': 'BrainID'}

    def meta(m):
        o = proc[m].obs
        cond = o['Condition'] if 'Condition' in o else o['condition']
        sex = o['Sex'] if 'Sex' in o else o['sex']
        return pd.DataFrame({'cell_type': o['ClustersMapped'].astype(str).values, 'donor': o[donor_col[m]].astype(str).values,
                             'condition': cond.astype(str).str.lower().values, 'sex': sex.astype(str).str.lower().values}, index=o.index.astype(str))

    ## RNA: exact counts from log-normalized values (Seurat LogNormalize, scale factor 1e4)
    raw_rna = ad.read_h5ad(os.path.join(MDD_DIR, 'mdd_rna.h5ad'), backed='r')
    rows = np.sort(raw_rna.obs_names.get_indexer(proc['rna'].obs_names))
    assert (rows >= 0).all()
    cols = raw_rna.var_names.get_indexer(proc['rna'].var_names)
    assert (cols >= 0).all()
    with h5py.File(os.path.join(MDD_DIR, 'mdd_rna.h5ad'), 'r') as f:
        X = read_csr_rows(f['X'], rows)
    lib = raw_rna.obs['nCount_RNA'].values[rows].astype(np.float64)
    X.data = np.expm1(X.data)
    X = (sp.diags(lib / 1e4) @ X).tocsr()
    X.data = np.round(X.data)
    assert np.allclose(np.asarray(X.sum(axis=1)).ravel(), lib, rtol=1e-3), 'recovered RNA counts do not sum to nCount_RNA'
    X = X[:, cols]
    order = pd.Index(raw_rna.obs_names[rows]).get_indexer(proc['rna'].obs_names)
    rna = ad.AnnData(X=X[order].astype(np.float32), obs=meta('rna'), var=pd.DataFrame(index=proc['rna'].var_names.astype(str)))
    rna.write_h5ad(raw_path('MDD', 'rna', args.inputs_dir), compression='gzip'); print('MDD rna', rna.shape, flush=True)
    del rna, X

    ## ATAC: raw counts (raw/X, 592700 peaks named chr-start-end) restricted to the 100000 student peaks (chr:start-end)
    with h5py.File(os.path.join(MDD_DIR, 'atac_17563_by_100000.h5ad'), 'r') as f:
        raw_var = f['raw/var'][f['raw/var'].attrs['_index']][:].astype(str)
        raw_var = pd.Index(pd.Series(raw_var).str.replace(r'^([^-]+)-(\d+)-(\d+)$', r'\1:\2-\3', regex=True))
        cols = raw_var.get_indexer(proc['atac'].var_names.astype(str))
        assert (cols >= 0).all(), f'{(cols < 0).sum()} student peaks missing from raw/X'
        X = read_csr_rows(f['raw/X'], np.arange(proc['atac'].n_obs), cols)
    atac = ad.AnnData(X=X.astype(np.float32), obs=meta('atac'), var=pd.DataFrame(index=proc['atac'].var_names.astype(str)))
    atac.write_h5ad(raw_path('MDD', 'atac', args.inputs_dir), compression='gzip'); print('MDD atac', atac.shape, flush=True)
    del atac, X

## ---- shared features of each brain dataset and MDD
def names_only(path):
    a = ad.read_h5ad(path, backed='r'); names = a.var_names.astype(str).copy(); a.file.close()
    d = ad.AnnData(X=sp.csr_matrix((1, len(names)), dtype=np.float32), var=pd.DataFrame(index=names)); d.var['orig_name'] = names.values
    return d

for source in DATASETS:
    prefix = features_prefix(source, 'MDD', args.inputs_dir)
    if os.path.exists(prefix + '.peaks.tsv'):
        continue
    s_rna, t_rna = names_only(raw_path(source, 'rna', args.inputs_dir)), names_only(raw_path('MDD', 'rna', args.inputs_dir))
    s_atac, t_atac = names_only(raw_path(source, 'atac', args.inputs_dir)), names_only(raw_path('MDD', 'atac', args.inputs_dir))
    s_rna, t_rna, s_atac, t_atac, _, _ = retain_feature_overlap(None, s_rna, t_rna, s_atac, t_atac, None, None, None, None, return_type='data')
    pd.Series(t_rna.var_names).to_csv(prefix + '.genes.txt', index=False, header=False)
    pd.DataFrame({'target_peak': t_atac.var_names, 'source_peak': s_atac.var['orig_name'].values}).to_csv(prefix + '.peaks.tsv', sep='\t', index=False)
    print(f'features {source} -> MDD: {t_rna.n_vars} genes, {t_atac.n_vars} peaks', flush=True)

## ---- MDD splits: eval nuclei from the published students' validation nuclei, training pool outside them
for m in ['rna', 'atac']:
    path = os.path.join(args.inputs_dir, 'splits', f'MDD_{m}.csv')
    if os.path.exists(path):
        continue
    a = ad.read_h5ad(raw_path('MDD', m, args.inputs_dir), backed='r'); obs = a.obs[['cell_type', 'donor', 'condition', 'sex']].copy(); a.file.close()
    obs.index.name = 'barcode'
    for rep, seed in REPLICATE_SEEDS.items():
        valid = np.asarray(torch.load(PUBLISHED_STUDENT.format(rep=rep), map_location='cpu', weights_only=False)[f'{m}_valid_idx'])
        valid_e = np.asarray(torch.load(PUBLISHED_ECLARE.format(rep=rep), map_location='cpu', weights_only=False)[f'{m}_valid_idx'])
        assert np.array_equal(np.sort(valid), np.sort(valid_e)), 'KD-CLIP and ECLARE validation nuclei differ'
        col = np.full(len(obs), 'other', dtype=object)
        _, ev = next(StratifiedShuffleSplit(n_splits=1, test_size=N_HELDOUT, random_state=seed).split(np.zeros(len(valid)), obs['cell_type'].values[valid]))
        col[valid[ev]] = 'eval'
        pool = np.setdiff1d(np.arange(len(obs)), valid)
        _, tr = next(StratifiedShuffleSplit(n_splits=1, test_size=min(N_TRAIN_MDD, len(pool) - 100), random_state=seed).split(np.zeros(len(pool)), obs['cell_type'].values[pool]))
        col[pool[tr]] = 'train'
        obs[f'rep{rep}'] = col
    obs.to_csv(path)
    print(f'MDD {m} splits saved', obs[f'rep0'].value_counts().to_dict(), flush=True)

print('prepare_native: done', flush=True)
