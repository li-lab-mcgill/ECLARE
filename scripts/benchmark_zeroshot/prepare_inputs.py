"""
Stage 1 of the zero-shot benchmark (eclare_env): cached inputs shared by every method, see io_utils.py.
  raw/<dataset>_{rna,atac}.h5ad      raw counts (protein-coding genes, all peaks), obs: cell_type, donor (labels as used for CLIP in Fig. 2)
  features/<S>__to__<T>.genes.txt    shared genes (intersection, in target order)
  features/<S>__to__<T>.peaks.tsv    target peaks and the source peak mapped onto each (bedtools intersect, as for CLIP: retain_feature_overlap)
  splits/<dataset>.csv               per replicate r: 5000 'heldout' nuclei (stratified by cell type, seed r), others 'train'
Idempotent: existing files are kept.
  python prepare_inputs.py [--inputs_dir DIR]
"""
import os
import sys
from glob import glob
from argparse import ArgumentParser, Namespace

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from io_utils import DATASETS, LABEL_COL, DONOR_COL, REPLICATE_SEEDS, N_HELDOUT, INPUTS_DIR, DATAPATH, raw_path, features_prefix, splits_path, all_pairs

import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
from sklearn.model_selection import StratifiedShuffleSplit

from eclare.setup_utils import return_setup_func_from_dataset, retain_feature_overlap

parser = ArgumentParser()
parser.add_argument('--inputs_dir', default=INPUTS_DIR)
args = parser.parse_args()
for sub in ['raw', 'features', 'splits']:
    os.makedirs(os.path.join(args.inputs_dir, sub), exist_ok=True)


def metadata_from_aligned(dataset):
    """Cell-type and donor labels of a dataset, from its aligned (processed) files, which carry the labels used for CLIP in Fig. 2"""
    path = sorted(glob(os.path.join(DATAPATH, dataset, 'rna_*_aligned_source_*.h5ad')))[0]
    a = ad.read_h5ad(path, backed='r')
    obs = a.obs[[LABEL_COL[dataset], DONOR_COL[dataset]]].copy()
    a.file.close()
    obs.columns = ['cell_type', 'donor']
    obs.index = obs.index.astype(str)
    print(f'{dataset}: labels from {os.path.basename(path)}', flush=True)
    return obs


def as_counts(adata, name):
    X = sp.csr_matrix(adata.X, dtype=np.float32)
    non_integer = (X.data % 1 != 0)
    if non_integer.any():
        print(f'  {name}: {non_integer.sum()} non-integer values, rounded up (as for GLUE in the original benchmark)', flush=True)
        X.data = np.ceil(X.data)
    X.eliminate_zeros()
    return X


## ---- raw counts with labels
for dataset in DATASETS:
    if all(os.path.exists(raw_path(dataset, m, args.inputs_dir)) for m in ['rna', 'atac']):
        print(f'{dataset}: raw inputs exist', flush=True)
        continue
    setup_args = Namespace(genes_by_peaks_str=None, source_dataset=dataset, target_dataset=None)
    rna, atac, *_ = return_setup_func_from_dataset(dataset)(setup_args, return_type='data', return_raw_data=True, protein_coding_only=True, hvg_only=False)
    rna.obs_names, atac.obs_names = rna.obs_names.astype(str), atac.obs_names.astype(str)
    assert (rna.obs_names == atac.obs_names).all(), f'{dataset}: RNA and ATAC barcodes differ'
    meta = metadata_from_aligned(dataset)
    assert set(meta.index) == set(rna.obs_names), f'{dataset}: labels do not cover the same nuclei as raw data'
    for modality, adata in [('rna', rna), ('atac', atac)]:
        out = ad.AnnData(X=as_counts(adata, f'{dataset} {modality}'), obs=meta.loc[adata.obs_names].astype(str), var=pd.DataFrame(index=adata.var_names.astype(str)))
        assert not out.var_names.duplicated().any(), f'{dataset} {modality}: duplicated feature names'
        out.write_h5ad(raw_path(dataset, modality, args.inputs_dir), compression='gzip')
        print(f'{dataset} {modality}: {out.shape}, saved', flush=True)
    del rna, atac

## ---- shared features of each (source, target) pair, same procedure as for CLIP (retain_feature_overlap)
def names_only(path):
    a = ad.read_h5ad(path, backed='r')
    var_names = a.var_names.astype(str).copy()
    a.file.close()
    dummy = ad.AnnData(X=sp.csr_matrix((1, len(var_names)), dtype=np.float32), var=pd.DataFrame(index=var_names))
    dummy.var['orig_name'] = var_names.values
    return dummy

for source, target in all_pairs():
    prefix = features_prefix(source, target, args.inputs_dir)
    if os.path.exists(prefix + '.peaks.tsv') and os.path.exists(prefix + '.genes.txt'):
        continue
    print(f'features: {source} -> {target}', flush=True)
    s_rna, t_rna = names_only(raw_path(source, 'rna', args.inputs_dir)), names_only(raw_path(target, 'rna', args.inputs_dir))
    s_atac, t_atac = names_only(raw_path(source, 'atac', args.inputs_dir)), names_only(raw_path(target, 'atac', args.inputs_dir))
    s_rna, t_rna, s_atac, t_atac, _, _ = retain_feature_overlap(None, s_rna, t_rna, s_atac, t_atac, None, None, None, None, return_type='data')
    assert (s_rna.var_names == t_rna.var_names).all() and (s_atac.var_names == t_atac.var_names).all()
    pd.Series(t_rna.var_names).to_csv(prefix + '.genes.txt', index=False, header=False)
    pd.DataFrame({'target_peak': t_atac.var_names, 'source_peak': s_atac.var['orig_name'].values}).to_csv(prefix + '.peaks.tsv', sep='\t', index=False)
    print(f'  {t_rna.n_vars} genes, {t_atac.n_vars} peaks', flush=True)

## ---- splits: 5000 held-out nuclei per replicate (target evaluation set / source in-distribution set), stratified by cell type
for dataset in DATASETS:
    if os.path.exists(splits_path(dataset, args.inputs_dir)):
        continue
    a = ad.read_h5ad(raw_path(dataset, 'rna', args.inputs_dir), backed='r')
    obs = a.obs[['cell_type', 'donor']].copy()
    a.file.close()
    obs.index.name = 'barcode'
    for rep, seed in REPLICATE_SEEDS.items():
        _, heldout = next(StratifiedShuffleSplit(n_splits=1, test_size=N_HELDOUT, random_state=seed).split(np.zeros(len(obs)), obs['cell_type'].values))
        obs[f'rep{rep}'] = 'train'
        obs.iloc[heldout, obs.columns.get_loc(f'rep{rep}')] = 'heldout'
    obs.to_csv(splits_path(dataset, args.inputs_dir))
    print(f'{dataset}: splits saved ({len(obs)} nuclei)', flush=True)

print('prepare_inputs: done', flush=True)
