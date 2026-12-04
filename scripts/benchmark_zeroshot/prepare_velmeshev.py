"""
Inputs of the harness version of the Fig. 4 students (user request 2026-11-29: Fig. 4 retrained with the harness code, like Figs 2-3), in addition
to prepare_inputs.py / prepare_native.py. Idempotent; existing inputs are not touched.
  raw/Cortex_Velmeshev_{rna,atac}.h5ad  raw counts of the 709,372 RNA and 284,907 ATAC nuclei on the published student features (9584 genes x
                                         66620 peaks of data/Cortex_Velmeshev/*_9584_by_66620.h5ad, layers['counts']; same nuclei and order,
                                         original barcodes). obs: cell_type = Lineage, donor = Individual
  raw/PFC_V1_Wang_{rna,atac}.h5ad        raw counts (atlas .raw) of the 232,328 paired nuclei of the second Fig. 4 teacher source, protein-coding
                                         genes / peaks restricted to those shared with Cortex_Velmeshev (disk space); peaks named chr:start-end.
                                         obs: cell_type = type (labels of the aligned files), donor = dataset (38 samples)
  features/<S>__to__Cortex_Velmeshev.*   shared features of PFC_Zhu / PFC_V1_Wang and Cortex_Velmeshev (retain_feature_overlap, as for MDD)
  splits/PFC_V1_Wang.csv                 per replicate: 5000 'heldout' nuclei (stratified by cell type), others 'train'
  splits/Cortex_Velmeshev_{rna,atac}.csv per replicate: 5000 'eval' nuclei per modality (stratified by lineage, seed r), all others 'train'
                                         (unpaired target, every non-evaluation nucleus is a training nucleus: maximal nuclei)
  python prepare_velmeshev.py
"""
import os
import sys
from argparse import ArgumentParser

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from io_utils import REPLICATE_SEEDS, N_HELDOUT, INPUTS_DIR, DATAPATH, raw_path, features_prefix, splits_path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import h5py
from sklearn.model_selection import StratifiedShuffleSplit

from eclare.setup_utils import retain_feature_overlap, get_protein_coding_genes

parser = ArgumentParser()
parser.add_argument('--inputs_dir', default=INPUTS_DIR)
args = parser.parse_args()
TARGET = 'Cortex_Velmeshev'
VEL = os.path.join(DATAPATH, 'Cortex_Velmeshev')
WANG = os.path.join(DATAPATH, 'PFC_V1_Wang')
for sub in ['raw', 'features', 'splits']:
    os.makedirs(os.path.join(args.inputs_dir, sub), exist_ok=True)


def read_csr_chunks(group, n_rows, cols=None, chunk=20000):
    """CSR h5ad group (X or a layer) read in row chunks, optionally restricted to columns"""
    enc = group.attrs.get('encoding-type', 'csr_matrix'); enc = enc.decode() if isinstance(enc, bytes) else enc
    if enc == 'csc_matrix':  # stored column-wise: read whole, convert (peak counts of Velmeshev ATAC)
        shape = tuple(int(x) for x in group.attrs['shape'])
        X = sp.csc_matrix((group['data'][:], group['indices'][:], group['indptr'][:]), shape=shape).tocsr()
        print(f'    read CSC {shape}, {X.nnz / 1e9:.2f}e9 non-zeros', flush=True)
        return (X[:, cols] if cols is not None else X).astype(np.float32)
    indptr = group['indptr'][:]
    n_cols = int(group.attrs['shape'][1])
    out = []
    for start in range(0, n_rows, chunk):
        stop = min(start + chunk, n_rows)
        lo, hi = indptr[start], indptr[stop]
        block = sp.csr_matrix((group['data'][lo:hi], group['indices'][lo:hi], indptr[start:stop + 1] - lo), shape=(stop - start, n_cols))
        out.append(block[:, cols] if cols is not None else block)
        print(f'    rows {stop}/{n_rows}', flush=True) if (start // chunk) % 10 == 0 else None
    return sp.vstack(out).tocsr().astype(np.float32)


def names_only(names):
    names = pd.Index(names.astype(str))
    d = ad.AnnData(X=sp.csr_matrix((1, len(names)), dtype=np.float32), var=pd.DataFrame(index=names))
    d.var['orig_name'] = names.values
    return d


def chr_names(names):
    return pd.Index(pd.Series(names.astype(str)).str.replace(r'^([^-:]+)[-:](\d+)-(\d+)$', r'\1:\2-\3', regex=True))


## ---- Cortex_Velmeshev raw counts (published student features)
for m in ['rna', 'atac']:
    path = raw_path(TARGET, m, args.inputs_dir)
    if os.path.exists(path):
        print(f'{TARGET} {m}: exists', flush=True); continue
    src = os.path.join(VEL, f'{m}_9584_by_66620.h5ad')
    a = ad.read_h5ad(src, backed='r')
    obs = pd.DataFrame({'cell_type': a.obs['Lineage'].astype(str).values, 'donor': a.obs['Individual'].astype(str).values}, index=a.obs_names.astype(str))
    var = pd.DataFrame(index=a.var_names.astype(str)); n = a.n_obs; a.file.close()
    with h5py.File(src, 'r') as f:
        X = read_csr_chunks(f['layers/counts'], n)
    assert np.allclose(X.data, np.round(X.data)), 'counts layer is not integer'
    out = ad.AnnData(X=X, obs=obs, var=var)
    out.write_h5ad(path, compression='gzip'); print(f'{TARGET} {m}: {out.shape} saved ({X.nnz / 1e9:.2f}e9 non-zeros)', flush=True)
    del out, X

## ---- shared features: PFC_Zhu / PFC_V1_Wang -> Cortex_Velmeshev
def feat_names(path):
    a = ad.read_h5ad(path, backed='r'); n = a.var_names.astype(str).copy(); a.file.close(); return n

t_rna_n, t_atac_n = feat_names(raw_path(TARGET, 'rna', args.inputs_dir)), feat_names(raw_path(TARGET, 'atac', args.inputs_dir))
wang_rna = ad.read_h5ad(os.path.join(WANG, 'snMultiome_atlas_RNA.h5ad'), backed='r')
wang_atac = ad.read_h5ad(os.path.join(WANG, 'snMultiome_atlas_ATAC.h5ad'), backed='r')
wang_names = {'rna': wang_rna.raw.var_names.astype(str), 'atac': chr_names(wang_atac.raw.var_names)}
for source in ['PFC_Zhu', 'PFC_V1_Wang']:
    prefix = features_prefix(source, TARGET, args.inputs_dir)
    if os.path.exists(prefix + '.peaks.tsv') and os.path.exists(prefix + '.genes.txt'):
        continue
    if source == 'PFC_V1_Wang':
        dummy = ad.AnnData(X=sp.csr_matrix((1, len(wang_names['rna'])), dtype=np.float32), var=pd.DataFrame(index=wang_names['rna']))
        pc = get_protein_coding_genes(dummy)
        s_rna_n, s_atac_n = pc.var_names.astype(str), wang_names['atac']
    else:
        s_rna_n, s_atac_n = feat_names(raw_path(source, 'rna', args.inputs_dir)), feat_names(raw_path(source, 'atac', args.inputs_dir))
    s_rna, t_rna, s_atac, t_atac, _, _ = retain_feature_overlap(None, names_only(s_rna_n), names_only(t_rna_n), names_only(s_atac_n), names_only(t_atac_n),
                                                                None, None, None, None, return_type='data')
    pd.Series(t_rna.var_names).to_csv(prefix + '.genes.txt', index=False, header=False)
    pd.DataFrame({'target_peak': t_atac.var_names, 'source_peak': s_atac.var['orig_name'].values}).to_csv(prefix + '.peaks.tsv', sep='\t', index=False)
    print(f'features {source} -> {TARGET}: {t_rna.n_vars} genes, {t_atac.n_vars} peaks', flush=True)

## ---- PFC_V1_Wang raw counts (atlas .raw), restricted to the features shared with Cortex_Velmeshev
if not all(os.path.exists(raw_path('PFC_V1_Wang', m, args.inputs_dir)) for m in ['rna', 'atac']):
    genes = pd.read_csv(features_prefix('PFC_V1_Wang', TARGET, args.inputs_dir) + '.genes.txt', header=None)[0].astype(str).values
    peaks = pd.read_csv(features_prefix('PFC_V1_Wang', TARGET, args.inputs_dir) + '.peaks.tsv', sep='\t')['source_peak'].astype(str).values
    al = ad.read_h5ad(os.path.join(WANG, 'rna_6124_by_19914_aligned_target_Cortex_Velmeshev.h5ad'), backed='r')
    meta = pd.DataFrame({'cell_type': al.obs['type'].astype(str).values, 'donor': wang_rna.obs['dataset'].astype(str).reindex(al.obs_names).values}, index=al.obs_names.astype(str))
    al.file.close()
    barcodes = wang_rna.obs_names.astype(str)
    assert set(meta.index) == set(barcodes) and (wang_atac.obs_names.astype(str) == barcodes).all()
    meta = meta.loc[barcodes]
    for m, names, want, a in [('rna', wang_names['rna'], genes, wang_rna), ('atac', wang_names['atac'], peaks, wang_atac)]:
        cols = pd.Index(names).get_indexer(pd.Index(want))
        assert (cols >= 0).all(), f'{m}: {int((cols < 0).sum())} shared features missing from the atlas'
        order = np.argsort(cols); cs = cols[order]
        blocks = []
        for i in range(0, a.n_obs, 20000):
            blocks.append(sp.csr_matrix(a.raw.X[i:i + 20000])[:, cs])
            print(f'    Wang {m} rows {min(i + 20000, a.n_obs)}/{a.n_obs}', flush=True)
        X = sp.vstack(blocks).tocsr().astype(np.float32)
        X = X[:, np.argsort(order)]  # back to the order of `want`
        assert np.allclose(X.data, np.round(X.data))
        out = ad.AnnData(X=X, obs=meta.copy(), var=pd.DataFrame(index=pd.Index(want)))
        assert not out.var_names.duplicated().any()
        out.write_h5ad(raw_path('PFC_V1_Wang', m, args.inputs_dir), compression='gzip'); print(f'PFC_V1_Wang {m}: {out.shape} saved', flush=True)
        del out, X, blocks
wang_rna.file.close(); wang_atac.file.close()

## ---- splits
if not os.path.exists(splits_path('PFC_V1_Wang', args.inputs_dir)):
    a = ad.read_h5ad(raw_path('PFC_V1_Wang', 'rna', args.inputs_dir), backed='r'); obs = a.obs[['cell_type', 'donor']].copy(); a.file.close()
    obs.index.name = 'barcode'
    vc = obs['cell_type'].value_counts(); rare = obs['cell_type'].isin(vc[vc < 2].index).values
    for rep, seed in REPLICATE_SEEDS.items():
        idx = np.where(~rare)[0]
        _, ho = next(StratifiedShuffleSplit(n_splits=1, test_size=N_HELDOUT, random_state=seed).split(np.zeros(len(idx)), obs['cell_type'].values[idx]))
        obs[f'rep{rep}'] = 'train'; obs.iloc[idx[ho], obs.columns.get_loc(f'rep{rep}')] = 'heldout'
    obs.to_csv(splits_path('PFC_V1_Wang', args.inputs_dir)); print('PFC_V1_Wang splits saved', len(obs), flush=True)
for m in ['rna', 'atac']:
    path = os.path.join(args.inputs_dir, 'splits', f'{TARGET}_{m}.csv')
    if os.path.exists(path):
        continue
    a = ad.read_h5ad(raw_path(TARGET, m, args.inputs_dir), backed='r'); obs = a.obs[['cell_type', 'donor']].copy(); a.file.close()
    obs.index.name = 'barcode'
    vc = obs['cell_type'].value_counts(); rare = obs['cell_type'].isin(vc[vc < 2].index).values
    for rep, seed in REPLICATE_SEEDS.items():
        idx = np.where(~rare)[0]
        _, ev = next(StratifiedShuffleSplit(n_splits=1, test_size=N_HELDOUT, random_state=seed).split(np.zeros(len(idx)), obs['cell_type'].values[idx]))
        obs[f'rep{rep}'] = 'train'; obs.iloc[idx[ev], obs.columns.get_loc(f'rep{rep}')] = 'eval'
    obs.to_csv(path); print(f'{TARGET} {m} splits saved', obs['rep0'].value_counts().to_dict(), flush=True)
print('prepare_velmeshev: done', flush=True)
