"""
MDD snRNA-seq / snATAC-seq data for the GRN analysis (Fig. 3), prepared as in scripts/enrichment_analyses.py:
mdd_data/{rna,atac}_17563_by_100000.h5ad, subjects labelled case_<id> / control_<id>, nuclei grouped by
sex x cell type x condition and restricted to the subjects present in both modalities.

The nuclei of each group (at most `cutoff` per modality, drawn as in eclare.post_hoc_utils.differential_grn_analysis)
do not depend on the student model, so they are written once to $OUTPATH/downstream/mdd_grn/_groups/<sex_match>/ and
shared by all runs of the pipeline.

sex_match
  'exact'      nuclei whose sex label equals the group's sex
  'substring'  nuclei whose sex label contains the group's sex as a substring (the selection of the analyses of the
               manuscript: the 'female' groups are identical to 'exact', the 'male' groups also hold the female nuclei)
"""
import os
import numpy as np
import pandas as pd
import anndata
from sklearn.model_selection import StratifiedShuffleSplit

from common import setup_env

KEYS = dict(
    rna_celltype='ClustersMapped', atac_celltype='ClustersMapped',
    rna_condition='Condition', atac_condition='condition',
    rna_subject='OriginalSub', atac_subject='BrainID',
    rna_sex='Sex', atac_sex='sex',
    rna_batch='Batch', atac_batch='batch',
)
GENES_BY_PEAKS = '17563_by_100000'
SEXES = ['female', 'male']
CELLTYPES = ['Ast', 'End', 'ExN', 'InN', 'Mic', 'OPC', 'Oli']
CONDITIONS = ['Case', 'Control']
UNITS = [(s, c, k) for s in SEXES for c in CELLTYPES for k in CONDITIONS]


def unit_name(sex, celltype, condition):
    return f'{sex}_{celltype}_{condition}'


def load_mdd(decimate=1):
    """Full MDD data in memory (without the large .raw of the ATAC file). Returns (mdd_rna, mdd_atac, overlapping_subjects)."""
    from eclare.setup_utils import read_h5ad_without_raw
    _, _, datapath = setup_env()
    src = os.path.join(datapath, 'mdd_data')
    mdd_rna = read_h5ad_without_raw(os.path.join(src, f'rna_{GENES_BY_PEAKS}.h5ad'))
    mdd_atac = read_h5ad_without_raw(os.path.join(src, f'atac_{GENES_BY_PEAKS}.h5ad'))
    if decimate > 1:  # every n-th nucleus (quick tests)
        mdd_rna, mdd_atac = mdd_rna[::decimate].copy(), mdd_atac[::decimate].copy()

    ## prepend subject label with 'case_' or 'control_' (as in enrichment_analyses.py)
    for ad, subj, cond in [(mdd_rna, KEYS['rna_subject'], KEYS['rna_condition']), (mdd_atac, KEYS['atac_subject'], KEYS['atac_condition'])]:
        prefix = ad.obs[cond].astype(str).map({'Case': 'case_', 'Control': 'control_'})
        ad.obs[subj] = (prefix + ad.obs[subj].astype(str)).values

    overlapping_subjects = np.intersect1d(mdd_rna.obs[KEYS['rna_subject']], mdd_atac.obs[KEYS['atac_subject']])
    return mdd_rna, mdd_atac, overlapping_subjects


def group_indices(mdd_rna, mdd_atac, sex, celltype, condition, overlapping_subjects, sex_match='exact', cutoff=10000):
    """Row indices of the nuclei of one sex x cell type x condition group (order as in differential_grn_analysis)."""
    K = KEYS

    def is_sex(labels):
        labels = labels.str.lower()
        return labels.str.contains(sex.lower()) if sex_match == 'substring' else (labels == sex.lower())

    rna_idx = (mdd_rna.obs[K['rna_celltype']].str.startswith(celltype) & mdd_rna.obs[K['rna_condition']].str.startswith(condition)
               & is_sex(mdd_rna.obs[K['rna_sex']]) & mdd_rna.obs[K['rna_subject']].isin(overlapping_subjects)).values.nonzero()[0]
    atac_idx = (mdd_atac.obs[K['atac_celltype']].str.startswith(celltype) & mdd_atac.obs[K['atac_condition']].str.startswith(condition)
                & is_sex(mdd_atac.obs[K['atac_sex']]) & mdd_atac.obs[K['atac_subject']].isin(overlapping_subjects)).values.nonzero()[0]

    ## at most `cutoff` nuclei per modality
    if len(rna_idx) > cutoff:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=cutoff, random_state=42)
        _, sampled = next(sss.split(rna_idx, mdd_rna.obs[K['rna_celltype']].iloc[rna_idx]))
        rna_idx = rna_idx[sampled]
    if len(atac_idx) > cutoff:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=cutoff, random_state=42)
        _, sampled = next(sss.split(atac_idx, mdd_atac.obs[K['atac_celltype']].iloc[atac_idx]))
        atac_idx = atac_idx[sampled]
    return rna_idx, atac_idx


def groups_dir(sex_match):
    _, outpath, _ = setup_env()
    return os.path.join(outpath, 'downstream', 'mdd_grn', '_groups', sex_match)


def prepare_groups(sex_match='exact', cutoff=10000, data=None):
    """Write the nuclei of every group to disk, once. Returns a table of group sizes."""
    gdir = groups_dir(sex_match)
    sizes_path = os.path.join(gdir, 'group_sizes.csv')
    if os.path.exists(sizes_path):
        return pd.read_csv(sizes_path, index_col=0)
    os.makedirs(gdir, exist_ok=True)
    mdd_rna, mdd_atac, overlapping_subjects = data if data is not None else load_mdd()
    other = groups_dir('exact' if sex_match == 'substring' else 'substring')
    rows = []
    for sex, celltype, condition in UNITS:
        rna_idx, atac_idx = group_indices(mdd_rna, mdd_atac, sex, celltype, condition, overlapping_subjects, sex_match=sex_match, cutoff=cutoff)
        name = unit_name(sex, celltype, condition)
        paths = [os.path.join(gdir, f'{name}_{m}.h5ad') for m in ['rna', 'atac']]
        other_paths = [os.path.join(other, f'{name}_{m}.h5ad') for m in ['rna', 'atac']]
        if sex == 'female' and all(os.path.exists(p) for p in other_paths):  # female groups are the same under both sex_match settings
            for p, o in zip(paths, other_paths):
                if not os.path.lexists(p):
                    os.symlink(o, p)
        else:
            rna_g, atac_g = mdd_rna[rna_idx].copy(), mdd_atac[atac_idx].copy()
            rna_g.obsm = {k: rna_g.obsm[k] for k in ['X_pca', 'X_UMAP_pca']}  # the only embeddings used downstream
            atac_g.obsm = {}
            rna_g.write_h5ad(paths[0]); atac_g.write_h5ad(paths[1])
        rows.append(dict(unit=name, n_rna=len(rna_idx), n_atac=len(atac_idx),
                         n_subjects_rna=mdd_rna.obs[KEYS['rna_subject']].iloc[rna_idx].nunique(), n_subjects_atac=mdd_atac.obs[KEYS['atac_subject']].iloc[atac_idx].nunique()))
        print(rows[-1], flush=True)
    sizes = pd.DataFrame(rows).set_index('unit')
    sizes.to_csv(sizes_path)
    return sizes


def load_group(sex, celltype, condition, sex_match='exact'):
    gdir, name = groups_dir(sex_match), unit_name(sex, celltype, condition)
    return anndata.read_h5ad(os.path.join(gdir, f'{name}_rna.h5ad')), anndata.read_h5ad(os.path.join(gdir, f'{name}_atac.h5ad'))


if __name__ == '__main__':
    import sys
    data = load_mdd()
    for sex_match in (sys.argv[1:] or ['substring', 'exact']):
        print(prepare_groups(sex_match, data=data).to_string())
