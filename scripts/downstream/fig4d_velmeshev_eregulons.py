"""
Recompute the Fig. 4d eRegulon cell scores (Velmeshev SCENIC+ eRegulons, e.g. DLX5, POU2F1) for the published Cortex_Velmeshev
nuclei, following the Cortex_Velmeshev path of scripts/scenicplus_post_hoc.py (the saved SCENIC+ object is truncated).

Published recipe, reproduced: RNA (rna_9584_by_66620) and ATAC (atac_9584_by_66620) of the published ECLARE nuclei; ATAC
nuclei renamed to their OT partner (Cell_ID_OT of the published embedding); stored cisTopic model
($OUTPATH/cistopic_obj_Cortex_Velmeshev.pkl); SCENIC+ object in multiome mode; eRegulon AUC (gene-based on RNA rows,
region-based on ATAC rows, mapped back to the ATAC nucleus names); z-score across eRegulons within each nucleus; eRegulons of
the same TF merged by their 25th percentile. Each nucleus's score depends on its own profile only, so the scores can be shown on
any embedding of the same nuclei.

Run in the scenicplus environment:
  ~/.conda/envs/scenicplus/bin/python fig4d_velmeshev_eregulons.py -> $OUTPATH/downstream/dev_velmeshev/fig4a/eregulon_scores.csv
"""
import os
import sys
import pickle
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import anndata as ad
import scipy.stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
## scenicplus_post_hoc.py runs analysis code at module level after its main block, so only its definitions are loaded
_src = open(os.path.join(ROOT, 'scenicplus_post_hoc.py')).read()
_cut = _src.index('if __name__ == "__main__":')
_ns = {'__name__': 'scenicplus_post_hoc_defs'}
exec(compile(_src[:_cut], 'scenicplus_post_hoc.py', 'exec'), _ns)
SCENICPlusDownstreamAnalyzer, load_data = _ns['SCENICPlusDownstreamAnalyzer'], _ns['load_data']


def load_velmeshev(datapath, valid_cell_ids):
    """load_data of scenicplus_post_hoc.py for Cortex_Velmeshev; the files now sit directly in data/Cortex_Velmeshev/."""
    d = os.path.join(datapath, 'Cortex_Velmeshev')
    rna = ad.read_h5ad(os.path.join(d, 'rna_9584_by_66620.h5ad'), backed='r')
    atac = ad.read_h5ad(os.path.join(d, 'atac_9584_by_66620.h5ad'), backed='r')
    rna = rna[rna.obs_names.isin(valid_cell_ids)].to_memory()
    atac = atac[atac.obs_names.isin(valid_cell_ids)].to_memory()
    fmt = lambda idx: idx.str.split('[:|-]', expand=True).to_frame().apply(lambda x: f'{x[0]}:{x[1]}-{x[2]}', axis=1).reset_index(drop=True).values
    atac.var_names = pd.Index(fmt(atac.var_names)).astype(str)
    if atac.raw is not None:
        atac.raw.var.index = pd.Index(fmt(atac.raw.var.index)).astype(str)
    return rna, atac


def main():
    outpath, datapath = os.environ['OUTPATH'], os.environ['DATAPATH']
    out = os.path.join(outpath, 'downstream', 'dev_velmeshev', 'fig4a'); os.makedirs(out, exist_ok=True)
    eclare_adata = ad.read_h5ad(os.path.join(outpath, 'dev_post_hoc_results', 'subsampled_eclare_adata_Cortex_Velmeshev.h5ad'))
    rna, atac = load_velmeshev(datapath, eclare_adata.obs_names.tolist())
    atac.obs = atac.obs.merge(eclare_adata.obs[['Cell_ID_OT']], left_index=True, right_index=True)
    atac.obs = atac.obs.reset_index().set_index('Cell_ID_OT')
    atac = atac[~atac.obs_names.duplicated()].copy()
    rna = rna[rna.obs_names.isin(atac.obs_names)]
    print('RNA', rna.n_obs, 'ATAC', atac.n_obs, flush=True)
    with open(os.path.join(outpath, 'cistopic_obj_Cortex_Velmeshev.pkl'), 'rb') as f:
        cistopic_obj = pickle.load(f)
    print('cisTopic cells', len(cistopic_obj.cell_names), 'shared with RNA',
          len(set(c.split('___')[0] for c in cistopic_obj.cell_names) & set(rna.obs_names)), flush=True)
    rna.obs_names = rna.obs_names + '___cisTopic'

    an = SCENICPlusDownstreamAnalyzer(os.path.join(datapath, 'science.adf0834_data_s3.xlsx'), 'SCENIC_plus_results')
    assert an.load_excel_data() and an.parse_eRegulons_from_excel() and an.create_eRegulon_objects()
    an.create_scenicplus_object(rna, cistopic_obj, key_to_group_by=None)
    an.register_eRegulons()
    an.score_eRegulons_wrapper(binarize=False, compute_rss=False)

    eregR = an.scplus_obj.uns['eRegulon_AUC']['Region_based']; eregG = an.scplus_obj.uns['eRegulon_AUC']['Gene_based']
    eregR = eregR.loc[:, ~np.all(eregR > 0, 0)]; eregG = eregG.loc[:, ~np.all(eregG > 0, 0)]
    eregR.index = eregR.index.str.replace('___cisTopic', ''); eregG.index = eregG.index.str.replace('___cisTopic', '')
    mapper = dict(zip(eclare_adata.obs['Cell_ID_OT'], eclare_adata.obs_names))
    eregR.index = eregR.index.map(mapper)
    eregG.columns = eregG.columns.str.split('_(', regex=False).str[0]; eregR.columns = eregR.columns.str.split('_(', regex=False).str[0]
    eregG = eregG.loc[:, ~eregG.columns.duplicated()]; eregR = eregR.loc[:, ~eregR.columns.duplicated()]
    ereg = pd.concat([eregG.assign(score_modality='RNA'), eregR.assign(score_modality='ATAC')], axis=0)
    mod = ereg.pop('score_modality')
    merged = ereg.T.groupby(level=0).sum().T
    z = pd.DataFrame(scipy.stats.zscore(merged, axis=1), index=merged.index, columns=merged.columns)
    tf = z.T.groupby(z.columns.str.split('_').str[0]).quantile(0.25).T
    tf['score_modality'] = mod.values
    tf.index.name = 'nucleus'
    tf.to_csv(os.path.join(out, 'eregulon_scores.csv'))
    print(tf[['DLX5', 'POU2F1', 'score_modality']].describe(include='all'), flush=True)


if __name__ == '__main__':
    main()
