"""
Fig. 4 under consensus OT: trajectory metrics of the new-regime ECLARE students by OT rule (argmax = current code, consensus,
LOSO-weighted consensus; 3 seeds each), with the published DPT recipe (15-NN, centroid root) and the tip root (15 and 50 neighbours),
applied identically to every embedding (fig4_sensitivity.trajectory_variant), plus within-cell-type correlations
(fig4a_new_regime.shortcut_rows). References: published ECLARE (stored embedding), scJoint and GLUE (stored, shared nuclei).
Latents: $OUTPATH/downstream/dev_velmeshev/<arm>_latents.npy (written by dev_velmeshev.py; arms N, N1, N2 = dvnew0-2,
C0-2 = dvcon0-2, L0-2 = dvlos0-2).

  python fig4_consensus.py  -> $OUTPATH/downstream/dev_velmeshev/consensus/{metrics.csv, summary.csv}
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import anndata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env
from dev_velmeshev import published_nuclei, metrics
from fig4a_new_regime import shortcut_rows
from fig4_sensitivity import trajectory_variant

warnings.filterwarnings('ignore')
ARMS = {'argmax (current code)': ['N', 'N1', 'N2'], 'consensus OT': ['C0', 'C1', 'C2'], 'consensus OT, LOSO weights': ['L0', 'L1', 'L2'],
        'consensus OT, dropout 0.3 + clean MMD': ['K'], 'consensus OT, LOSO weights, dropout 0.3 + clean MMD': ['KL', 'KL1', 'KL2'],
        'same, 30 training epochs': ['KL30_0', 'KL30_1', 'KL30_2'],
        'harness student (dropout 0.3 + clean MMD), 10 epochs': ['H10', 'H10_1', 'H10_2'], 'harness student (dropout 0.3 + clean MMD), 30 epochs': ['H30', 'H30_1', 'H30_2'],
        'harness student (no dropout), 30 epochs': ['H30p0', 'H30p0_1', 'H30p0_2'], 'harness student (no dropout), 10 epochs': ['H10p0', 'H10p0_1', 'H10p0_2']}
SETTINGS = [(15, 'centroid'), (15, 'tip'), (50, 'tip'), (15, 'junction'), (15, 'midpoint')]


def main():
    _, outpath, _ = setup_env()
    base = os.path.join(outpath, 'downstream', 'dev_velmeshev'); out = os.path.join(base, 'consensus')
    os.makedirs(out, exist_ok=True)
    ref = published_nuclei()
    stored = {b: anndata.read_h5ad(os.path.join(outpath, 'dev_post_hoc_results', f'{b}_adata.h5ad')) for b in ['scJoint', 'glue']}
    shared = ref.obs_names.intersection(stored['scJoint'].obs_names).intersection(stored['glue'].obs_names)
    emb = {('published ECLARE', 'P'): (ref.X, ref.obs)}
    for b, name in [('scJoint', 'scJoint (shared nuclei)'), ('glue', 'GLUE (shared nuclei)')]:
        ## reference labels (the stored objects have no sub cell type for ATAC nuclei); rows cached in metrics.csv before 2026-11-22 used
        ## the stored labels for scJoint / GLUE (cell-type NMI / ARI not comparable; DPT correlations unaffected) -> see fig4c_final.py
        s = stored[b][shared]; o = ref.obs.loc[shared].copy()
        emb[(name, b)] = (s.X, o)
    for rule, arms in ARMS.items():
        for arm in arms:
            f = os.path.join(base, f'{arm}_latents.npy')
            if os.path.exists(f):
                emb[(rule, arm)] = (np.load(f), ref.obs)
    sc_obs = ref.obs[['sub_cell_type', 'Lineage', 'Age_Range', 'ordinal_pseudotime']].copy(); sc_obs['sub_cell_type'] = sc_obs['sub_cell_type'].astype(str)
    rows = []
    fpath = os.path.join(out, 'metrics.csv')
    done = pd.read_csv(fpath) if os.path.exists(fpath) else pd.DataFrame(columns=['arm', 'n_neighbors', 'root'])
    for (rule, arm), (X, obs) in emb.items():
        for k, root in SETTINGS:
            prev = done[(done.arm == arm) & (done.n_neighbors == k) & (done.root == root)]
            if len(prev):
                rows.append(prev.iloc[0].to_dict()); continue
            ad = trajectory_variant(X, obs, k, root)
            m = metrics(ad, n_boot=100)
            w, _ = shortcut_rows(arm, sc_obs.loc[obs.index], ad.obs['dpt_pseudotime'])
            rows.append(dict(rule=rule, arm=arm, n_neighbors=k, root=root, **{c: v for c, v in m.items() if not c.endswith('_ci')},
                             within_celltype_ordinal=w['rho_ordinal_pseudotime_within_celltype'],
                             within_celltype_age=w['rho_age_rank_within_celltype']))
            print(rule, arm, k, root, f"ord {m['spearman_ordinal']:.3f} age {m['spearman_age']:.3f} ilisi {m['ilisi_modality']:.3f}", flush=True)
            pd.DataFrame(rows).to_csv(fpath, index=False)
    res = pd.DataFrame(rows); res.to_csv(fpath, index=False)
    cols = ['spearman_ordinal', 'spearman_age', 'within_celltype_ordinal', 'within_celltype_age', 'ilisi_modality', 'clisi_lineage',
            'nmi_sub_cell_type', 'ari_sub_cell_type', 'nmi_Age_Range', 'ari_Age_Range']
    summ = res.groupby(['rule', 'n_neighbors', 'root'], sort=False)[cols].agg(['mean', 'min', 'max', 'count'])
    summ.to_csv(os.path.join(out, 'summary.csv'))
    pd.set_option('display.width', 250)
    print(res.groupby(['rule', 'n_neighbors', 'root'], sort=False)[cols].mean().round(3).to_string())


if __name__ == '__main__':
    main()
