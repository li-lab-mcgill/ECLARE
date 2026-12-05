"""
Co-embedding of developmental (PFC_Zhu) and MDD excitatory neurons (manuscript Fig. 5b-e), re-evaluated for any
KD-CLIP student trained on MDD with the PFC_Zhu developmental teacher.

All embeddings are evaluated on the nuclei of the published co-embedding
($OUTPATH/dev_post_hoc_results/source_target_adata_PFC_Zhu_MDD.h5ad: PFC_Zhu RG / IPC / EN-fetal-early / EN-fetal-late / EN,
and MDD ExN nuclei balanced over donor age and condition). Their ordinal (CORAL) pseudotime is taken from that file: it is
computed from the raw features and does not depend on the student.

Recipe (scripts/developmental_post_hoc.py, paga_analysis with cell_group_key='ClustersMapped', parameters of the stored
published graph): PCA (30 components), number of PCs explaining 66% of the variance, 200-NN graph, Leiden (resolution 0.6);
developmental label of each MDD nucleus = majority label of its 10 nearest PFC_Zhu neighbours in the graph
(cross_batch_graph_neighbors_with_summary). Outputs per embedding:
  - mixing: share of the 30 nearest neighbours of MDD nuclei from the other modality, and from PFC_Zhu
  - agreement with the published co-embedding: imputed labels, Leiden partition (ARI) of the MDD nuclei
  - Fig. 5c: mean developmental-neighbour pseudotime per imputed label and condition
  - Fig. 5e (cluster level, as published): per Leiden cluster, case - control difference in ordinal pseudotime of female
    MDD nuclei per modality; inverse-variance weighted mean over clusters with HAC (Newey-West, 1 lag) SE, clusters
    ordered by mean pseudotime (all clusters; for the stored published graph also the two published branches)
  - donor level (embedding-free, donor-level inference): per-donor mean ordinal pseudotime, case vs control (Welch t-test, Mann-Whitney)

  python dev_mdd.py --students P:kd_clip_mdd_07185908:MDD/PFC_Zhu:0 N:kd_clip_mdd_dmnew0:MDD/PFC_Zhu:0
Outputs: $OUTPATH/downstream/dev_mdd/
"""
import os
import sys
import json
import argparse
import warnings

os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['MKL_THREADING_LAYER'] = 'GNU'   # see mdd_grn.py
os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import anndata
import scanpy as sc
from collections import Counter
from scipy.stats import norm, ttest_ind, mannwhitneyu, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env, load_student, embed

DEV_TYPES = ['RG', 'IPC', 'EN-fetal-early', 'EN-fetal-late', 'EN']
PUBLISHED_PATHS = {'L46': ['5', '1', '6', '4', '7', '0'], 'L23': ['5', '3', '11', '10', '9', '8']}  # Leiden ids of the stored published graph


def load_reference():
    _, outpath, datapath = setup_env()
    ref = anndata.read_h5ad(os.path.join(outpath, 'dev_post_hoc_results', 'source_target_adata_PFC_Zhu_MDD.h5ad'))
    obs = ref.obs.copy()
    obs['Sex'] = np.nan; obs['donor'] = np.nan
    for m, sex_key, subj_key in [('RNA', 'Sex', 'OriginalSub'), ('ATAC', 'sex', 'BrainID')]:
        names = obs.index[(obs['source_or_target'] == 'target') & (obs['modality'] == m)]
        ad = anndata.read_h5ad(os.path.join(datapath, 'mdd_data', f'{m.lower()}_6816_by_55284_aligned_source_PFC_Zhu.h5ad'), backed='r')
        o = ad.obs.loc[names]
        obs.loc[names, 'Sex'] = o[sex_key].astype(str).str.lower().values
        obs.loc[names, 'donor'] = o[subj_key].astype(str).values
    ref.obs = obs
    return ref


def raw_features(ref):
    """Raw input features of the reference nuclei, in reference order, per (source_or_target, modality)."""
    _, _, datapath = setup_env()
    files = {('source', 'RNA'): 'PFC_Zhu/rna_6816_by_55284_aligned_target_MDD.h5ad', ('source', 'ATAC'): 'PFC_Zhu/atac_6816_by_55284_aligned_target_MDD.h5ad',
             ('target', 'RNA'): 'mdd_data/rna_6816_by_55284_aligned_source_PFC_Zhu.h5ad', ('target', 'ATAC'): 'mdd_data/atac_6816_by_55284_aligned_source_PFC_Zhu.h5ad'}
    out = {}
    for (st, m), f in files.items():
        mask = ((ref.obs['source_or_target'] == st) & (ref.obs['modality'] == m)).values
        ad = anndata.read_h5ad(os.path.join(datapath, f), backed='r')
        idx = pd.Index(ad.obs_names).get_indexer(ref.obs_names[mask]); assert (idx >= 0).all()
        order = np.argsort(idx)
        sub = ad[idx[order]].to_memory()[np.argsort(order)]
        out[(st, m)] = (mask, sub)
    return out


def build_graph(ad, n_neighbors=200, seed=0):
    sc.pp.pca(ad, n_comps=30, random_state=seed)
    n_pcs = int(np.abs(ad.uns['pca']['variance_ratio'].cumsum() - 0.66).argmin())
    n_pcs = max(n_pcs, 2)  # degenerate (collapsed) embeddings: the first PC alone explains > 66% of the variance
    sc.pp.neighbors(ad, n_neighbors=n_neighbors, n_pcs=n_pcs, use_rep='X_pca', method='umap', random_state=seed)
    sc.tl.leiden(ad, resolution=0.6, random_state=seed)
    return n_pcs


def label_transfer(ad, k=10):
    """cross_batch_graph_neighbors_with_summary(from='target', to='source', k=10, use='distances')"""
    G = ad.obsp['distances'].tocsr()
    src = (ad.obs['source_or_target'] == 'source').values
    lab = ad.obs['ClustersMapped'].astype(str).values; pt = ad.obs['ordinal_pseudotime'].values.astype(float)
    labels, means = {}, {}
    for i in np.where(~src)[0]:
        idx, d = G[i].indices, G[i].data
        keep = src[idx]; idx, d = idx[keep], d[keep]
        if idx.size == 0:
            continue
        nn = idx[np.argsort(d)[:k]]
        labels[ad.obs_names[i]] = Counter(lab[nn]).most_common(1)[0][0]
        means[ad.obs_names[i]] = np.nanmean(pt[nn])
    return pd.Series(labels), pd.Series(means)


def hac_test(df, path, two_sided=False, maxlags=1):
    """hac_weighted_mean_test of developmental_post_hoc.py (Leiden clusters in `path` order)."""
    import statsmodels.api as sm
    g = df.groupby(['leiden', 'Condition'])['ordinal_pseudotime'].agg(mean='mean', sd='std', n='size').reset_index()
    g['se'] = g['sd'] / np.sqrt(g['n'])
    wide = g.pivot(index='leiden', columns='Condition').reindex(list(path))
    m_case, m_ctrl, se_case, se_ctrl = wide['mean']['case'], wide['mean']['control'], wide['se']['case'], wide['se']['control']
    valid = m_case.notna() & m_ctrl.notna() & se_case.notna() & se_ctrl.notna()
    d = (m_case - m_ctrl)[valid]; seD = np.sqrt(se_case ** 2 + se_ctrl ** 2)[valid]
    w = 1.0 / np.maximum(seD ** 2, 1e-12)
    fit = sm.WLS(d.values, np.ones((len(d), 1)), weights=w.values).fit().get_robustcov_results(cov_type='HAC', maxlags=maxlags, use_correction=True)
    beta, se = float(fit.params[0]), float(fit.bse[0]); z = beta / se
    zc = d / seD
    return dict(beta=beta, se=se, p_one_sided=float(norm.sf(z)), p_two_sided=float(2 * norm.sf(abs(z))), n_clusters=int(len(d)),
                n_clusters_case_gt_control=int((d > 0).sum()), n_clusters_p05_one_sided=int((norm.sf(zc) < 0.05).sum()),
                n_clusters_p05_two_sided=int((2 * norm.sf(abs(zc)) < 0.05).sum()))


def donor_level(obs):
    rows = []
    for sex in ['female', 'male']:
        for m in ['RNA', 'ATAC']:
            o = obs[(obs['source_or_target'] == 'target') & (obs['Sex'] == sex) & (obs['modality'] == m)]
            dm = o.groupby(['donor', 'Condition'], observed=True)['ordinal_pseudotime'].mean().reset_index()
            case, ctrl = dm.loc[dm['Condition'] == 'case', 'ordinal_pseudotime'], dm.loc[dm['Condition'] == 'control', 'ordinal_pseudotime']
            rows.append(dict(sex=sex, modality=m, n_case_donors=len(case), n_control_donors=len(ctrl), mean_case=case.mean(), mean_control=ctrl.mean(),
                             diff=case.mean() - ctrl.mean(), welch_p=ttest_ind(case, ctrl, equal_var=False).pvalue,
                             mannwhitney_p=mannwhitneyu(case, ctrl, alternative='two-sided').pvalue,
                             nucleus_level_welch_p=ttest_ind(o.loc[o['Condition'] == 'case', 'ordinal_pseudotime'], o.loc[o['Condition'] == 'control', 'ordinal_pseudotime'], equal_var=False).pvalue))
    return pd.DataFrame(rows)


def evaluate(name, ad, ref, out_dir, published=False):
    res = dict(name=name)
    if not published:
        res['n_pcs'] = build_graph(ad)
    tgt = (ad.obs['source_or_target'] == 'target').values
    ## mixing of MDD nuclei (30 nearest neighbours in PCA space used for the graph)
    from sklearn.neighbors import NearestNeighbors
    n_pcs = res.get('n_pcs', ad.uns['neighbors']['params'].get('n_pcs', 8))
    P = ad.obsm['X_pca'][:, :n_pcs]
    nn = NearestNeighbors(n_neighbors=31).fit(P).kneighbors(P[tgt], return_distance=False)[:, 1:]
    mod, st = ad.obs['modality'].values, ad.obs['source_or_target'].values
    res['mdd_mix30_modality'] = float((mod[nn] != mod[tgt][:, None]).mean())
    res['mdd_mix30_pfc_zhu'] = float((st[nn] == 'source').mean())
    ## label transfer and Fig. 5c
    labels, means = label_transfer(ad)
    o = ad.obs.loc[tgt].copy()
    o['imputed'] = labels.reindex(o.index).values; o['neighbour_pt'] = means.reindex(o.index).values
    if not published:
        res['label_agreement_with_published'] = float((o['imputed'] == ref.obs.loc[o.index, 'most_common_cluster'].astype(str)).mean())
        from sklearn.metrics import adjusted_rand_score
        res['leiden_ari_with_published'] = float(adjusted_rand_score(ref.obs.loc[o.index, 'leiden'], o['leiden']))
    tab = o.groupby(['imputed', 'Condition'], observed=True)['neighbour_pt'].mean().unstack()
    res['fig5c'] = {t: [round(tab.loc[t, 'case'], 2), round(tab.loc[t, 'control'], 2)] for t in DEV_TYPES if t in tab.index}
    res['imputed_share'] = {t: round(float((o['imputed'] == t).mean()), 3) for t in DEV_TYPES}
    typ = o['imputed'].map({t: i for i, t in enumerate(DEV_TYPES)})
    res['spearman_type_order_vs_own_pt'] = float(spearmanr(typ, o['ordinal_pseudotime'], nan_policy='omit')[0])
    ## Fig. 5e, cluster level: female MDD nuclei per modality, all clusters ordered by mean pseudotime
    for sex in ['female', 'male']:
        for m in ['RNA', 'ATAC']:
            df = o[(o['Sex'] == sex) & (o['modality'] == m)]
            path = df.groupby('leiden', observed=True)['ordinal_pseudotime'].mean().sort_values().index.astype(str).tolist()
            df = df.assign(leiden=df['leiden'].astype(str))
            r = hac_test(df, path)
            res[f'cluster_{sex}_{m}'] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
            if published:
                for br, pth in PUBLISHED_PATHS.items():
                    rb = hac_test(df, pth)
                    res[f'branch_{br}_{sex}_{m}'] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rb.items()}
    o[['leiden', 'imputed', 'neighbour_pt']].to_csv(os.path.join(out_dir, f'{name}_target.csv.gz'))
    print(json.dumps(res), flush=True)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--students', nargs='*', default=[], help='<name>:<student spec> (see common.load_student), embedded in eval mode')
    p.add_argument('--dropout_students', nargs='*', default=[], help='<name>:<student spec>, embedded with dropout on (seeded)')
    p.add_argument('--seeds', nargs='+', type=int, default=[0])
    p.add_argument('--tag', default='', help='suffix of the summary file (summary<_tag>.json)')
    a = p.parse_args()
    _, outpath, _ = setup_env()
    out_dir = os.path.join(outpath, 'downstream', 'dev_mdd'); os.makedirs(out_dir, exist_ok=True)

    ref = load_reference()
    donor = donor_level(ref.obs); donor.to_csv(os.path.join(out_dir, 'donor_level.csv'), index=False)
    print(donor.to_string(float_format=lambda x: f'{x:.4g}'), flush=True)

    results = [evaluate('published_stored', ref.copy(), ref, out_dir, published=True)]
    feats = raw_features(ref)
    for spec_list, dropout in [(a.students, False), (a.dropout_students, True)]:
        for item in spec_list:
            name, spec = item.split(':', 1)
            model, info = load_student(spec)
            for seed in (a.seeds if dropout else [0]):
                X = None
                for (st, m), (mask, sub) in feats.items():
                    z, _ = embed(model, sub if m == 'RNA' else None, sub if m == 'ATAC' else None, dropout=dropout, seed=seed + (0 if m == 'RNA' else 1) + (0 if st == 'source' else 2))
                    z = z if m == 'RNA' else _
                    if X is None:
                        X = np.zeros((ref.n_obs, z.shape[1]), dtype=np.float32)
                    X[mask] = z.numpy()
                ad = anndata.AnnData(X=X, obs=ref.obs[['ClustersMapped', 'modality', 'ordinal_pseudotime', 'source_or_target', 'Condition', 'Sex', 'donor']].copy())
                nm = name + (f'_dropout_s{seed}' if dropout else '')
                if name.startswith('P'):
                    cos = (X * (ref.X / np.linalg.norm(ref.X, axis=1, keepdims=True))).sum(1)
                    print(f'{nm}: cosine to stored published embedding: median {np.nanmedian(cos):.3f}', flush=True)
                results.append(evaluate(nm, ad, ref, out_dir))
                results[-1]['spec'] = spec
    with open(os.path.join(out_dir, f'summary{"_" + a.tag if a.tag else ""}.json'), 'w') as f:
        json.dump(results, f, indent=1)


if __name__ == '__main__':
    main()
