"""
Developmental trajectory on the unpaired Cortex_Velmeshev data (manuscript Fig. 4b-c), re-evaluated for any student model.

All embeddings are evaluated on the same nuclei: those of the published ECLARE embedding
($OUTPATH/dev_post_hoc_results/subsampled_eclare_adata_Cortex_Velmeshev.h5ad, excitatory and inhibitory lineages,
validation nuclei, balanced over lineage x age range). Their ordinal (CORAL) pseudotime is taken from that file: it is
computed from the raw features and does not depend on the student.

Recipe (scripts/developmental_post_hoc.py, paga_analysis with cell_group_key='Lineage', as stored for the published
embedding): PCA, 15-NN graph, Leiden (resolution 1), PAGA, root = nucleus closest to the centroid of the 2nd-trimester
nuclei in PCA space, diffusion map (15 components), DPT. Metrics: Spearman correlation of DPT pseudotime with the ordinal
pseudotime and with age range (bootstrap CIs over nuclei); iLISI (modality) and cLISI (lineage) on the kNN graph (scib);
NMI / ARI of Leiden clusters (resolution 0.25) with the sub cell types and age ranges.

The scJoint and GLUE embeddings of the published figure (stored, on partly different nuclei) are evaluated with the same
code on the nuclei shared with the ECLARE set.

  python dev_velmeshev.py --students P:eclare_cortex_velmeshev_04164533:Cortex_Velmeshev:0 N:eclare_cortex_velmeshev_dvnew0:Cortex_Velmeshev:0
Outputs: $OUTPATH/downstream/dev_velmeshev/
"""
import os
import sys
import json
import argparse
import warnings

## numpy's bundled OpenBLAS (eclare_env) is built with MAX_THREADS=2: more threads make LAPACK calls (SVD, PCA) hang
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
## MKL (Intel OpenMP) and scikit-learn (GNU OpenMP) are both loaded in eclare_env: without a common threading layer, LAPACK calls
## after `import scanpy` crash, hang or return 'ARPACK error 3'
os.environ['MKL_THREADING_LAYER'] = 'GNU'
os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import anndata
import scanpy as sc
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env, load_student, embed

AGE_RANGES = ['2nd trimester', '3rd trimester', '0-1 years', '1-2 years', '2-4 years', '4-10 years', '10-20 years', 'Adult']
OBS_KEEP = ['modality', 'Lineage', 'Age_Range', 'sub_cell_type', 'ordinal_pseudotime']


def published_nuclei():
    _, outpath, _ = setup_env()
    ref = anndata.read_h5ad(os.path.join(outpath, 'dev_post_hoc_results', 'subsampled_eclare_adata_Cortex_Velmeshev.h5ad'))
    return ref


def raw_features(ref):
    """Raw input features (rna/atac_9584_by_66620.h5ad) of the reference nuclei, in reference order."""
    _, _, datapath = setup_env()
    out = {}
    for m in ['RNA', 'ATAC']:
        names = ref.obs_names[ref.obs['modality'] == m]
        ad = anndata.read_h5ad(os.path.join(datapath, 'Cortex_Velmeshev', f'{m.lower()}_9584_by_66620.h5ad'), backed='r')
        idx = pd.Index(ad.obs_names).get_indexer(names)
        assert (idx >= 0).all()
        order = np.argsort(idx)
        sub = ad[idx[order]].to_memory()
        out[m] = sub[np.argsort(order)].copy()  # back to reference order
        assert (out[m].obs_names == names).all()
    return out


def trajectory(ad, seed=0):
    """paga_analysis recipe (Lineage branch) on an AnnData whose X is the embedding."""
    np.random.seed(seed)
    n_comps = min(50, ad.n_vars - 1)
    sc.pp.pca(ad, n_comps=n_comps, random_state=seed)
    sc.pp.neighbors(ad, n_neighbors=15, random_state=seed)
    sc.tl.leiden(ad, resolution=1, random_state=seed)
    sc.tl.paga(ad, groups='leiden')
    mask = (ad.obs['Age_Range'] == '2nd trimester').values
    X = ad.obsm['X_pca']
    dists = np.linalg.norm(X - X[mask].mean(0), axis=1)
    ad.uns['iroot'] = int(np.argmin(np.where(mask, dists, np.inf)))
    sc.tl.diffmap(ad, n_comps=15)
    sc.tl.dpt(ad)
    return ad


def metrics(ad, n_boot=500, seed=0):
    import scib
    from sklearn.metrics import normalized_mutual_info_score as nmi, adjusted_rand_score as ari
    out = {}
    dpt = ad.obs['dpt_pseudotime'].values
    age = pd.Categorical(ad.obs['Age_Range'], categories=AGE_RANGES, ordered=True).codes
    ordinal = ad.obs['ordinal_pseudotime'].values.astype(float)
    ok = np.isfinite(dpt)
    rng = np.random.default_rng(seed)
    for name, ref in [('spearman_ordinal', ordinal), ('spearman_age', age)]:
        r = spearmanr(dpt[ok], ref[ok])[0]
        boots = [spearmanr(dpt[ok][i], ref[ok][i])[0] for i in (rng.integers(0, ok.sum(), ok.sum()) for _ in range(n_boot))]
        out[name] = r; out[name + '_ci'] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    out['n_dpt_inf'] = int((~ok).sum())
    ad_m = ad.copy(); ad_m.obs['modality'] = ad_m.obs['modality'].astype('category'); ad_m.obs['Lineage'] = ad_m.obs['Lineage'].astype('category')
    out['ilisi_modality'] = float(scib.metrics.ilisi_graph(ad_m, batch_key='modality', type_='knn', use_rep='X_pca', k0=15, subsample=None, scale=True, n_cores=4))
    out['clisi_lineage'] = float(scib.metrics.clisi_graph(ad_m, label_key='Lineage', type_='knn', use_rep='X_pca', k0=15, subsample=None, scale=True, n_cores=4))
    sc.tl.leiden(ad_m, resolution=0.25, random_state=0, key_added='leiden_025')
    for lab in ['sub_cell_type', 'Age_Range']:
        out[f'nmi_{lab}'] = float(nmi(ad_m.obs[lab].astype(str), ad_m.obs['leiden_025']))
        out[f'ari_{lab}'] = float(ari(ad_m.obs[lab].astype(str), ad_m.obs['leiden_025']))
    ## share of the 15 nearest neighbours from the other modality (dropout-free mixing diagnostic, as in the regime sweep)
    from sklearn.neighbors import NearestNeighbors
    Z = ad.X / np.maximum(np.linalg.norm(ad.X, axis=1, keepdims=True), 1e-12)
    nn = NearestNeighbors(n_neighbors=16).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]
    mod = ad.obs['modality'].values
    out['mix15'] = float((mod[nn] != mod[:, None]).mean())
    return out


def evaluate(name, X, obs, out_dir, seed=0):
    ad = anndata.AnnData(X=np.asarray(X, dtype=np.float32), obs=obs[OBS_KEEP].copy())
    ad = trajectory(ad, seed=seed)
    res = metrics(ad, seed=seed)
    res.update(name=name, n=int(ad.n_obs), n_rna=int((ad.obs['modality'] == 'RNA').sum()), n_atac=int((ad.obs['modality'] == 'ATAC').sum()))
    ad.obs[['dpt_pseudotime', 'leiden']].to_csv(os.path.join(out_dir, f'{name}_dpt.csv.gz'))
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--students', nargs='*', default=[], help='<name>:<student spec> (see common.load_student); embedded in eval mode')
    p.add_argument('--dropout_students', nargs='*', default=[], help='<name>:<student spec>, embedded with dropout on (seeded)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--tag', default='', help='suffix of the summary file (summary<_tag>.csv)')
    p.add_argument('--skip_stored', action='store_true', help='do not re-evaluate the stored published / scJoint / GLUE embeddings')
    a = p.parse_args()
    _, outpath, _ = setup_env()
    out_dir = os.path.join(outpath, 'downstream', 'dev_velmeshev'); os.makedirs(out_dir, exist_ok=True)

    ref = published_nuclei()
    rows = []

    ## published embeddings as stored (ECLARE on the reference nuclei; scJoint and GLUE on the nuclei shared with it)
    if not a.skip_stored:
        rows.append(evaluate('published_ECLARE_stored', ref.X, ref.obs, out_dir, a.seed))
    shared = None
    for base in ['scJoint', 'glue']:
        b = anndata.read_h5ad(os.path.join(outpath, 'dev_post_hoc_results', f'{base}_adata.h5ad'))
        b.obs['ordinal_pseudotime'] = ref.obs['ordinal_pseudotime'].reindex(b.obs_names)
        common = b.obs_names.intersection(ref.obs_names)
        shared = common if shared is None else shared.intersection(common)
    for base in ([] if a.skip_stored else ['scJoint', 'glue']):
        b = anndata.read_h5ad(os.path.join(outpath, 'dev_post_hoc_results', f'{base}_adata.h5ad'))[shared]
        obs = b.obs.copy(); obs['ordinal_pseudotime'] = ref.obs.loc[shared, 'ordinal_pseudotime'].values
        rows.append(evaluate(f'{base}_stored_shared', b.X, obs, out_dir, a.seed))
    if not a.skip_stored:
        rows.append(evaluate('published_ECLARE_stored_shared', ref[shared].X, ref[shared].obs, out_dir, a.seed))

    ## students re-embedded on the reference nuclei
    feats = raw_features(ref)
    for spec_list, dropout in [(a.students, False), (a.dropout_students, True)]:
        for item in spec_list:
            name, spec = item.split(':', 1)
            model, info = load_student(spec)
            zr, za = embed(model, feats['RNA'], feats['ATAC'], dropout=dropout, seed=a.seed)
            X = np.zeros((ref.n_obs, zr.shape[1]), dtype=np.float32)
            X[(ref.obs['modality'] == 'RNA').values] = zr.numpy(); X[(ref.obs['modality'] == 'ATAC').values] = za.numpy()
            if name.startswith('P') and not dropout:  # consistency with the stored published embedding
                cos = (X * (ref.X / np.linalg.norm(ref.X, axis=1, keepdims=True))).sum(1)
                print(f'{name}: cosine to stored published embedding: median {np.median(cos):.4f}, min {cos.min():.4f}', flush=True)
            rows.append(evaluate(name + ('_dropout' if dropout else ''), X, ref.obs, out_dir, a.seed))
            rows[-1]['spec'] = spec
            np.save(os.path.join(out_dir, f'{rows[-1]["name"]}_latents.npy'), X)
            for sub, idx in [('shared', ref.obs_names.isin(shared))]:
                rows.append(evaluate(rows[-1]['name'] + '_' + sub, X[idx], ref.obs[idx], out_dir, a.seed))

    df = pd.DataFrame(rows).set_index('name')
    df.to_csv(os.path.join(out_dir, f'summary{"_" + a.tag if a.tag else ""}.csv'))
    pd.set_option('display.width', 250)
    print(df.drop(columns=[c for c in df.columns if c.endswith('_ci') or c == 'spec']).to_string(float_format=lambda x: f'{x:.3f}'))


if __name__ == '__main__':
    main()
