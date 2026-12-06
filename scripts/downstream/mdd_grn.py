"""
MDD gene-regulatory-network analysis (manuscript Fig. 3, SI enrichment figures), re-run for any student model.

Same computation as scripts/enrichment_analyses.py, which produced the published outputs
($OUTPATH/enrichment_analyses_16103846_41), with the student model, the dropout mode at inference, the random seed and
a few analysis choices made explicit:

  1. pair    for each sex x cell type x condition group: embed the RNA and ATAC nuclei with the student, pair them
             one-to-one by two-step optimal transport (or at random, as a negative control), aggregate the pairs into
             SEACell pseudobulks, and fit the gene-level sc-compReg regressions of each condition
             (eclare.data_utils.filter_mean_grn / get_scompreg_loglikelihood, eclare.post_hoc_utils.run_SEACells)
  2. group   for each sex x cell type: gene-level likelihood ratios (case vs control), gamma null fitted on the lower half,
             target genes beyond its 95th percentile, Enrichr on Brain.GMT (cortical gene sets), and TF-TG pruning of the
             brainSCOPE GRN (eclare.post_hoc_utils.compute_scompreg_loglikelihoods / filter_LR_stats / merge_grn_lr_filtered
             / compute_LR_grns)
  3. summary MDD-DN enrichment per group (published background and tested-gene background), the NR4A2 -> ABHD17B edge,
             ABHD17B in-degree in female ExN, the Fig. 3e subnetwork, and overlap with the published outputs

Options that reproduce the published analysis: --dropout on --sex_match substring --peak_gene_corr argsort --pairing ot.

  python mdd_grn.py --name P2 --model eclare_mdd_16103846:0 --dropout off
  python mdd_grn.py --name C0 --pairing random --seed 0
Outputs: $OUTPATH/downstream/mdd_grn/<name>/
"""
import os
import sys
import json
import time
import pickle
import argparse
import warnings
from collections import defaultdict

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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env, stable_seed, load_student, embed, two_step_ot_pairing, random_pairing
from mdd_data import KEYS, SEXES, CELLTYPES, CONDITIONS, UNITS, unit_name, prepare_groups, load_group

PUBLISHED_DIR = 'enrichment_analyses_16103846_41'
MDD_DN = 'ASTON_MAJOR_DEPRESSIVE_DISORDER_DN'


def tree():
    return defaultdict(tree)


def log(msg):
    print(f'{time.strftime("%H:%M:%S")} {msg}', flush=True)


def global_grn():
    """brainSCOPE TF-enhancer-TG triplets as used for the published analysis (last element of all_dicts_female.pkl)."""
    from eclare import post_hoc_utils
    import __main__
    __main__.tree = post_hoc_utils.tree  # the pickle refers to a tree() defined in an interactive session
    _, outpath, _ = setup_env()
    with open(os.path.join(outpath, 'all_dicts_female.pkl'), 'rb') as f:
        return pickle.load(f)[-1]


## ----------------------------------------------------------------------------------------------- stage 1: pairing

def pair_unit(sex, celltype, condition, a, out):
    import torch
    import scanpy as sc
    import random as pyrandom
    from eclare.data_utils import filter_mean_grn, get_scompreg_loglikelihood
    from eclare.post_hoc_utils import run_SEACells
    torch.set_num_threads(4)

    name = unit_name(sex, celltype, condition)
    udir = os.path.join(out, 'units', name)
    done = os.path.join(udir, 'scompreg.pkl')
    if os.path.exists(done):
        return name
    os.makedirs(udir, exist_ok=True)
    t0 = time.time()
    seed = stable_seed(a.seed, name)
    rna, atac = load_group(sex, celltype, condition, a.sex_match)

    ## pairing
    if a.pairing == 'ot':
        model, _ = load_student(a.model)
        zr, za = embed(model, rna, atac, dropout=(a.dropout == 'on'), seed=seed)
        rna_idx, atac_idx, ot_value = two_step_ot_pairing(zr, za)
        pair_cos = (zr[rna_idx] * za[atac_idx]).sum(1).numpy()
    else:
        rna_idx, atac_idx, ot_value = random_pairing(rna.n_obs, atac.n_obs, seed)
        pair_cos = np.full(len(rna_idx), np.nan)
    rna_p, atac_p = rna[rna_idx].copy(), atac[atac_idx].copy()
    pairs = pd.DataFrame({'rna': rna_p.obs_names, 'atac': atac_p.obs_names, 'cosine': pair_cos,
                          'rna_subject': rna_p.obs[KEYS['rna_subject']].astype(str).values, 'atac_subject': atac_p.obs[KEYS['atac_subject']].astype(str).values,
                          'rna_sex': rna_p.obs[KEYS['rna_sex']].astype(str).str.lower().values, 'atac_sex': atac_p.obs[KEYS['atac_sex']].astype(str).str.lower().values})
    pairs.to_csv(os.path.join(udir, 'pairs.csv.gz'), index=False)
    timings = {'pairing': round(time.time() - t0)}

    ## same-subject share of the pairs, and its expectation under random pairing
    p_r = pairs['rna_subject'].value_counts(normalize=True); p_a = pairs['atac_subject'].value_counts(normalize=True)
    diag = dict(unit=name, n_rna=int(rna.n_obs), n_atac=int(atac.n_obs), n_pairs=len(pairs), ot_value=ot_value,
                mean_pair_cosine=float(np.nanmean(pair_cos)) if a.pairing == 'ot' else None,
                same_subject=float((pairs['rna_subject'] == pairs['atac_subject']).mean()),
                same_subject_expected=float((p_r * p_a.reindex(p_r.index).fillna(0)).sum()),
                same_sex=float((pairs['rna_sex'] == pairs['atac_sex']).mean()))

    ## restrict to brainSCOPE TFs, TGs and enhancers
    grn, rna_f, atac_f = filter_mean_grn(global_grn(), rna_p, atac_p)
    tgs = rna_f.var.index[rna_f.var['is_target_gene']].values
    tfs = rna_f.var.index[rna_f.var['is_tf']].values

    ## SEACell pseudobulks, learned on the RNA nuclei (PCA of the TF and TG genes) and applied to their ATAC partners
    np.random.seed(seed); pyrandom.seed(seed); torch.manual_seed(seed)
    t1 = time.time()
    sc.pp.pca(rna_f, n_comps=50, random_state=0)
    rna_sc, atac_sc = run_SEACells(rna_f, atac_f, build_kernel_on='X_pca', key='X_pca', save_dir=udir)
    timings['seacells'] = round(time.time() - t1); t1 = time.time()
    import matplotlib.pyplot as plt; plt.close('all')
    X_rna = torch.from_numpy(rna_sc.X.toarray()); X_atac = torch.from_numpy(atac_sc.X.toarray())
    empty = (X_rna.sum(1) == 0) | (X_atac.sum(1) == 0)
    X_rna, X_atac = X_rna[~empty], X_atac[~empty]
    rna_sc, atac_sc = rna_sc[~empty.numpy()].copy(), atac_sc[~empty.numpy()].copy()

    ## gene-level sc-compReg regressions (TFRP aggregated over the TF-enhancer pairs of each target gene)
    ll, tg_expr, tfrps, tfrp_pred, slopes, intercepts, std_errs, intercept_stderrs = \
        get_scompreg_loglikelihood(grn, X_rna, X_atac, tgs, tfs, peak_gene_corr=a.peak_gene_corr)

    timings['scompreg'] = round(time.time() - t1)
    rna_sc.write_h5ad(os.path.join(udir, 'seacells_rna.h5ad')); atac_sc.write_h5ad(os.path.join(udir, 'seacells_atac.h5ad'))
    diag.update(n_seacells=int(X_rna.shape[0]), n_tgs=len(tgs), n_tfs=len(tfs), minutes=round((time.time() - t0) / 60, 1), seconds=timings)
    with open(os.path.join(udir, 'diagnostics.json'), 'w') as f:
        json.dump(diag, f, indent=1)
    with open(done + '.tmp', 'wb') as f:
        pickle.dump(dict(loglik=ll, tg_expressions=tg_expr, tfrps=tfrps, tfrp_predictions=tfrp_pred, slopes=slopes,
                         intercepts=intercepts, std_errs=std_errs, intercept_stderrs=intercept_stderrs, tgs=tgs, tfs=tfs), f)
    os.replace(done + '.tmp', done)
    if not os.path.exists(os.path.join(out, 'grn_filtered_index.pkl')):
        grn.to_pickle(os.path.join(out, 'grn_filtered_index.pkl'))
    log(f'paired {name}: {diag}')
    return name


## ----------------------------------------------------------------------------------------------- stage 2: per group

def group_analysis(sex, celltype, a, out, brain_gmt):
    import anndata
    import gseapy as gp
    from eclare.post_hoc_utils import compute_scompreg_loglikelihoods, filter_LR_stats, merge_grn_lr_filtered, compute_LR_grns

    gdir = os.path.join(out, 'groups', f'{sex}_{celltype}')
    done = os.path.join(gdir, 'results.pkl')
    if os.path.exists(done):
        return
    os.makedirs(gdir, exist_ok=True)
    t0 = time.time()

    keys = ['loglik', 'tfrps', 'tg_expressions', 'tfrp_predictions', 'slopes', 'std_errs', 'intercepts', 'intercept_stderrs']
    d = {k: tree() for k in keys}
    X_rna, X_atac = tree(), tree()
    for condition in CONDITIONS:
        udir = os.path.join(out, 'units', unit_name(sex, celltype, condition))
        with open(os.path.join(udir, 'scompreg.pkl'), 'rb') as f:
            u = pickle.load(f)
        for k in keys:
            d[k][sex][celltype][condition] = u[k]
        X_rna[sex][celltype][condition] = anndata.read_h5ad(os.path.join(udir, 'seacells_rna.h5ad'))
        X_atac[sex][celltype][condition] = anndata.read_h5ad(os.path.join(udir, 'seacells_atac.h5ad'))

    ## gene-level likelihood ratios and their gamma-null filtering
    LR, Z, LR_up, LR_down, _, _ = compute_scompreg_loglikelihoods(
        sex, celltype, d['loglik'], d['tfrps'], d['tg_expressions'], d['tfrp_predictions'], d['slopes'], d['std_errs'], d['intercepts'], d['intercept_stderrs'])
    lr_filtered, _, _, _, _ = filter_LR_stats(LR, Z, LR_up, LR_down, save_dir=gdir)

    ## brainSCOPE triplets of the retained target genes, Enrichr on Brain.GMT (as in the published analysis: gseapy default background)
    grn = pd.read_pickle(os.path.join(out, 'grn_filtered_index.pkl'))
    grn_filtered = merge_grn_lr_filtered(grn, lr_filtered, gdir)
    enr = gp.enrichr(lr_filtered.index.to_list(), gene_sets=brain_gmt, outdir=None).res2d

    ## TF-TG pruning of the GRN of the retained target genes
    filt_dict = tree(); filt_dict[sex][celltype] = grn_filtered
    os.makedirs(os.path.join(out, 'pruning', f'{sex}_{celltype}'), exist_ok=True)  # compute_LR_grns writes its gamma-fit plot to <output_dir>/<sex>_<celltype>
    pruned = compute_LR_grns(sex, celltype, filt_dict, X_rna, X_atac, output_dir=os.path.join(out, 'pruning'), peak_gene_corr=a.peak_gene_corr)

    with open(done + '.tmp', 'wb') as f:
        pickle.dump(dict(LR=LR, lr_filtered=lr_filtered, enrichr=enr, grn_filtered=grn_filtered, grn_pruned=pruned), f)
    os.replace(done + '.tmp', done)
    log(f'group {sex}_{celltype}: {len(lr_filtered)} target genes retained, {len(pruned)} pruned triplets ({(time.time() - t0) / 60:.1f} min)')


## ----------------------------------------------------------------------------------------------- stage 3: summary

def abhd17b_subnetwork(pruned):
    """Fig. 3e construction (enrichment_analyses.py): NR4A2 anchor in female ExN -> ABHD17B -> its TFs -> their targets,
    TFs with >= 2 targets (plus NR3C1, NR4A2) and TGs with >= 2 TFs, protected 5-core. Returns (nodes, edges) or None."""
    import networkx as nx
    if not ((pruned['TF'] == 'NR4A2') & (pruned['TG'] == 'ABHD17B')).any():
        return None
    tfs = pruned.loc[pruned['TG'] == 'ABHD17B', 'TF'].unique()
    skip1 = pruned[pruned['TF'].isin(tfs)]
    adj = pd.crosstab(skip1['TF'], skip1['TG']).clip(upper=1)
    adj_t = adj.loc[adj.sum(1).ge(2) | adj.index.isin(['NR3C1', 'NR4A2'])]
    adj_t = adj_t.loc[:, adj_t.sum(0).ge(2)]
    G = nx.DiGraph()
    for tf in adj_t.index:
        for tg in adj_t.columns:
            if adj.loc[tf, tg] == 1:
                G.add_edge(tf, tg)
    G.add_nodes_from(adj_t.index); G.add_nodes_from(adj_t.columns)
    while True:
        rm = [n for n, deg in G.degree() if deg < 5 and n not in {'NR3C1', 'NR4A2'}]
        if not rm:
            break
        G.remove_nodes_from(rm)
    return sorted(G.nodes), sorted(G.edges)


def summarize(a, out, brain_gmt, universe):
    from scipy.stats import hypergeom
    _, outpath, _ = setup_env()
    pub = os.path.join(outpath, PUBLISHED_DIR)
    pub_filt = pd.read_pickle(os.path.join(pub, 'mean_grn_df_filtered_dict.pkl'))
    pub_pruned = pd.read_pickle(os.path.join(pub, 'mean_grn_df_filtered_pruned_dict.pkl'))
    T = set(brain_gmt[MDD_DN]); bg = set().union(*map(set, brain_gmt.values())); K = len(T & universe)

    rows, nets = [], {}
    for sex in SEXES:
        for ct in CELLTYPES:
            path = os.path.join(out, 'groups', f'{sex}_{ct}', 'results.pkl')
            if not os.path.exists(path):
                continue
            r = pd.read_pickle(path)
            tg = set(r['lr_filtered'].index); enr = r['enrichr']; m = enr[enr['Term'] == MDD_DN]
            pr = r['grn_pruned']; edges = set(map(tuple, pr[['TF', 'TG']].drop_duplicates().values))
            p_tg = set(pub_filt[sex][ct]['TG']); p_edges = set(map(tuple, pub_pruned[sex][ct][['TF', 'TG']].drop_duplicates().values))
            indeg = pr.groupby('TG')['TF'].nunique().sort_values(ascending=False)
            k = len(tg & T)
            rows.append(dict(
                group=f'{sex}_{ct}', n_tg=len(tg), mdd_dn_overlap=k,
                mdd_dn_p=float(m['P-value'].iloc[0]) if len(m) else np.nan, mdd_dn_padj=float(m['Adjusted P-value'].iloc[0]) if len(m) else np.nan,
                mdd_dn_p_tested_background=float(hypergeom.sf(k - 1, len(universe), K, len(tg & universe))),
                n_sig_terms=int((enr['Adjusted P-value'] < 0.05).sum()),
                jaccard_tg_vs_published=len(tg & p_tg) / max(1, len(tg | p_tg)),
                n_pruned_edges=len(edges), jaccard_edges_vs_published=len(edges & p_edges) / max(1, len(edges | p_edges)),
                nr4a2_targets=';'.join(sorted(pr.loc[pr['TF'] == 'NR4A2', 'TG'].unique())),
                nr4a2_abhd17b=bool(((pr['TF'] == 'NR4A2') & (pr['TG'] == 'ABHD17B')).any()),
                abhd17b_in_filtered=('ABHD17B' in tg),
                abhd17b_n_tfs=int(indeg.get('ABHD17B', 0)),
                abhd17b_indegree_rank=int(indeg.index.get_loc('ABHD17B') + 1) if 'ABHD17B' in indeg.index else None,
                n_pruned_tgs=len(indeg), top_hubs=';'.join(f'{g}:{n}' for g, n in indeg.head(5).items())))
            if sex == 'female' and ct == 'ExN':
                nets['female_ExN'] = abhd17b_subnetwork(pr)
    df = pd.DataFrame(rows).set_index('group')
    df.to_csv(os.path.join(out, 'summary_groups.csv'))

    ## Fig. 3e subnetwork vs the published one
    import pickle as pk
    pub_graph = pk.load(open(os.path.join(outpath, 'grn_graph_data.pkl'), 'rb'))['G']
    net = nets.get('female_ExN')
    fig3e = dict(published_nodes=sorted(pub_graph.nodes), constructed=net is not None)
    if net is not None:
        nodes, edges = net
        fig3e.update(nodes=nodes, n_nodes=len(nodes), n_edges=len(edges),
                     jaccard_nodes_vs_published=len(set(nodes) & set(pub_graph.nodes)) / len(set(nodes) | set(pub_graph.nodes)))
    units = []
    for sex, ct, cond in UNITS:
        p = os.path.join(out, 'units', unit_name(sex, ct, cond), 'diagnostics.json')
        if os.path.exists(p):
            units.append(json.load(open(p)))
    pd.DataFrame(units).set_index('unit').to_csv(os.path.join(out, 'summary_units.csv'))
    with open(os.path.join(out, 'summary_fig3e.json'), 'w') as f:
        json.dump(fig3e, f, indent=1)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
    print(df.drop(columns=['top_hubs']).to_string(float_format=lambda x: f'{x:.3g}'))
    print(json.dumps({k: v for k, v in fig3e.items() if k != 'published_nodes'}))


## ----------------------------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--name', required=True, help='run name (output folder)')
    p.add_argument('--model', default='eclare_mdd_16103846:0', help='student spec, see common.load_student (ignored with --pairing random)')
    p.add_argument('--dropout', choices=['on', 'off'], default='off', help='dropout at inference (published analysis: on)')
    p.add_argument('--pairing', choices=['ot', 'random'], default='ot')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--sex_match', choices=['substring', 'exact'], default='substring', help='published analysis: substring (see mdd_data.py)')
    p.add_argument('--peak_gene_corr', choices=['argsort', 'spearman'], default='argsort', help='published analysis: argsort (see eclare.data_utils.peak_tg_correlation)')
    p.add_argument('--groups', nargs='+', default=None, help='subset of <sex>_<celltype> groups (default: all 14)')
    p.add_argument('--stages', nargs='+', default=['pair', 'group', 'summary'], choices=['pair', 'group', 'summary'])
    p.add_argument('--n_jobs', type=int, default=3, help='groups processed in parallel (processes)')
    a = p.parse_args()

    _, outpath, _ = setup_env()
    out = os.path.join(outpath, 'downstream', 'mdd_grn', a.name)
    os.makedirs(out, exist_ok=True)
    cfg = vars(a).copy()
    if os.path.exists(os.path.join(out, 'config.json')):
        old = json.load(open(os.path.join(out, 'config.json')))
        for k in ['model', 'dropout', 'pairing', 'seed', 'sex_match', 'peak_gene_corr']:
            assert old[k] == cfg[k], f'{out} was run with {k}={old[k]}, not {cfg[k]}'
    else:
        json.dump(cfg, open(os.path.join(out, 'config.json'), 'w'), indent=1)

    groups = [(s, c) for s in SEXES for c in CELLTYPES if a.groups is None or f'{s}_{c}' in a.groups]
    prepare_groups(a.sex_match)

    from eclare.post_hoc_utils import get_brain_gmt
    brain_gmt, _ = get_brain_gmt()

    from joblib import Parallel, delayed
    if 'pair' in a.stages:
        units = [(s, c, k) for s, c in groups for k in CONDITIONS]
        Parallel(n_jobs=a.n_jobs, backend='loky')(delayed(pair_unit)(s, c, k, a, out) for s, c, k in units)
    if 'group' in a.stages:
        Parallel(n_jobs=a.n_jobs, backend='loky')(delayed(group_analysis)(s, c, a, out, brain_gmt) for s, c in groups)
    if 'summary' in a.stages:
        universe = set(global_grn()['TG'])
        summarize(a, out, brain_gmt, universe)


if __name__ == '__main__':
    main()
