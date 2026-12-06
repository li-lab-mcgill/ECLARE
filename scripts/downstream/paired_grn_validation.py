"""
paired-data validation: are the peak-gene links used by the ECLARE GRN analysis reproduced with genuinely paired multiome data?

Setting: public paired DLPFC multiomes (DLPFC_Anderson, DLPFC_Ma) used as held-out targets. The ECLARE students
(run_paired_students.sh) are trained with the 3 other brain datasets as teachers and never see the pairing. For each major
cell class, nuclei are split into two disjoint halves: the RNA of half 1 is paired with the ATAC of half 2, as in an unpaired
dataset such as MDD. SEACells are learned on the RNA of half 1 (published recipe, mdd_grn.py: PCA of the brainSCOPE TF and TG
genes) and kept fixed; the ATAC pseudobulk of a metacell is the mean of the ATAC of the partners of its nuclei.
  true          ATAC of the same nuclei (genuinely paired; reference)
  eclare        two-step OT on the student latents (published procedure; published regime: dropout on), ATAC of half 2
  eclare_alt    the same latents in the other inference mode (published regime: dropout off; new regime: dropout on)
  random        random half-2 partners within the cell class (negative control)
Link statistic: Spearman correlation across metacells between TG expression and enhancer accessibility, for every brainSCOPE
enhancer-TG link mapped to the data (enhancer accessibility = sum of the overlapping data peaks; nuclei normalised to 1e4).
Metrics vs true: Spearman correlation of the link statistics; precision / recall of supported links (|r| above the 97.5th
percentile of the random-pairing |r|, the rule of the Fig. 3e substitute); pairing accuracy and FOSCTTM when the true partners
are available (half 1 RNA vs half 1 ATAC).
Selected links: the enhancer-TG links of the published Fig. 3e subnetwork and of the substitute network (true r and percentile).

  python paired_grn_validation.py --targets DLPFC_Anderson DLPFC_Ma --reps 0 1 2 --regimes pub new
Outputs: $OUTPATH/downstream/paired_grn/{metrics.csv, links/<target>_<rep>_<class>.parquet, selected_links.csv}
"""
import os
import sys
import time
import pickle
import argparse
import warnings

os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['MKL_THREADING_LAYER'] = 'GNU'
os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env, two_step_ot_pairing, random_pairing

CLASSES = {
    'DLPFC_Anderson': {'Excitatory': 'ExN', 'Inhibitory': 'InN', 'Oligodendrocytes': 'Oli', 'Astrocytes': 'Ast', 'OPCs': 'OPC', 'Microglia': 'Mic'},
    'DLPFC_Ma': {'L2_3_IT': 'ExN', 'L3_5_IT_1': 'ExN', 'L3_5_IT_2': 'ExN', 'L3_5_IT_3': 'ExN', 'L5_ET': 'ExN', 'L5_PT': 'ExN', 'L5_6_NP': 'ExN', 'L6_CT': 'ExN', 'L6b': 'ExN',
                 'L6_IT_1': 'ExN', 'L6_IT_2': 'ExN', 'L6B': 'ExN', 'L6_IT': 'ExN',
                 'VIP': 'InN', 'SST': 'InN', 'PVALB': 'InN', 'LAMP5_LHX6': 'InN', 'LAMP5_RELN': 'InN', 'ADARB2': 'InN', 'PVALB_CHC': 'InN',
                 'SST_NPY': 'InN', 'TH': 'InN', 'RELN_CHD7': 'InN', 'NDNF': 'InN', 'LAMP5': 'InN',
                 'Oligo': 'Oli', 'Astro': 'Ast', 'OPC': 'OPC', 'Micro': 'Mic'},
}
ALT = {'pub': ('target_all', 'target_all_nodropout'), 'new': ('target_all',),  # new regime: no dropout layers, the alternative is identical
       'cl': ('target_all',), 'nl': ('target_all',)}  # LOSO consensus OT, clean-pass (eval mode) and no-dropout families


def log(msg):
    print(f'{time.strftime("%H:%M:%S")} {msg}', flush=True)


def class_labels(target, meta):
    lab = meta['cell_type'].astype(str)
    mp = CLASSES[target]
    unknown = sorted(set(lab) - set(mp))
    if unknown:
        log(f'{target}: cell types without a class (ignored): {unknown}')
    return lab.map(mp)


def brainscope_links(atac_var, rna_var):
    """brainSCOPE triplets (published) mapped to the data: enhancer -> list of data peak indices; links (enhancer, TG)."""
    from pybedtools import BedTool
    from mdd_grn import global_grn
    grn = global_grn()
    enh = pd.Series(grn['enhancer'].unique())
    peaks = pd.DataFrame(pd.Index(atac_var).str.split(':|-', regex=True).tolist(), columns=['c', 's', 'e'])
    peaks['i'] = np.arange(len(peaks))
    ed = pd.DataFrame(enh.str.split(':|-', regex=True).tolist(), columns=['c', 's', 'e'])
    ed['name'] = enh.values
    hits = BedTool.from_dataframe(peaks).intersect(BedTool.from_dataframe(ed), wa=True, wb=True).to_dataframe(header=None)
    hits = hits.iloc[:, [3, 7]]; hits.columns = ['peak_idx', 'enhancer']
    enh2peaks = hits.groupby('enhancer')['peak_idx'].apply(lambda x: np.unique(x.values.astype(int)))
    g = grn[grn['enhancer'].isin(enh2peaks.index) & grn['TG'].isin(rna_var) & grn['TF'].isin(rna_var)]
    links = g[['enhancer', 'TG']].drop_duplicates().reset_index(drop=True)
    return g, enh2peaks, links


def normalise_rows(X, totals, scale=1e4):
    return sp.diags(scale / np.maximum(totals, 1)) @ X


def rank_z(M):
    """column-wise ranks across metacells, standardised (Spearman = mean product of rank z-scores)"""
    from scipy.stats import rankdata
    R = np.apply_along_axis(rankdata, 0, M)
    R = (R - R.mean(0)) / np.maximum(R.std(0), 1e-12)
    return R


def link_r(rna_pb, atac_pb, gi, ei):
    zr, za = rank_z(rna_pb), rank_z(atac_pb)
    return (zr[:, gi] * za[:, ei]).mean(0)


def pb_mean(X, labels, order):
    """mean of the rows of X per metacell label, metacells in `order`"""
    lab = pd.Categorical(labels, categories=order)
    G = sp.csr_matrix((np.ones(len(lab)), (lab.codes, np.arange(len(lab)))), shape=(len(order), len(lab)))
    n = np.asarray(G.sum(1)).ravel()
    return np.asarray((sp.diags(1 / n) @ G @ X).todense())


def published_fig3e_links(outpath):
    from mdd_grn import abhd17b_subnetwork
    from eclare.post_hoc_utils import tree
    import __main__
    __main__.tree = tree  # the pickles refer to a tree() defined in an interactive session
    pruned = pd.read_pickle(os.path.join(outpath, 'enrichment_analyses_16103846_41', 'mean_grn_df_filtered_pruned_dict.pkl'))['female']['ExN']
    nodes, edges = abhd17b_subnetwork(pruned)
    e = pruned.merge(pd.DataFrame(edges, columns=['TF', 'TG']), on=['TF', 'TG'])
    return e[['TF', 'enhancer', 'TG']].drop_duplicates().assign(network='published_fig3e')


def substitute_links(paths, grn):
    """edges of the substitute network(s); files without an enhancer column get every brainSCOPE enhancer of their TF-TG pairs"""
    out = []
    for path in paths:
        if not os.path.exists(path):
            continue
        e = pd.read_csv(path)
        if 'enhancer' not in e.columns:
            e = e[['TF', 'TG']].merge(grn[['TF', 'enhancer', 'TG']], on=['TF', 'TG'])
        out.append(e[['TF', 'enhancer', 'TG']].drop_duplicates().assign(network=os.path.splitext(os.path.basename(path))[0]))
    return pd.concat(out) if out else pd.DataFrame(columns=['TF', 'enhancer', 'TG', 'network'])


def foscttm(zr, za):
    import torch
    r = torch.nn.functional.normalize(torch.as_tensor(zr), dim=1); a = torch.nn.functional.normalize(torch.as_tensor(za), dim=1)
    C = r @ a.T; d = C.diag()
    return float(1 - 0.5 * ((C > d[:, None]).float().mean() + (C > d[None, :]).float().mean()))


def seacells(Rraw, Rn, E, idx, genes, bc, seed, save_dir):
    """SEACells on the RNA of nuclei idx (published recipe: PCA of log-normalised brainSCOPE TF/TG genes, n // 100 metacells);
    returns (labels, metacell order, RNA pseudobulk of normalised counts)"""
    import anndata
    import scanpy as sc
    import torch
    import matplotlib.pyplot as plt
    from eclare.post_hoc_utils import run_SEACells
    ad1 = anndata.AnnData(X=Rraw[idx].astype(np.float32).tocsr(), obs=pd.DataFrame(index=bc[idx]), var=pd.DataFrame(index=genes))
    adn = ad1.copy(); sc.pp.normalize_total(adn, target_sum=1e4); sc.pp.log1p(adn)
    sc.pp.pca(adn, n_comps=50, random_state=0); ad1.obsm['X_pca'] = adn.obsm['X_pca']
    np.random.seed(seed); torch.manual_seed(seed)
    apply = anndata.AnnData(X=sp.csr_matrix(E[idx]).astype(np.float32), obs=pd.DataFrame(index=bc[idx]))
    run_SEACells(ad1, apply, build_kernel_on='X_pca', key='X_pca', save_dir=save_dir)
    plt.close('all')
    labels = ad1.obs['SEACell'].astype(str).values; order = pd.unique(labels)
    return labels, order, pb_mean(Rn[idx], labels, order)


def reference_all(target, classes, a, out, max_nuclei=20000):
    """Genuinely paired reference: SEACells on all nuclei of each class (up to max_nuclei), link statistic with the true ATAC."""
    import anndata
    inputs = os.environ.get('ZS_INPUTS', os.path.join(setup_env()[1], 'zeroshot_inputs'))
    rna = anndata.read_h5ad(os.path.join(inputs, 'raw', f'{target}_rna.h5ad'))
    atac = anndata.read_h5ad(os.path.join(inputs, 'raw', f'{target}_atac.h5ad'))
    assert (rna.obs_names == atac.obs_names).all()
    meta = pd.read_csv(os.path.join(inputs, 'splits', f'{target}.csv'), index_col=0, dtype={'barcode': str}); meta.index = meta.index.astype(str)
    cls = class_labels(target, meta.loc[rna.obs_names])
    rna_tot = np.asarray(rna.X.sum(1)).ravel(); atac_tot = np.asarray(atac.X.sum(1)).ravel()
    grn, enh2peaks, links = brainscope_links(atac.var_names, rna.var_names)
    enhs = enh2peaks.index.values
    rows = np.concatenate(enh2peaks.values); cols = np.repeat(np.arange(len(enhs)), [len(v) for v in enh2peaks.values])
    P2E = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(atac.n_vars, len(enhs)))
    E = normalise_rows(sp.csr_matrix(atac.X), atac_tot) @ P2E
    genes = pd.Index(sorted(set(grn['TG']) | set(grn['TF']))); gidx = rna.var_names.get_indexer(genes)
    Rn = normalise_rows(sp.csr_matrix(rna.X), rna_tot)[:, gidx]; Rraw = sp.csr_matrix(rna.X)[:, gidx]
    li_g = genes.get_indexer(links['TG']); li_e = pd.Index(enhs).get_indexer(links['enhancer'])
    ldir = os.path.join(out, 'links'); os.makedirs(ldir, exist_ok=True)
    rng = np.random.default_rng(0)
    for c in classes:
        idx = np.where((cls == c).values)[0]
        if len(idx) > max_nuclei:
            idx = np.sort(rng.choice(idx, max_nuclei, replace=False))
        t0 = time.time()
        labels, order, rna_pb = seacells(Rraw, Rn, E, idx, genes, rna.obs_names, 0, ldir)
        r = link_r(rna_pb, pb_mean(E[idx], labels, order), li_g, li_e)
        links.assign(r_true_all=r, n_nuclei=len(idx), n_seacells=len(order)).to_parquet(os.path.join(ldir, f'{target}_trueall_{c}.parquet'))
        log(f'{target} {c}: reference from {len(idx)} nuclei, {len(order)} SEACells ({time.time() - t0:.0f}s)')


def run_target(target, reps, regimes, a, outpath, out):
    import anndata
    import scanpy as sc
    import torch
    from eclare.post_hoc_utils import run_SEACells
    inputs = os.environ.get('ZS_INPUTS', os.path.join(outpath, 'zeroshot_inputs'))
    rna = anndata.read_h5ad(os.path.join(inputs, 'raw', f'{target}_rna.h5ad'))
    atac = anndata.read_h5ad(os.path.join(inputs, 'raw', f'{target}_atac.h5ad'))
    assert (rna.obs_names == atac.obs_names).all()
    meta = pd.read_csv(os.path.join(inputs, 'splits', f'{target}.csv'), index_col=0, dtype={'barcode': str})
    meta.index = meta.index.astype(str)
    cls = class_labels(target, meta.loc[rna.obs_names])
    rna_tot = np.asarray(rna.X.sum(1)).ravel(); atac_tot = np.asarray(atac.X.sum(1)).ravel()
    grn, enh2peaks, links = brainscope_links(atac.var_names, rna.var_names)
    enhs = enh2peaks.index.values
    ## enhancer accessibility = sum of overlapping peaks (sparse aggregation matrix peaks x enhancers)
    rows = np.concatenate(enh2peaks.values); cols = np.repeat(np.arange(len(enhs)), [len(v) for v in enh2peaks.values])
    P2E = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(atac.n_vars, len(enhs)))
    E = normalise_rows(sp.csr_matrix(atac.X), atac_tot) @ P2E          # nuclei x enhancers
    genes = pd.Index(sorted(set(grn['TG']) | set(grn['TF'])))
    gidx = rna.var_names.get_indexer(genes)
    Rn = normalise_rows(sp.csr_matrix(rna.X), rna_tot)[:, gidx]         # nuclei x TF/TG genes (normalised counts)
    Rraw = sp.csr_matrix(rna.X)[:, gidx]
    li_g = genes.get_indexer(links['TG']); li_e = pd.Index(enhs).get_indexer(links['enhancer'])
    log(f'{target}: {len(enhs)} enhancers, {len(genes)} genes, {len(links)} links; classes {cls.value_counts().to_dict()}')
    sel = pd.concat([published_fig3e_links(outpath), substitute_links(a.substitute_edges, grn)])
    sel = sel[sel['enhancer'].isin(enhs) & sel['TG'].isin(genes)]
    metrics, sel_rows = [], []
    for rep in reps:
        lat = {}
        for R in regimes:
            leaf = os.path.join(out, 'students', R, target, str(rep))
            for k, part in zip(['main', 'alt'], ALT[R]):
                f = os.path.join(leaf, f'latents_{part}.npz')
                if os.path.exists(f):
                    z = np.load(f, allow_pickle=True)
                    lat[(R, k)] = (pd.Series(np.arange(len(z['barcodes'])), index=z['barcodes'].astype(str)), z['rna'],
                                   pd.Series(np.arange(len(z['atac_barcodes'])), index=z['atac_barcodes'].astype(str)), z['atac'])
        if not lat:
            log(f'{target} rep {rep}: no latents yet'); continue
        rng = np.random.default_rng(1000 + rep)
        for c in a.classes:
            ldir = os.path.join(out, 'links'); os.makedirs(ldir, exist_ok=True)
            lpath = os.path.join(ldir, f'{target}_{rep}_{c}.parquet')
            idx = np.where((cls == c).values)[0]
            n = min(a.n_half, len(idx) // 2)
            if n < 500:
                continue
            perm = rng.permutation(idx); h1, h2 = np.sort(perm[:n]), np.sort(perm[n:2 * n])
            bc = rna.obs_names
            ## SEACells on half-1 RNA (published recipe), fixed for all pairings
            t0 = time.time()
            labels, order, rna_pb = seacells(Rraw, Rn, E, h1, genes, bc, rep, ldir)
            log(f'{target} rep {rep} {c}: n {n}, {len(order)} SEACells ({time.time() - t0:.0f}s)')
            ## ceiling: the same statistic from the other half, genuinely paired (independent nuclei and metacells)
            labels2, order2, rna_pb2 = seacells(Rraw, Rn, E, h2, genes, bc, rep + 100, ldir)
            r_other = link_r(rna_pb2, pb_mean(E[h2], labels2, order2), li_g, li_e)
            partners = {'true': h1, 'random': h2[rng.permutation(n)]}
            diag = {}
            for (R, k), (rmap, zr_all, amap, za_all) in lat.items():
                zr = torch.as_tensor(zr_all[rmap.loc[bc[h1]].values]); za2 = torch.as_tensor(za_all[amap.loc[bc[h2]].values])
                za1 = torch.as_tensor(za_all[amap.loc[bc[h1]].values])
                ri, ai, _ = two_step_ot_pairing(zr, za2)
                assert (ri == np.arange(n)).all()
                name = f'eclare_{R}' + ('' if k == 'main' else '_alt')
                partners[name] = h2[ai]
                ri1, ai1, _ = two_step_ot_pairing(zr, za1)   # true partners available: pairing accuracy
                diag[name] = dict(pair_acc_same_half=float((ai1 == np.arange(n)).mean()), foscttm_same_half=foscttm(zr, za1))
            rs = {'true_other_half': r_other}
            for name, pidx in partners.items():
                atac_pb = pb_mean(E[pidx], labels, order)
                rs[name] = link_r(rna_pb, atac_pb, li_g, li_e)
            L = links.assign(**{f'r_{k}': v for k, v in rs.items()})
            L.to_parquet(lpath)
            thr = np.nanquantile(np.abs(rs['random']), 0.975)
            supp_true = np.abs(rs['true']) > thr
            for name, r in rs.items():
                if name == 'true':
                    continue
                ok = np.isfinite(r) & np.isfinite(rs['true'])
                supp = np.abs(r) > thr
                strong = np.abs(rs['true']) >= np.nanquantile(np.abs(rs['true']), 0.9)
                metrics.append(dict(target=target, rep=rep, cell_class=c, pairing=name, n_half=n, n_seacells=len(order), n_links=int(ok.sum()),
                                    rho_vs_true=float(spearmanr(r[ok], rs['true'][ok])[0]),
                                    sign_agree_strong=float((np.sign(r[strong & ok]) == np.sign(rs['true'][strong & ok])).mean()),
                                    thr_random975=float(thr), n_supported=int(supp.sum()), n_supported_true=int(supp_true.sum()),
                                    precision=float(supp_true[supp].mean()) if supp.any() else np.nan,
                                    recall=float(supp[supp_true].mean()) if supp_true.any() else np.nan,
                                    precision_expected=float(supp_true.mean()), **diag.get(name, {})))
            if c == 'ExN' and len(sel):
                for _, s in sel.iterrows():
                    m = (links['enhancer'] == s['enhancer']) & (links['TG'] == s['TG'])
                    if not m.any():
                        continue
                    i = np.where(m.values)[0][0]
                    sel_rows.append(dict(target=target, rep=rep, network=s['network'], TF=s['TF'], enhancer=s['enhancer'], TG=s['TG'],
                                         **{f'r_{k}': float(v[i]) for k, v in rs.items()},
                                         pct_true=float((np.abs(rs['true']) < abs(rs['true'][i])).mean()), thr_random975=float(thr)))
            pd.DataFrame(metrics).to_csv(os.path.join(out, f'metrics_{target}_r{"".join(map(str, reps))}.csv'), index=False)
            if sel_rows:
                pd.DataFrame(sel_rows).to_csv(os.path.join(out, f'selected_links_{target}_r{"".join(map(str, reps))}.csv'), index=False)
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--targets', nargs='+', default=['DLPFC_Anderson', 'DLPFC_Ma'])
    p.add_argument('--reps', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--regimes', nargs='+', default=['pub', 'new'])
    p.add_argument('--classes', nargs='+', default=['ExN', 'InN', 'Oli', 'Ast', 'OPC', 'Mic'])
    p.add_argument('--reference_all', action='store_true', help='only the genuinely paired reference over all nuclei of each class')
    p.add_argument('--max_nuclei', type=int, default=10000, help='--reference_all: nuclei per class (SEACells cost grows quickly with n)')
    p.add_argument('--n_half', type=int, default=6000, help='nuclei per half (RNA half and ATAC half), as an MDD pairing unit')
    p.add_argument('--substitute_edges', nargs='*', default=[], help='csv files with TF, TG (and enhancer) of Fig. 3e substitute networks')
    a = p.parse_args()
    _, outpath, _ = setup_env()
    out = os.path.join(outpath, 'downstream', 'paired_grn')
    os.makedirs(out, exist_ok=True)
    if a.reference_all:
        for t in a.targets:
            reference_all(t, a.classes, a, out, max_nuclei=a.max_nuclei)
        return
    for t in a.targets:
        run_target(t, a.reps, a.regimes, a, outpath, out)
    import glob
    m = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(out, 'metrics_*_r*.csv')))])
    m.to_csv(os.path.join(out, 'metrics.csv'), index=False)
    print(m.groupby(['cell_class', 'pairing'])[['rho_vs_true', 'precision', 'precision_expected', 'recall', 'pair_acc_same_half', 'foscttm_same_half']].mean().round(3).to_string())


if __name__ == '__main__':
    main()
