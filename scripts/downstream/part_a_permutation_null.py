"""
paired-data validation (revisit, 2026-12-04): permutation null for the agreement between ECLARE-paired MDD link statistics and genuinely paired
DLPFC link statistics (supfig_paired_validation.py, part A).

The five random-pairing arms C0-C4 of mdd_grn.py give only five null values. Under random pairing every RNA nucleus of a unit is kept
(10,000 RNA and 10,000 ATAC female ExN nuclei per condition), so the RNA SEACell partition does not depend on the pairing: only the ATAC
partners of each metacell change. This script
  stage 'seacells' (one process per seed x condition; GPU as mdd_grn.py): reruns the exact mdd_grn.py random-pairing recipe for seed s
      (random_pairing, filter_mean_grn, PCA, run_SEACells with the same seeds) and saves the per-nucleus SEACell labels, the RNA
      pseudobulks and the filtered ATAC counts in the pairing order. Checks that the pseudobulks equal the saved C<s> unit.
  stage 'null': for each of the 5 partitions, draws --n_perm random permutations of the ATAC partners within each condition (= new
      random pairings with the same metacells), recomputes the enhancer-TG Spearman r across metacells exactly as
      fig3e_substitute.links (peak_tg_corr 'spearman'), and the agreement with the paired reference (Spearman across links), for
        pooled   case + control metacells together (as in Fig. 3E / supfig part A)
        Case, Control   each condition alone (removes the case-vs-control axis that random pairing keeps)
      The identity permutation must reproduce the C<s> link cache. ECLARE arms (H4B0-4) and C0-C4 are scored the same way from their
      saved pseudobulks. Set-mean null: averages of the link r over 5 null pairings (one per partition), as the 'mean of set' row.
Outputs: $OUTPATH/downstream/paired_grn/perm_null/{seacells/*.npz, null_agreement.csv, observed_agreement.csv, setmean_null.csv,
         summary.csv, summary.md}
  python part_a_permutation_null.py --stage seacells --seed 0 --condition Case
  python part_a_permutation_null.py --stage null --n_perm 200
"""
import os
import sys
import time
from argparse import ArgumentParser

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env, stable_seed, random_pairing
from mdd_data import load_group, unit_name
from scompreg_recompute import load_unit, peak_tg_corr
from mdd_links_vs_paired import paired_reference, TARGETS

_, OUTPATH, _ = setup_env()
R = os.path.join(OUTPATH, 'downstream', 'mdd_grn')
SUB = os.path.join(R, 'fig3e_substitute')
OUT = os.path.join(OUTPATH, 'downstream', 'paired_grn', 'perm_null')
SEX, CT, SEX_MATCH = 'female', 'ExN', 'substring'
CONDS = ['Case', 'Control']
ECL = [f'H4B{i}' for i in range(5)]
RND = [f'C{i}' for i in range(5)]


def log(msg):
    print(f'{time.strftime("%H:%M:%S")} {msg}', flush=True)


def pb_sum(X, codes, k):
    G = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(k, len(codes)))
    return G @ X


## ------------------------------------------------------------------------------------------------ stage 1: SEACells partitions

def stage_seacells(s, cond):
    import random as pyrandom
    import torch
    import scanpy as sc
    import anndata
    from eclare.data_utils import filter_mean_grn
    from eclare.post_hoc_utils import run_SEACells
    from mdd_grn import global_grn
    torch.set_num_threads(4)
    os.makedirs(os.path.join(OUT, 'seacells'), exist_ok=True)
    f = os.path.join(OUT, 'seacells', f'{s}_{cond}.npz')
    if os.path.exists(f):
        log(f'{f} exists'); return
    name = unit_name(SEX, CT, cond)
    seed = stable_seed(s, name)
    rna, atac = load_group(SEX, CT, cond, SEX_MATCH)
    rna_idx, atac_idx, _ = random_pairing(rna.n_obs, atac.n_obs, seed)
    rna_p, atac_p = rna[rna_idx].copy(), atac[atac_idx].copy()
    grn, rna_f, atac_f = filter_mean_grn(global_grn(), rna_p, atac_p)
    np.random.seed(seed); pyrandom.seed(seed); torch.manual_seed(seed)
    sc.pp.pca(rna_f, n_comps=50, random_state=0)
    tmp = os.path.join(OUT, 'seacells', f'tmp_{s}_{cond}'); os.makedirs(tmp, exist_ok=True)
    t0 = time.time()
    rna_sc, atac_sc = run_SEACells(rna_f, atac_f, build_kernel_on='X_pca', key='X_pca', save_dir=tmp)
    log(f'seed {s} {cond}: SEACells {time.time() - t0:.0f}s')
    order = pd.Index(rna_sc.obs_names.astype(str))
    codes = order.get_indexer(rna_f.obs['SEACell'].astype(str).values)
    assert (codes >= 0).all()
    n = np.bincount(codes, minlength=len(order)).astype(float)
    Xr = sp.csr_matrix(rna_f.X); Xa = sp.csr_matrix(atac_f.X)
    rna_pb = np.asarray((sp.diags(1 / n) @ pb_sum(Xr, codes, len(order))).todense())
    atac_pb = np.asarray((sp.diags(1 / n) @ pb_sum(Xa, codes, len(order))).todense())
    ## check against run_SEACells' own summaries, then against the saved C<s> unit (after mdd_grn's empty-metacell filter)
    d1 = np.abs(rna_pb - rna_sc.X.toarray()).max(); d2 = np.abs(atac_pb - atac_sc.X.toarray()).max()
    keep = (rna_pb.sum(1) > 0) & (atac_pb.sum(1) > 0)
    saved = os.path.join(R, f'C{s}', 'units', f'{SEX}_{CT}_{cond}')
    sr = anndata.read_h5ad(os.path.join(saved, 'seacells_rna.h5ad')).X; sa = anndata.read_h5ad(os.path.join(saved, 'seacells_atac.h5ad')).X
    sr = sr.toarray() if sp.issparse(sr) else sr; sa = sa.toarray() if sp.issparse(sa) else sa
    same_shape = sr.shape == rna_pb[keep].shape
    d3 = float(np.abs(rna_pb[keep] - sr).max()) if same_shape else np.nan
    d4 = float(np.abs(atac_pb[keep] - sa).max()) if same_shape else np.nan
    log(f'seed {s} {cond}: own-summary diff {d1:.2e} / {d2:.2e}; vs saved C{s}: shape {sr.shape} vs {rna_pb[keep].shape}, diff {d3:.2e} / {d4:.2e}')
    np.savez_compressed(f, codes=codes, n=n, rna_pb=rna_pb, atac_data=Xa.data, atac_indices=Xa.indices, atac_indptr=Xa.indptr,
                        atac_shape=np.array(Xa.shape), reproduces_saved=np.array([d3, d4]))


## ------------------------------------------------------------------------------------------------ stage 2: null

def link_r(Xr, Xa, g):
    return peak_tg_corr(Xr, Xa, g, 'spearman')


def agreement(r, refs, idx):
    s = pd.Series(r, index=idx)
    out = {}
    for t, ref in refs.items():
        X = pd.concat([s.rename('m'), ref], axis=1, join='inner').dropna()
        out[t] = spearmanr(X['m'], X['r_true_all'])[0]
    return out


def stage_null(n_perm, base_seed):
    grn = pd.read_pickle(os.path.join(R, 'P2', 'grn_filtered_index.pkl'))
    g = grn.drop_duplicates(['enhancer', 'TG']).copy()
    for c in ['TG_idx_in_data', 'enhancer_idx_in_data']:
        g[c] = g[c].astype(int)
    idx = pd.MultiIndex.from_frame(g[['enhancer', 'TG']])
    refs = {t: paired_reference(os.path.join(OUTPATH, 'downstream', 'paired_grn'), t) for t in TARGETS}

    ## observed: ECLARE and C0-C4 from their saved pseudobulks (pooled must equal the supfig link caches)
    obs = []
    for arm in ECL + RND:
        U = {c: load_unit(R, arm, f'{SEX}_{CT}', c)[:2] for c in CONDS}
        rs = {'pooled': link_r(np.vstack([U['Case'][0], U['Control'][0]]), np.vstack([U['Case'][1], U['Control'][1]]), g)}
        cache = pd.read_pickle(os.path.join(SUB, 'links', f'{arm}.pkl')).reindex(idx).values
        dmax = float(np.nanmax(np.abs(rs['pooled'] - cache)))
        for c in CONDS:
            rs[c] = link_r(U[c][0], U[c][1], g)
        for scope, r in rs.items():
            for t, v in agreement(r, refs, idx).items():
                obs.append(dict(arm=arm, set='ECLARE' if arm in ECL else 'random C0-C4', scope=scope, target=t, rho=v))
        log(f'{arm}: pooled r vs link cache max diff {dmax:.2e}')
    obs = pd.DataFrame(obs)
    obs.to_csv(os.path.join(OUT, 'observed_agreement.csv'), index=False)

    ## partitions
    P = {}
    for s in range(5):
        P[s] = {}
        for c in CONDS:
            z = np.load(os.path.join(OUT, 'seacells', f'{s}_{c}.npz'))
            Xa = sp.csr_matrix((z['atac_data'], z['atac_indices'], z['atac_indptr']), shape=tuple(z['atac_shape']))
            P[s][c] = dict(codes=z['codes'], n=z['n'], rna_pb=z['rna_pb'], Xa=Xa, rep=z['reproduces_saved'])
            log(f'partition {s} {c}: {len(z["n"])} metacells, reproduces saved C{s} (max diff RNA / ATAC) {z["reproduces_saved"]}')

    def perm_r(s, perms):
        """link r for one partition and one ATAC permutation per condition (None = identity = the C<s> pairing)"""
        Xr, Xa = {}, {}
        for c in CONDS:
            p = P[s][c]
            A = p['Xa'] if perms[c] is None else p['Xa'][perms[c]]
            apb = np.asarray((sp.diags(1 / p['n']) @ pb_sum(A, p['codes'], len(p['n']))).todense())
            keep = (p['rna_pb'].sum(1) > 0) & (apb.sum(1) > 0)
            Xr[c], Xa[c] = p['rna_pb'][keep], apb[keep]
        rs = {'pooled': link_r(np.vstack([Xr['Case'], Xr['Control']]), np.vstack([Xa['Case'], Xa['Control']]), g)}
        for c in CONDS:
            rs[c] = link_r(Xr[c], Xa[c], g)
        return rs

    ## identity permutation must reproduce C<s>
    for s in range(5):
        r0 = perm_r(s, {c: None for c in CONDS})['pooled']
        cache = pd.read_pickle(os.path.join(SUB, 'links', f'C{s}.pkl')).reindex(idx).values
        log(f'identity permutation of partition {s} vs C{s} link cache: max diff {np.nanmax(np.abs(r0 - cache)):.2e}')

    rng = np.random.default_rng(base_seed)
    null, R_sum = [], {}
    t0 = time.time()
    for i in range(n_perm):
        rows = {}
        for s in range(5):
            perms = {c: rng.permutation(P[s][c]['Xa'].shape[0]) for c in CONDS}
            rs = perm_r(s, perms)
            rows[s] = rs
            for scope, r in rs.items():
                for t, v in agreement(r, refs, idx).items():
                    null.append(dict(perm=i, partition=s, scope=scope, target=t, rho=v))
        ## set mean: one null pairing per partition, link r averaged (as the 'mean of set' row of the supfig)
        for scope in ['pooled'] + CONDS:
            rbar = np.mean([rows[s][scope] for s in range(5)], axis=0)
            for t, v in agreement(rbar, refs, idx).items():
                R_sum.setdefault('setmean', []).append(dict(perm=i, scope=scope, target=t, rho=v))
        if i % 10 == 0:
            log(f'perm {i + 1}/{n_perm} ({(time.time() - t0) / (i + 1):.1f}s per round of 5 partitions)')
            pd.DataFrame(null).to_csv(os.path.join(OUT, 'null_agreement.csv'), index=False)
    null = pd.DataFrame(null); null.to_csv(os.path.join(OUT, 'null_agreement.csv'), index=False)
    setm = pd.DataFrame(R_sum['setmean']); setm.to_csv(os.path.join(OUT, 'setmean_null.csv'), index=False)

    ## observed set means (ECLARE; C0-C4)
    om = []
    for name, arms in [('ECLARE', ECL), ('random C0-C4', RND)]:
        for scope in ['pooled'] + CONDS:
            rr = []
            for arm in arms:
                U = {c: load_unit(R, arm, f'{SEX}_{CT}', c)[:2] for c in CONDS}
                rr.append(link_r(np.vstack([U['Case'][0], U['Control'][0]]), np.vstack([U['Case'][1], U['Control'][1]]), g)
                          if scope == 'pooled' else link_r(U[scope][0], U[scope][1], g))
            for t, v in agreement(np.mean(rr, axis=0), refs, idx).items():
                om.append(dict(set=name, scope=scope, target=t, rho=v))
    om = pd.DataFrame(om)

    ## summary: empirical one-sided p per ECLARE pairing, (1 + #null >= obs) / (N + 1)
    S = []
    for (scope, t), d in obs.groupby(['scope', 'target']):
        nv = null[(null.scope == scope) & (null.target == t)].rho.values
        for _, row in d.iterrows():
            S.append(dict(scope=scope, target=t, arm=row.arm, set=row.set, rho=row.rho, null_mean=nv.mean(), null_sd=nv.std(ddof=1),
                          null_q95=np.quantile(nv, 0.95), null_max=nv.max(), n_null=len(nv),
                          p_emp=(1 + (nv >= row.rho).sum()) / (len(nv) + 1)))
        sv = setm[(setm.scope == scope) & (setm.target == t)].rho.values
        for _, row in om[(om.scope == scope) & (om.target == t)].iterrows():
            S.append(dict(scope=scope, target=t, arm='mean of set', set=row.set, rho=row.rho, null_mean=sv.mean(), null_sd=sv.std(ddof=1),
                          null_q95=np.quantile(sv, 0.95), null_max=sv.max(), n_null=len(sv),
                          p_emp=(1 + (sv >= row.rho).sum()) / (len(sv) + 1)))
    S = pd.DataFrame(S)
    S.to_csv(os.path.join(OUT, 'summary.csv'), index=False)
    with open(os.path.join(OUT, 'summary.md'), 'w') as f:
        f.write(f'# paired-data validation permutation null ({n_perm} x 5 partitions = {len(null) // (3 * len(TARGETS))} null pairings per scope)\n\n')
        f.write(S.round(4).to_markdown(index=False))
    log('done')
    print(S[S.set == 'ECLARE'].round(4).to_string())


def main():
    p = ArgumentParser()
    p.add_argument('--stage', choices=['seacells', 'null'], required=True)
    p.add_argument('--seed', type=int)
    p.add_argument('--condition', choices=CONDS)
    p.add_argument('--n_perm', type=int, default=200)
    p.add_argument('--perm_seed', type=int, default=20261204)
    a = p.parse_args()
    if a.stage == 'seacells':
        stage_seacells(a.seed, a.condition)
    else:
        stage_null(a.n_perm, a.perm_seed)


if __name__ == '__main__':
    main()
