"""
Recompute the sc-compReg statistics of mdd_grn.py from its saved SEACell pseudobulks, with the TF-peak weights either as
published or shared between conditions, plus a coupling-only test.

Published weights (`--weights condition`, data_utils.get_scompreg_loglikelihood[_full]): for each target gene (TG), the
weights of its TF-peak pairs, BI = motif score x peak-TG correlation x distance weight, are divided by their signed sum,
computed separately in cases and in controls. When that sum is close to zero in one condition, every TFRP of the TG is
rescaled in that condition only, so all its TF-peak-TG triplets get large likelihood ratios (LR) and the TG becomes a hub
of the pruned network. `--weights pooled` computes the peak-TG correlations once on the pooled case + control pseudobulks,
so both conditions share the same weights. With shared weights the triplet-level LR does not depend on the weight at all
(it is invariant to rescaling of the TFRP), and the gene-level LR depends only on the relative weights.

Statistics (per triplet = TF-peak-TG, and per TG with the TFRP summed over its triplets):
  lr        published sc-compReg LR: TFRP ~ TG regressed separately in cases and controls vs pooled (slope, intercept, variance).
            Sensitive to case-control shifts of TF expression and peak accessibility, which random pairing preserves.
  coupling  TG ~ condition + TFRP + condition:TFRP; F statistic of the interaction (signed by the change of slope, case -
            control). Tests only whether the TFRP-TG coupling changes, which is what pairing should inform.
  coupling_tf  the same with the TF expression in place of the TFRP (RNA only, does not use the ATAC partners): the part of
            `coupling` that pairing cannot have contributed.
  corrdiff  Fisher z of the change in TFRP-TG correlation (case - control). Unlike the slope in `coupling`, it is not
            changed by rescaling the TFRP within a condition, e.g. by a lower TF expression in cases.
  corrdiff_tf  the same, RNA only.

  python scompreg_recompute.py --arms P1s0 P1s1 P2 N6 C0 --group female_ExN --corr spearman --weights pooled
Outputs: $OUTPATH/downstream/mdd_grn/<arm>/recompute/<group>_<corr>_<weights>.pkl (dict of edges / genes DataFrames)
"""
import os
import sys
import pickle
import argparse
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env


def load_unit(root, arm, group, condition):
    import anndata
    udir = os.path.join(root, arm, 'units', f'{group}_{condition}')
    rna = anndata.read_h5ad(os.path.join(udir, 'seacells_rna.h5ad')).X
    atac = anndata.read_h5ad(os.path.join(udir, 'seacells_atac.h5ad')).X
    with open(os.path.join(udir, 'scompreg.pkl'), 'rb') as f:
        u = pickle.load(f)
    to_dense = lambda x: np.asarray(x.toarray() if sp.issparse(x) else x, dtype=np.float64)
    return to_dense(rna), to_dense(atac), set(u['tgs']), set(u['tfs'])


def column_transform(X, cols, corr):
    """Per-column ranks ('spearman', average ties) or stable argsort outputs ('argsort', as published), centred."""
    sub = X[:, cols]
    T = rankdata(sub, axis=0) if corr == 'spearman' else np.argsort(sub, axis=0, kind='stable').astype(np.float64)
    return T - T.mean(0, keepdims=True)


def peak_tg_corr(X_rna, X_atac, grn, corr):
    """Correlation over pseudobulks between each triplet's peak and TG (argsort: Pearson of argsort outputs, as published)."""
    peaks, pinv = np.unique(grn['enhancer_idx_in_data'].values, return_inverse=True)
    tgs, tinv = np.unique(grn['TG_idx_in_data'].values, return_inverse=True)
    P = column_transform(X_atac, peaks, corr); G = column_transform(X_rna, tgs, corr)
    num = np.einsum('ij,ij->j', P[:, pinv], G[:, tinv])
    den = np.sqrt((P ** 2).sum(0)[pinv] * (G ** 2).sum(0)[tinv])
    with np.errstate(divide='ignore', invalid='ignore'):
        r = num / den
    return np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)


def sse(Sxx, Syy, Sxy):
    """Residual sum of squares of the least-squares fit (with intercept), from centred sums; NaN when x has no variance."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(Sxx > 0, Syy - Sxy ** 2 / Sxx, np.nan)


def recompute(root, arm, group, corr, weights, chunk=20000):
    Xr_c, Xa_c, tgs, tfs = load_unit(root, arm, group, 'Case')
    Xr_k, Xa_k, tgs_k, tfs_k = load_unit(root, arm, group, 'Control')
    grn = pd.read_pickle(os.path.join(root, arm, 'grn_filtered_index.pkl'))
    grn = grn[grn['TG'].isin(tgs & tgs_k) & grn['TF'].isin(tfs & tfs_k)].copy()
    for c in ['TF_idx_in_data', 'TG_idx_in_data', 'enhancer_idx_in_data']:
        grn[c] = grn[c].astype(int)

    ## triplet weights BI = motif score x peak-TG correlation x distance weight, normalised per TG
    base = grn['motif_score_norm'].values * grn['weight'].values
    tg_codes, tg_names = pd.factorize(grn['TG'])
    def normalise(bi):
        s = np.bincount(tg_codes, weights=bi, minlength=len(tg_names))
        with np.errstate(divide='ignore', invalid='ignore'):
            return bi / s[tg_codes], s
    if weights == 'condition':
        BI_c, s_c = normalise(base * peak_tg_corr(Xr_c, Xa_c, grn, corr))
        BI_k, s_k = normalise(base * peak_tg_corr(Xr_k, Xa_k, grn, corr))
    else:
        BI_c, s_c = normalise(base * peak_tg_corr(np.vstack([Xr_c, Xr_k]), np.vstack([Xa_c, Xa_k]), grn, corr))
        BI_k, s_k = BI_c, s_c

    ## triplet-level statistics, and the per-TG sums of the TFRPs
    tf_i, pk_i, tg_i = (grn[c].values for c in ['TF_idx_in_data', 'enhancer_idx_in_data', 'TG_idx_in_data'])
    lr, cp, ct, cz, czt = (np.empty(len(grn)) for _ in range(5))
    G_c = np.zeros((Xr_c.shape[0], len(tg_names))); G_k = np.zeros((Xr_k.shape[0], len(tg_names)))
    for s in range(0, len(grn), chunk):
        e = slice(s, min(s + chunk, len(grn)))
        T_c = Xr_c[:, tf_i[e]] * Xa_c[:, pk_i[e]] * BI_c[e]; T_k = Xr_k[:, tf_i[e]] * Xa_k[:, pk_i[e]] * BI_k[e]
        Y_c = Xr_c[:, tg_i[e]]; Y_k = Xr_k[:, tg_i[e]]
        lr[e] = _paired_lr(Y_c, T_c, Y_k, T_k)
        cp[e] = _paired_coupling(Y_c, T_c, Y_k, T_k)
        ct[e] = _paired_coupling(Y_c, Xr_c[:, tf_i[e]], Y_k, Xr_k[:, tf_i[e]])  # RNA only: TF expression instead of the TFRP
        cz[e] = _paired_corrdiff(Y_c, T_c, Y_k, T_k)
        czt[e] = _paired_corrdiff(Y_c, Xr_c[:, tf_i[e]], Y_k, Xr_k[:, tf_i[e]])
        S = sp.csr_matrix((np.ones(e.stop - e.start), (np.arange(e.stop - e.start), tg_codes[e])), shape=(e.stop - e.start, len(tg_names)))
        G_c += np.nan_to_num(T_c) @ S; G_k += np.nan_to_num(T_k) @ S
    edges = grn[['TF', 'enhancer', 'TG']].copy(); edges['lr'] = lr; edges['coupling'] = cp; edges['coupling_tf'] = ct
    edges['corrdiff'] = cz; edges['corrdiff_tf'] = czt

    ## gene level
    tg_idx = grn.groupby('TG', sort=False)['TG_idx_in_data'].first().reindex(tg_names).values
    Y_c, Y_k = Xr_c[:, tg_idx], Xr_k[:, tg_idx]
    genes = pd.DataFrame(index=pd.Index(tg_names, name='TG'))
    genes['lr'] = _paired_lr(Y_c, G_c, Y_k, G_k); genes['coupling'] = _paired_coupling(Y_c, G_c, Y_k, G_k)
    genes['norm_case'] = s_c; genes['norm_control'] = s_k; genes['n_triplets'] = np.bincount(tg_codes)
    return dict(edges=edges, genes=genes, arm=arm, group=group, corr=corr, weights=weights)


def _paired_lr(Y_c, T_c, Y_k, T_k):
    """Column-wise published LR, regressing TFRP column j on TG column j."""
    n_c, n_k = Y_c.shape[0], Y_k.shape[0]
    def e(Y, T):
        Yc = Y - Y.mean(0); Tc = T - T.mean(0)
        return sse((Yc ** 2).sum(0), (Tc ** 2).sum(0), (Yc * Tc).sum(0)) / len(Y)
    with np.errstate(divide='ignore', invalid='ignore'):
        return (n_c + n_k) * np.log(e(np.vstack([Y_c, Y_k]), np.vstack([T_c, T_k]))) - n_c * np.log(e(Y_c, T_c)) - n_k * np.log(e(Y_k, T_k))


def _paired_coupling(Y_c, T_c, Y_k, T_k):
    """Column-wise signed interaction F for TG column j ~ condition * TFRP column j."""
    def sums(Y, T):
        Yc = Y - Y.mean(0); Tc = T - T.mean(0)
        return (Tc ** 2).sum(0), (Yc ** 2).sum(0), (Tc * Yc).sum(0)
    Sxx_c, Syy_c, Sxy_c = sums(Y_c, T_c); Sxx_k, Syy_k, Sxy_k = sums(Y_k, T_k)
    with np.errstate(divide='ignore', invalid='ignore'):
        full = sse(Sxx_c, Syy_c, Sxy_c) + sse(Sxx_k, Syy_k, Sxy_k)
        red = Syy_c + Syy_k - (Sxy_c + Sxy_k) ** 2 / (Sxx_c + Sxx_k)
        F = (red - full) / (full / (Y_c.shape[0] + Y_k.shape[0] - 4))
        return np.sign(Sxy_c / Sxx_c - Sxy_k / Sxx_k) * F


def _paired_corrdiff(Y_c, T_c, Y_k, T_k):
    """Column-wise Fisher z of the difference in Pearson correlation (case - control) between TG column j and TFRP column j.
    Unlike `coupling`, invariant to a rescaling of the TFRP or TG within a condition (e.g. lower TF expression in cases)."""
    def r(Y, T):
        Yc = Y - Y.mean(0); Tc = T - T.mean(0)
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.clip((Yc * Tc).sum(0) / np.sqrt((Yc ** 2).sum(0) * (Tc ** 2).sum(0)), -0.999999, 0.999999)
    return (np.arctanh(r(Y_c, T_c)) - np.arctanh(r(Y_k, T_k))) / np.sqrt(1 / (Y_c.shape[0] - 3) + 1 / (Y_k.shape[0] - 3))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arms', nargs='+', required=True)
    p.add_argument('--group', default='female_ExN')
    p.add_argument('--corr', choices=['argsort', 'spearman'], default='spearman')
    p.add_argument('--weights', choices=['condition', 'pooled'], default='pooled')
    a = p.parse_args()
    _, outpath, _ = setup_env()
    root = os.path.join(outpath, 'downstream', 'mdd_grn')
    for arm in a.arms:
        res = recompute(root, arm, a.group, a.corr, a.weights)
        d = os.path.join(root, arm, 'recompute'); os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f'{a.group}_{a.corr}_{a.weights}.pkl'), 'wb') as f:
            pickle.dump(res, f)
        print(f'{arm} {a.group} {a.corr}/{a.weights}: {len(res["edges"])} triplets, {len(res["genes"])} TGs', flush=True)


if __name__ == '__main__':
    main()
