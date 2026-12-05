"""
paired-data validation (part A): are the enhancer-gene links inferred from ECLARE-paired MDD nuclei reproduced in genuinely paired multiome data?

MDD side (female ExN, mdd_grn.py arms): Spearman correlation across SEACell pseudobulks (case and control pooled) between the
accessibility of each brainSCOPE enhancer and the expression of its target gene, for the published run (P0), the ECLARE pairings
(P1s0, P1s1: published checkpoint as published; P2: eval mode; R6: published-regime retrain; N6: new regime) and random pairings
within the group (C0-C4, negative control).
Paired side: the same statistic in excitatory neurons of two public paired DLPFC multiomes (DLPFC_Anderson, DLPFC_Ma), computed
with the true pairing over all ExN nuclei (paired_grn_validation.py --reference_all).

Tests, on the links present in both:
  agreement   Spearman between the MDD and the paired-data link statistics, per arm (ECLARE arms vs random arms)
  supported   links supported in MDD (rule of the Fig. 3e substitute: |r| above the 99th / 97.5th percentile of the random-pairing
              |r| in >= 4 / 3 of 5 ECLARE arms, consistent sign): sign agreement and |r| in the paired data, vs the same rule
              applied to the random arms
  selected    links of the published Fig. 3e subnetwork and of the substitute network: paired-data percentile

  python mdd_links_vs_paired.py  -> $OUTPATH/downstream/paired_grn/{mdd_link_correlations.parquet, mdd_vs_paired_*.csv}
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env

OT = ['P0', 'P1s0', 'P1s1', 'P2', 'R6', 'N6']
RND = ['C0', 'C1', 'C2', 'C3', 'C4']
TARGETS = ['DLPFC_Anderson', 'DLPFC_Ma']


def mdd_link_correlations(outpath, variant='pooled'):
    """variant: 'pooled' (case and control SEACells together, as the Fig. 3e substitute), 'case' or 'control' only"""
    from scompreg_recompute import load_unit, peak_tg_corr
    root = os.path.join(outpath, 'downstream', 'mdd_grn')
    grn = pd.read_pickle(os.path.join(root, 'P2', 'grn_filtered_index.pkl'))
    g = grn.drop_duplicates(['enhancer', 'TG']).copy()
    for c in ['TG_idx_in_data', 'enhancer_idx_in_data']:
        g[c] = g[c].astype(int)
    C = {}
    for arm in OT + RND:
        try:
            Xr_c, Xa_c, _, _ = load_unit(root, arm, 'female_ExN', 'Case'); Xr_k, Xa_k, _, _ = load_unit(root, arm, 'female_ExN', 'Control')
        except Exception as e:
            print(f'{arm}: not available ({e})'); continue
        Xr, Xa = {'pooled': (np.vstack([Xr_c, Xr_k]), np.vstack([Xa_c, Xa_k])), 'case': (Xr_c, Xa_c), 'control': (Xr_k, Xa_k)}[variant]
        C[arm] = pd.Series(peak_tg_corr(Xr, Xa, g, 'spearman'),
                           index=pd.MultiIndex.from_frame(g[['enhancer', 'TG']]))
    return pd.DataFrame(C)


def support(M, arms, null_arms, q, k):
    thr = float(np.nanpercentile(M[null_arms].abs().values, q))
    strong = M[arms].abs() > thr; sgn = np.sign(M[arms])
    ok = (strong.sum(1) >= k) & (sgn.where(strong).sum(1).abs() == strong.sum(1))
    return ok, np.sign(M[arms].where(strong).mean(1))


def paired_reference(out, target, cls='ExN'):
    """Genuinely paired link statistic of a target: the mean over replicates of the half-split true-pairing estimates (r_true and
    r_true_other_half of paired_grn_validation.py: 60 SEACells each, independent nuclei within a replicate); falls back to the
    all-nuclei reference (--reference_all) when no half-split file exists."""
    import glob
    fs = sorted(glob.glob(os.path.join(out, 'links', f'{target}_[0-9]_{cls}.parquet')))
    if fs:
        cols = [pd.read_parquet(f).set_index(['enhancer', 'TG'])[['r_true', 'r_true_other_half']] for f in fs]
        ref = pd.concat(cols, axis=1).mean(1)
        print(f'{target}: paired reference = mean of {2 * len(fs)} half-split true-pairing estimates')
        return ref.rename('r_true_all')
    f = os.path.join(out, 'links', f'{target}_trueall_{cls}.parquet')
    return pd.read_parquet(f).set_index(['enhancer', 'TG'])['r_true_all'] if os.path.exists(f) else None


def main():
    _, outpath, _ = setup_env()
    out = os.path.join(outpath, 'downstream', 'paired_grn')
    agree, supp_rows, sel_rows = [], [], []
    for variant, t in [(v, t) for v in ['pooled', 'control', 'case'] for t in TARGETS]:
        mpath = os.path.join(out, 'mdd_link_correlations.parquet' if variant == 'pooled' else f'mdd_link_correlations_{variant}.parquet')
        if os.path.exists(mpath):
            M = pd.read_parquet(mpath)
        else:
            M = mdd_link_correlations(outpath, variant); M.to_parquet(mpath)
        ot = [a for a in OT if a in M]; rnd = [a for a in RND if a in M]
        ref = paired_reference(out, t)
        if ref is None:
            print(t, 'reference not ready'); continue
        X = M.join(ref, how='inner').dropna()
        print(t, len(X), 'shared links')
        for arm in ot + rnd:
            rho = spearmanr(X[arm], X['r_true_all'])[0]
            bs = [spearmanr(*X[[arm, 'r_true_all']].sample(frac=1, replace=True, random_state=b).values.T)[0] for b in range(200)]
            agree.append(dict(variant=variant, target=t, arm=arm, kind='ECLARE' if arm in ot else 'random', n_links=len(X), rho=rho,
                              ci_low=np.percentile(bs, 2.5), ci_high=np.percentile(bs, 97.5)))
        for name, eclare_mean in [('ECLARE mean (P1s0,P1s1,P2,R6,N6)', X[[a for a in ot if a != 'P0']].mean(1)), ('random mean', X[rnd].mean(1))]:
            agree.append(dict(variant=variant, target=t, arm=name, kind='consensus', n_links=len(X), rho=spearmanr(eclare_mean, X['r_true_all'])[0]))
        for rule, q, k in [('99th pct, >=4/5', 99, 4), ('97.5th pct, >=3/5', 97.5, 3)]:
            arms5 = [a for a in ot if a != 'P0'][:5]
            for kind, arms, null in [('ECLARE arms', arms5, rnd), ('random arms (null)', rnd, arms5)]:
                ok, sgn = support(X, arms, rnd if kind == 'ECLARE arms' else rnd, q, k)
                r = X.loc[ok, 'r_true_all']
                same = (np.sign(r) == sgn[ok]).mean() if ok.any() else np.nan
                supp_rows.append(dict(variant=variant, target=t, rule=rule, arms=kind, n_supported=int(ok.sum()), sign_agreement=same,
                                      mean_r_paired_signed=float((r * sgn[ok]).mean()) if ok.any() else np.nan,
                                      mean_abs_r_paired=float(r.abs().mean()) if ok.any() else np.nan,
                                      mean_abs_r_paired_all=float(X['r_true_all'].abs().mean()),
                                      mw_p_abs=float(mannwhitneyu(r.abs(), X.loc[~ok, 'r_true_all'].abs(), alternative='greater').pvalue) if ok.sum() > 2 else np.nan))
        ## selected networks
        from paired_grn_validation import published_fig3e_links, substitute_links
        grn = pd.read_pickle(os.path.join(outpath, 'downstream', 'mdd_grn', 'P2', 'grn_filtered_index.pkl'))
        sub = os.path.join(outpath, 'downstream', 'mdd_grn', 'fig3e_substitute')
        sel = pd.concat([published_fig3e_links(outpath), substitute_links([os.path.join(sub, 'substitute_de_tfs.csv'), os.path.join(sub, 'substitute_draft.csv')], grn)])
        allabs = X['r_true_all'].abs().values
        for net, s in sel.groupby('network'):
            keys = pd.MultiIndex.from_frame(s[['enhancer', 'TG']].drop_duplicates())
            r = X['r_true_all'].reindex(keys).dropna()
            m = X.reindex(keys).dropna()
            sel_rows.append(dict(variant=variant, target=t, network=net, n_links=len(r), mean_r_paired=float(r.mean()), mean_abs_r_paired=float(r.abs().mean()),
                                 mean_pct_abs=float(np.mean([(allabs < abs(v)).mean() for v in r])),
                                 frac_positive=float((r > 0).mean()),
                                 sign_agree_with_mdd_eclare=float((np.sign(m['r_true_all']) == np.sign(m[[a for a in ot if a != 'P0']].mean(1))).mean()) if len(m) else np.nan,
                                 mw_p_abs_vs_all=float(mannwhitneyu(r.abs(), X['r_true_all'].abs(), alternative='greater').pvalue) if len(r) > 2 else np.nan))
    for name, rows in [('agreement', agree), ('supported', supp_rows), ('selected', sel_rows)]:
        df = pd.DataFrame(rows); df.to_csv(os.path.join(out, f'mdd_vs_paired_{name}.csv'), index=False)
        print(df.round(3).to_string())


if __name__ == '__main__':
    main()
