"""
R2.7 part A for sets of ECLARE pairings (OT rules): are the female ExN enhancer-TG links of each set reproduced in genuinely paired
DLPFC multiomes? Same statistics as mdd_links_vs_paired.py, from the link cache of fig3e_substitute.py (pooled case + control SEACells):
  agreement   Spearman between each arm's MDD link r and the paired-data r (true pairing; mean of half-split estimates), and for the
              mean of each set's arms
  supported   links supported by the set (Fig. 3e substitute rule: |r| > 97.5th percentile of random |r| in >= 3 of 5 arms, same
              sign): number, sign agreement and |r| in the paired data
  network     the set's substitute network (DE TFs -> DE targets; all supported enhancers of its TF-TG edges): paired-data percentile
              of |r| and fraction positive

  python consensus_links_vs_paired.py [--k 4 --tag _k4] --sets original=P1s0,P1s1,P2,N6,R6 consensus=N6c0,...
Outputs: $OUTPATH/downstream/paired_grn/consensus_{agreement,supported,network}.csv
"""
import os
import sys
from argparse import ArgumentParser

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mdd_links_vs_paired import paired_reference, TARGETS
from fig3e_substitute import links, build, support, R, SUB

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')


def main():
    p = ArgumentParser()
    p.add_argument('--sets', nargs='+', required=True)
    p.add_argument('--random', nargs='+', default=['C0', 'C1', 'C2', 'C3', 'C4'])
    p.add_argument('--k', type=int, default=3, help='number of supporting arms (Fig. 3e main panel: 4 since 2026-11-23)')
    p.add_argument('--tag', default='', help='suffix of the output files')
    a = p.parse_args()
    sets = {n: v.split(',') for n, v in (s.split('=', 1) for s in a.sets)}
    out = os.path.join(OUTPATH, 'downstream', 'paired_grn')
    de = pd.read_pickle(os.path.join(SUB, 'deseq2_female_ExN_relabelled.pkl')).dropna(subset=['padj'])
    grn = pd.read_pickle(os.path.join(R, 'P2', 'grn_filtered_index.pkl'))
    g = grn.drop_duplicates(['enhancer', 'TG']).copy()
    for c in ['TG_idx_in_data', 'enhancer_idx_in_data']:
        g[c] = g[c].astype(int)
    ntg = grn.groupby('TF').TG.nunique()
    arms = list(dict.fromkeys(sum(sets.values(), []) + a.random))
    M = pd.concat([links(x, g) for x in arms], axis=1)
    thr = float(np.nanpercentile(M[a.random].abs().values, 97.5))
    agree, supp, netrows = [], [], []
    for t in TARGETS:
        ref = paired_reference(out, t)
        X = M.join(ref, how='inner').dropna()
        allabs = X['r_true_all'].abs().values
        for name, arms_s in list(sets.items()) + [('random', a.random)]:
            for arm in arms_s:
                agree.append(dict(target=t, set=name, arm=arm, rho=spearmanr(X[arm], X['r_true_all'])[0]))
            agree.append(dict(target=t, set=name, arm='mean of set', rho=spearmanr(X[arms_s].mean(1), X['r_true_all'])[0]))
            ok = support(X, arms_s, thr, a.k)
            sgn = np.sign(X.loc[ok, arms_s].where(X.loc[ok, arms_s].abs() > thr).mean(1))
            r = X.loc[ok, 'r_true_all']
            supp.append(dict(target=t, set=name, n_supported=int(ok.sum()), sign_agreement=float((np.sign(r) == sgn).mean()) if ok.any() else np.nan,
                             mean_abs_r_paired=float(r.abs().mean()) if ok.any() else np.nan, mean_abs_r_all=float(np.mean(allabs))))
            if name == 'random':
                continue
            _, _, TFS, _ = build(M, arms_s, a.random, de, grn, ntg, k=a.k)
            sup = support(M, arms_s, thr, a.k)
            e = grn[grn.TF.isin(TFS)].copy()
            e['sup'] = sup.reindex(pd.MultiIndex.from_frame(e[['enhancer', 'TG']])).fillna(False).values
            e = e[e.sup & e.TG.isin(de.index[de.padj < 0.05])]
            keys = pd.MultiIndex.from_frame(e[['enhancer', 'TG']].drop_duplicates())
            rr = X['r_true_all'].reindex(keys).dropna()
            netrows.append(dict(target=t, set=name, n_links=len(rr), mean_pct_abs=float(np.mean([(allabs < abs(v)).mean() for v in rr])) if len(rr) else np.nan,
                                frac_positive=float((rr > 0).mean()) if len(rr) else np.nan))
    for name, rows in [('agreement', agree), ('supported', supp), ('network', netrows)]:
        df = pd.DataFrame(rows); df.to_csv(os.path.join(out, f'consensus_{name}{a.tag}.csv'), index=False)
        pd.set_option('display.width', 200)
        if name == 'agreement':
            print(df.groupby(['target', 'set']).rho.agg(['min', 'max']).round(3).to_string())
            print(df[df.arm == 'mean of set'].round(3).to_string(index=False))
        else:
            print(df.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
