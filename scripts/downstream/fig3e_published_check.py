"""
Does a rerun recover the published Fig. 3e network (female ExN)? Applies the published two-stage sc-compReg filters (gamma null on the
lower half of the likelihood ratios, 95th percentile; gene level, then triplet level among significant TGs; published statistics:
argsort peak-gene correlation, per-condition weights) to each arm's recomputed statistics
(scompreg_recompute.py --corr argsort --weights condition -> <arm>/recompute/female_ExN_argsort_condition.pkl), and reports:
ABHD17B gene-level percentile / pass, ABHD17B in-degree and rank among pruned TGs, NR4A2 targets, and for the published
ABHD17B triplets (NR4A2, EGR1, SOX2, NR3C1, PLAG1) their percentile and whether they are pruned.
(Same computation as the 2026-11-10 probe, REPORT §2 "Can the original filters be tuned".)

  python fig3e_published_check.py --arms P1s0 P2 N6 N6c0 ...  -> $OUTPATH/downstream/mdd_grn/fig3e_published_check/{arms,key}.csv
"""
import os
import pickle
from argparse import ArgumentParser

import numpy as np
import pandas as pd
from scipy.stats import gamma
from scipy.optimize import minimize

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
R = os.path.join(OUTPATH, 'downstream', 'mdd_grn')
KEY_TF = ['NR4A2', 'EGR1', 'SOX2', 'NR3C1', 'PLAG1']


def gamma_thr(lr, p=0.05, qmax=0.5):
    lr = np.asarray(lr, float); lr = lr[np.isfinite(lr)]
    probs = np.linspace(0.05, qmax, 10); emq = np.quantile(lr, probs)
    G = lambda x: np.inf if (x[0] <= 0 or x[1] <= 0) else np.sum((gamma.ppf(probs, x[0], scale=x[1]) - emq) ** 2)
    m, v = emq.mean(), emq.var()
    res = minimize(G, x0=[m * m / v, v / m], bounds=[(1e-8, None), (1e-8, None)], method='L-BFGS-B')
    return gamma.ppf(1 - p, res.x[0], scale=res.x[1])


def main():
    p = ArgumentParser()
    p.add_argument('--arms', nargs='+', required=True)
    p.add_argument('--outdir', default=os.path.join(R, 'fig3e_published_check'))
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    pub = pickle.load(open(os.path.join(OUTPATH, 'enrichment_analyses_16103846_41', 'mean_grn_df_filtered_pruned_dict.pkl'), 'rb'))['female']['ExN']
    pub_key = pub[(pub.TG == 'ABHD17B') & pub.TF.isin(KEY_TF)][['TF', 'enhancer']].drop_duplicates()
    rows, tfrows = [], []
    for arm in a.arms:
        f = os.path.join(R, arm, 'recompute', 'female_ExN_argsort_condition.pkl')
        if not os.path.exists(f):
            print(arm, 'missing', f); continue
        r = pickle.load(open(f, 'rb')); e, g = r['edges'].copy(), r['genes'].copy()
        gthr = gamma_thr(g.lr.values); sig = g.index[g.lr > gthr]
        es = e[e.TG.isin(sig)]; tthr = gamma_thr(es.lr.values); pr = es[es.lr > tthr]
        e['pct_all'] = e.lr.rank(pct=True); g_pct = g.lr.rank(pct=True)
        indeg = pr.drop_duplicates(['TF', 'TG']).groupby('TG').size().sort_values(ascending=False)
        nr = sorted(pr[pr.TF == 'NR4A2'].TG.unique().tolist())
        rows.append(dict(arm=arm, n_sigTG=len(sig), n_pruned_TF_TG=pr.drop_duplicates(['TF', 'TG']).shape[0],
                         ABHD17B_gene_pct=round(100 * g_pct.get('ABHD17B', np.nan), 1), ABHD17B_gene_pass='ABHD17B' in sig,
                         ABHD17B_indeg=int(indeg.get('ABHD17B', 0)),
                         ABHD17B_indeg_rank=(int(indeg.rank(ascending=False, method='min')['ABHD17B']) if 'ABHD17B' in indeg.index else None),
                         n_TG_pruned=len(indeg), top_hub=(f'{indeg.index[0]} {indeg.iloc[0]}' if len(indeg) else ''),
                         NR4A2_targets=';'.join(nr[:6]) + ('...' if len(nr) > 6 else ''),
                         NR4A2_to_ABHD17B=bool(((pr.TF == 'NR4A2') & (pr.TG == 'ABHD17B')).any())))
        for _, k in pub_key.iterrows():
            m = e[(e.TF == k.TF) & (e.TG == 'ABHD17B') & (e.enhancer == k.enhancer)]
            if len(m):
                tfrows.append(dict(arm=arm, TF=k.TF, enhancer=k.enhancer, pct=round(100 * m.pct_all.iloc[0], 1),
                                   pruned=bool(((pr.TF == k.TF) & (pr.TG == 'ABHD17B') & (pr.enhancer == k.enhancer)).any())))
    df = pd.DataFrame(rows); tf = pd.DataFrame(tfrows)
    df.to_csv(os.path.join(a.outdir, 'arms.csv'), index=False); tf.to_csv(os.path.join(a.outdir, 'key.csv'), index=False)
    pd.set_option('display.width', 250)
    print(df.to_string(index=False))
    if len(tf):
        print(tf.groupby(['arm', 'TF']).agg(pct=('pct', 'median'), pruned=('pruned', 'any')).unstack('TF').to_string())


if __name__ == '__main__':
    main()
