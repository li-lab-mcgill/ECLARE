"""
Fig. 3e substitute network (female ExN), rebuilt for any set of ECLARE pairings, with the rules fixed on 2026-11-10
(REVISION_FINDINGS §3; REPORT §2):

  TFs      donor-level DE (pyDESeq2 ~ Batch + Condition, correctly relabelled) padj < 0.05 and |log2FC| >= 1, >= 20 brainSCOPE targets
  targets  DE genes (padj < 0.05)
  edges    brainSCOPE TF-enhancer-TG triplets whose enhancer-TG Spearman correlation over pooled (case + control) SEACells pseudobulks
           exceeds the 97.5th percentile of |r| under random pairing (all random arms), with the same sign, in >= 3 of the set's
           pairings (5 per set)

For each set: network, edges per TF, EGR1 rank, number of supported enhancer-TG links (and the same rule applied to the random
arms), overlap with the reference set's network; sensitivity grid (TF |log2FC|, link percentile / recurrence, target padj) as in
the original sweep; agreement of enhancer-TG correlations between arms.

  python fig3e_substitute.py --sets original=P1s0,P1s1,P2,N6,R6 argmax=N6,N6s1,N6s2,N6s3,N6s4 consensus=N6c0,... loso=N6l0,...
Outputs: $OUTPATH/downstream/mdd_grn/fig3e_substitute/compare/ (links cache in links/<arm>.pkl)
"""
import os
import sys
import itertools
from argparse import ArgumentParser

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scompreg_recompute import load_unit, peak_tg_corr

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
R = os.path.join(OUTPATH, 'downstream', 'mdd_grn')
SUB = os.path.join(R, 'fig3e_substitute')
GROUP = 'female_ExN'


def links(arm, grn_links):
    """enhancer-TG Spearman r over the pooled case + control SEACells pseudobulks of an arm (cached)"""
    f = os.path.join(SUB, 'links', f'{arm}.pkl')
    if os.path.exists(f):
        return pd.read_pickle(f)
    Xr_c, Xa_c, _, _ = load_unit(R, arm, GROUP, 'Case')
    Xr_k, Xa_k, _, _ = load_unit(R, arm, GROUP, 'Control')
    r = pd.Series(peak_tg_corr(np.vstack([Xr_c, Xr_k]), np.vstack([Xa_c, Xa_k]), grn_links, 'spearman'),
                  index=pd.MultiIndex.from_frame(grn_links[['enhancer', 'TG']]), name=arm)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    r.to_pickle(f)
    return r


def support(M, arms, thr, k):
    strong = M[arms].abs() > thr
    sgn = np.sign(M[arms])
    return (strong.sum(1) >= k) & (sgn.where(strong).sum(1).abs() == strong.sum(1))


def build(M, arms, rnd, de, grn, ntg, q=97.5, k=3, lfc=1.0, tg_padj=0.05):
    thr = float(np.nanpercentile(M[rnd].abs().values, q))
    sup = support(M, arms, thr, k)
    tfde = de.reindex(ntg.index[ntg >= 20]).dropna(subset=['padj'])
    TFS = tfde.index[(tfde.padj < 0.05) & (tfde.log2FoldChange.abs() >= lfc)]
    e = grn[grn.TF.isin(TFS)].copy()
    e['sup'] = sup.reindex(pd.MultiIndex.from_frame(e[['enhancer', 'TG']])).fillna(False).values
    net = e[e.sup & e.TG.isin(de.index[de.padj < tg_padj])].drop_duplicates(['TF', 'TG'])
    return thr, int(sup.sum()), list(TFS), net


def main():
    p = ArgumentParser()
    p.add_argument('--sets', nargs='+', required=True, help='<name>=<arm>,<arm>,... (first set = reference)')
    p.add_argument('--random', nargs='+', default=['C0', 'C1', 'C2', 'C3', 'C4'])
    p.add_argument('--outdir', default=os.path.join(SUB, 'compare'))
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    sets = dict(s.split('=', 1) for s in a.sets)
    sets = {n: v.split(',') for n, v in sets.items()}
    ref = list(sets)[0]

    de = pd.read_pickle(os.path.join(SUB, 'deseq2_female_ExN_relabelled.pkl')).dropna(subset=['padj'])
    grn = pd.read_pickle(os.path.join(R, 'P2', 'grn_filtered_index.pkl'))
    g = grn.drop_duplicates(['enhancer', 'TG']).copy()
    for c in ['TG_idx_in_data', 'enhancer_idx_in_data']:
        g[c] = g[c].astype(int)
    ntg = grn.groupby('TF').TG.nunique()
    arms = list(dict.fromkeys(sum(sets.values(), []) + a.random))
    M = pd.concat([links(x, g) for x in arms], axis=1)

    ## agreement of the link correlations between arms
    agree = pd.DataFrame([dict(a=x, b=y, rho=spearmanr(M[x], M[y])[0]) for x, y in itertools.combinations(arms, 2)])
    agree.to_csv(os.path.join(a.outdir, 'link_agreement.csv'), index=False)
    per_arm = pd.DataFrame({'median_abs_r': M.abs().median(), 'frac_abs_r_gt_0.3': (M.abs() > 0.3).mean()})
    per_arm.to_csv(os.path.join(a.outdir, 'link_strength.csv'))

    rows, nets, grid = [], {}, []
    for name, arms_s in sets.items():
        thr, nsup, TFS, net = build(M, arms_s, a.random, de, grn, ntg)
        nets[name] = net
        vc = net.TF.value_counts()
        rows.append(dict(set=name, arms=','.join(arms_s), thr=round(thr, 3), links_supported=nsup, n_TF=len(TFS), TF_with_edges=len(vc),
                         n_TG=net.TG.nunique(), n_edges=len(net), EGR1=int(vc.get('EGR1', 0)),
                         EGR1_rank=(int(vc.rank(ascending=False, method='min')['EGR1']) if 'EGR1' in vc else None),
                         JUND=int(vc.get('JUND', 0)), top3=', '.join(f'{t} {n}' for t, n in vc.head(3).items()),
                         edges_per_TF='; '.join(f'{t} {n}' for t, n in vc.items())))
        net.merge(de[['log2FoldChange', 'padj']], left_on='TG', right_index=True).to_csv(os.path.join(a.outdir, f'network_{name}.csv'), index=False)
        for lfc in [1.0, 0.75, 0.585, 0.5]:
            for q, k in [(97.5, 3), (95, 3), (97.5, 2)]:
                for tgp in [0.05, 0.1]:
                    _, ns, TFS_g, n_g = build(M, arms_s, a.random, de, grn, ntg, q, k, lfc, tgp)
                    v = n_g.TF.value_counts()
                    grid.append(dict(set=name, lfc=lfc, q=q, k=k, tg_padj=tgp, links=ns, n_edges=len(n_g), n_TG=n_g.TG.nunique(),
                                     EGR1=int(v.get('EGR1', 0)),
                                     EGR1_rank=(int(v.rank(ascending=False, method='min')['EGR1']) if 'EGR1' in v else None),
                                     top3=', '.join(f'{t} {n}' for t, n in v.head(3).items())))
    ## the same rule applied to the random arms (5 random pairings in place of the ECLARE ones)
    thr_r = float(np.nanpercentile(M[a.random].abs().values, 97.5))
    rows.append(dict(set='random (null)', arms=','.join(a.random), thr=round(thr_r, 3),
                     links_supported=int(support(M, a.random, thr_r, 3).sum())))
    summ = pd.DataFrame(rows)
    ## overlap with the reference network
    key = lambda n: set(zip(n.TF, n.TG))
    for i, r in summ.iterrows():
        if r.set in nets:
            A, B = key(nets[ref]), key(nets[r.set])
            summ.loc[i, f'edges_shared_with_{ref}'] = len(A & B)
            summ.loc[i, f'jaccard_edges_{ref}'] = round(len(A & B) / max(1, len(A | B)), 3)
            summ.loc[i, f'jaccard_TG_{ref}'] = round(len(set(nets[ref].TG) & set(nets[r.set].TG)) / max(1, len(set(nets[ref].TG) | set(nets[r.set].TG))), 3)
    summ.to_csv(os.path.join(a.outdir, 'summary.csv'), index=False)
    pd.DataFrame(grid).to_csv(os.path.join(a.outdir, 'sensitivity.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 80)
    print(summ.drop(columns=['arms', 'edges_per_TF']).to_string(index=False))
    print('\nedges per TF:'); [print(f'  {r.set}: {r.edges_per_TF}') for r in summ.itertuples() if isinstance(r.edges_per_TF, str)]
    print('\nlink strength per arm:\n', per_arm.round(3).to_string())
    print('\nEGR1 rank over the sensitivity grid (min / median / max):')
    gd = pd.DataFrame(grid)
    print(gd.groupby('set').EGR1_rank.agg(['min', 'median', 'max']).to_string())


if __name__ == '__main__':
    main()
