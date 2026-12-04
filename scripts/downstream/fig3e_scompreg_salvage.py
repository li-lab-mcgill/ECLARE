"""
Can sc-compReg (the submitted GRN method) still select the Fig. 3e network reproducibly? (user question 2026-11-23)
Female ExN, Fig. 2/3 model seeds N4l0-N4l4 (LOSO consensus OT, 4 human brain teachers) vs random pairing within group (C0-C4).
Inputs: scompreg_recompute.py outputs <arm>/recompute/female_ExN_{argsort_condition, spearman_pooled}.pkl.
  1  reproducibility: two-stage gamma filter (as submitted) per arm -> Jaccard of retained TGs / TF-TG edges; Spearman of gene LR
  2  recurrence rule: TGs / triplets passing in >= k of 5 arms, ECLARE vs random (false support)
  3  GSEA route: prerank of tested TGs by gene LR vs MDD-DN, leading edge recurrence; network from it
  4  hybrids: substitute network (network_loso.csv) edges ranked / restricted by sc-compReg
  python fig3e_scompreg_salvage.py -> $OUTPATH/downstream/mdd_grn/fig3e_scompreg/
"""
import os
import sys
import pickle
import itertools
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from fig3e_published_check import gamma_thr
from common import setup_env
setup_env()

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
R = os.path.join(OUTPATH, 'downstream', 'mdd_grn')
OUT = os.path.join(R, 'fig3e_scompreg'); os.makedirs(OUT, exist_ok=True)
ECL = [f'N4l{i}' for i in range(5)]
RND = [f'C{i}' for i in range(5)]
PUB = ['P1s0', 'P1s1']
MODES = ['argsort_condition', 'spearman_pooled']
SUB = os.path.join(R, 'fig3e_substitute')


def load(arm, mode):
    f = os.path.join(R, arm, 'recompute', f'female_ExN_{mode}.pkl')
    return pickle.load(open(f, 'rb')) if os.path.exists(f) else None


def two_stage(r):
    g, e = r['genes'], r['edges']
    lr = g.lr.replace([np.inf, -np.inf], np.nan).dropna()
    sig = set(lr.index[lr > gamma_thr(lr.values)])
    es = e[e.TG.isin(sig)]
    el = es.lr.replace([np.inf, -np.inf], np.nan)
    pr = es[el > gamma_thr(el.dropna().values)]
    return sig, set(map(tuple, pr[['TF', 'TG']].drop_duplicates().values)), set(map(tuple, pr[['TF', 'enhancer', 'TG']].values))


def jac(a, b):
    return len(a & b) / max(1, len(a | b))


def pair_stats(arms_a, arms_b, d, same):
    prs = list(itertools.combinations(arms_a, 2)) if same else list(itertools.product(arms_a, arms_b))
    return np.mean([d(x, y) for x, y in prs]) if prs else np.nan


def main():
    rows1, rows2 = [], []
    data = {m: {a: load(a, m) for a in ECL + RND + PUB} for m in MODES}
    for m in MODES:
        D = {a: r for a, r in data[m].items() if r is not None}
        F = {a: two_stage(r) for a, r in D.items()}
        LR = {a: r['genes'].lr.replace([np.inf, -np.inf], np.nan) for a, r in D.items()}
        TLR = {a: r['edges'].set_index(['TF', 'enhancer', 'TG']).lr.replace([np.inf, -np.inf], np.nan) for a, r in D.items()}
        def rho(x, y):
            s = pd.concat([LR[x], LR[y]], axis=1).dropna(); return spearmanr(s.iloc[:, 0], s.iloc[:, 1])[0]
        def trho(x, y):
            s = pd.concat([TLR[x], TLR[y]], axis=1, join='inner').dropna(); return spearmanr(s.iloc[:, 0], s.iloc[:, 1])[0]
        e_ = [a for a in ECL if a in D]; r_ = [a for a in RND if a in D]; p_ = [a for a in PUB if a in D]
        for name, A, B, same in [('ECLARE seeds', e_, None, True), ('random arms', r_, None, True), ('ECLARE vs random', e_, r_, False),
                                 ('submitted procedure, 2 seeds', p_, None, True)]:
            if (same and len(A) < 2) or (not same and not (A and B)):
                continue
            rows1.append(dict(mode=m, comparison=name,
                              n_TG=np.mean([len(F[a][0]) for a in A]), n_edges=np.mean([len(F[a][1]) for a in A]),
                              jaccard_TG=pair_stats(A, B, lambda x, y: jac(F[x][0], F[y][0]), same),
                              jaccard_TF_TG=pair_stats(A, B, lambda x, y: jac(F[x][1], F[y][1]), same),
                              rho_gene_LR=pair_stats(A, B, rho, same), rho_triplet_LR=pair_stats(A, B, trho, same)))
        ## 2 recurrence
        for k in [3, 4, 5]:
            for nm, A in [('ECLARE', e_), ('random', r_)]:
                if len(A) < 5:
                    continue
                tg = pd.Series([t for a in A for t in F[a][0]]).value_counts()
                ed = pd.Series([t for a in A for t in F[a][1]]).value_counts()
                rows2.append(dict(mode=m, k=k, arms=nm, TG_recurrent=int((tg >= k).sum()), TF_TG_recurrent=int((ed >= k).sum())))
        if m == 'argsort_condition':
            F_main = F
    t1 = pd.DataFrame(rows1); t2 = pd.DataFrame(rows2)
    t1.to_csv(os.path.join(OUT, 'reproducibility.csv'), index=False); t2.to_csv(os.path.join(OUT, 'recurrence.csv'), index=False)
    pd.set_option('display.width', 250)
    print(t1.round(3).to_string(index=False)); print(t2.pivot_table(index=['mode', 'k'], columns='arms', values=['TG_recurrent', 'TF_TG_recurrent']).to_string())

    ## 3 GSEA route
    import gseapy as gp
    from eclare.post_hoc_utils import get_brain_gmt
    from mdd_enrichment import MDD_DN
    gmt, _ = get_brain_gmt(); mdd = set(gmt[MDD_DN])
    rows3, lead = [], {}
    for m in MODES:
        for a in ECL + RND + PUB:
            r = data[m].get(a)
            if r is None:
                continue
            lr = r['genes'].lr.replace([np.inf, -np.inf], np.nan).dropna()
            rnk = lr.rank(method='first').astype(float).sort_values(ascending=False)
            res = gp.prerank(rnk=rnk, gene_sets={MDD_DN: gmt[MDD_DN]}, permutation_num=2000, min_size=5, max_size=5000, seed=0,
                             outdir=None, threads=4, verbose=False).res2d.iloc[0]
            le = set(res['Lead_genes'].split(';')) if isinstance(res['Lead_genes'], str) else set()
            lead[(m, a)] = le
            rows3.append(dict(mode=m, arm=a, n_tested=len(lr), n_mdd=len(mdd & set(lr.index)), NES=float(res['NES']), p=float(res['NOM p-val']), n_lead=len(le)))
    t3 = pd.DataFrame(rows3); t3.to_csv(os.path.join(OUT, 'prerank.csv'), index=False)
    print(t3.round(3).to_string(index=False))
    rows3b = []
    for m in MODES:
        for nm, A in [('ECLARE', ECL), ('random', RND)]:
            le = pd.Series([g for a in A for g in lead.get((m, a), ())]).value_counts()
            for k in [3, 4, 5]:
                rows3b.append(dict(mode=m, arms=nm, k=k, lead_recurrent=int((le >= k).sum()), genes=';'.join(sorted(le.index[le >= k]))))
        e3 = set(pd.Series([g for a in ECL for g in lead.get((m, a), ())]).value_counts().loc[lambda s: s >= 3].index)
        r3 = set(pd.Series([g for a in RND for g in lead.get((m, a), ())]).value_counts().loc[lambda s: s >= 3].index)
        rows3b.append(dict(mode=m, arms='ECLARE∩random (k=3)', k=3, lead_recurrent=len(e3 & r3), genes=f'jaccard {jac(e3, r3):.2f}'))
    t3b = pd.DataFrame(rows3b); t3b.to_csv(os.path.join(OUT, 'leading_edge.csv'), index=False)
    print(t3b.drop(columns='genes').to_string(index=False))

    ## network from the GSEA leading edge (published stats): targets = leading edge in >= 3/5 seeds; edges = TF-TG pairs passing the
    ## triplet filter in >= 3/5 seeds among those targets; same rule on the random arms
    sub = pd.read_csv(os.path.join(SUB, 'compare_4t', 'network_loso.csv'))
    rows4 = []
    for m in MODES:
        Fm = {a: two_stage(data[m][a]) for a in ECL + RND if data[m].get(a) is not None}
        for nm, A in [('ECLARE', ECL), ('random', RND)]:
            le = pd.Series([g for a in A for g in lead.get((m, a), ())]).value_counts()
            tg = set(le.index[le >= 3])
            # triplet filter applied within the leading-edge targets (stage 2 of the submitted filter, gene stage = leading edge)
            ed = []
            for a in A:
                e = data[m][a]['edges']; es = e[e.TG.isin(tg)]
                el = es.lr.replace([np.inf, -np.inf], np.nan)
                thr = gamma_thr(e.lr.replace([np.inf, -np.inf], np.nan).dropna().values)
                ed += list(map(tuple, es[el > thr][['TF', 'TG']].drop_duplicates().values))
            ec = pd.Series(ed).value_counts() if ed else pd.Series(dtype=int)
            net = [t for t in ec.index[ec >= 3]]
            tfs = pd.Series([t[0] for t in net]).value_counts()
            rows4.append(dict(mode=m, arms=nm, targets=len(tg), TF_TG_edges=len(net), n_TF=len(tfs),
                              top_TFs=', '.join(f'{a} {b}' for a, b in tfs.head(5).items()),
                              EGR1_JUND_ASCL1=', '.join(f'{t} {int(tfs.get(t, 0))}' for t in ['EGR1', 'JUND', 'ASCL1']),
                              overlap_substitute_edges=len(set(net) & set(map(tuple, sub[['TF', 'TG']].values))),
                              overlap_substitute_TG=len(tg & set(sub.TG))))
            if m == 'argsort_condition' and nm == 'ECLARE':
                pd.DataFrame(net, columns=['TF', 'TG']).to_csv(os.path.join(OUT, 'network_gsea_leadingedge.csv'), index=False)
    t4 = pd.DataFrame(rows4); t4.to_csv(os.path.join(OUT, 'gsea_network.csv'), index=False)
    print(t4.to_string(index=False))

    ## 4 hybrids on the substitute network: sc-compReg triplet LR percentile of substitute edges vs all triplets, ECLARE vs random
    rows5 = []
    for m in MODES:
        for nm, A in [('ECLARE', ECL), ('random', RND)]:
            pct, inpr, intg = [], [], []
            for a in A:
                r = data[m].get(a)
                if r is None:
                    continue
                e = r['edges'].copy(); e['pct'] = e.lr.rank(pct=True)
                tfg = e.groupby(['TF', 'TG']).pct.max()
                s = tfg.reindex(pd.MultiIndex.from_frame(sub[['TF', 'TG']])).dropna()
                pct.append(s.median())
                sig, prs, _ = two_stage(r)
                intg.append(np.mean(sub.TG.drop_duplicates().isin(sig)))
                inpr.append(np.mean([tuple(x) in prs for x in sub[['TF', 'TG']].values]))
            rows5.append(dict(mode=m, arms=nm, median_pct_tripletLR_of_substitute_edges=np.mean(pct),
                              frac_substitute_TG_passing_gene_filter=np.mean(intg), frac_substitute_edges_passing_two_stage=np.mean(inpr)))
    t5 = pd.DataFrame(rows5); t5.to_csv(os.path.join(OUT, 'hybrid.csv'), index=False)
    print(t5.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
