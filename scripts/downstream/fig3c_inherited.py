"""
Fig. 3c inherited-composition check for consensus target sets (2026-12-03). MDD-DN is itself rich in oligodendrocyte-lineage genes, so the
two-step enrichment of any MDD-DN subset returns oligodendrocyte terms. For each consensus set, the pooled MDD-DN genes of the eligible
groups (as Fig. 3c) are compared with random MDD-DN subsets of the same size drawn from
  'tested'  MDD-DN genes among the target genes tested by sc-compReg in the eligible groups (brainSCOPE targets), the fair null
  'all'     MDD-DN genes expressed in those groups
with the same Enrichr background (genes expressed in the eligible groups). Reported per term: observed -log10 FDR and the fraction of
null subsets with a weaker value.
  python fig3c_inherited.py --arms consh4 consh4s consh4c [--n_null 300]
  -> $OUTPATH/downstream/mdd_enrichment/runs_eval/c_inherited.csv
"""
import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from common import setup_env
from mdd_enrichment import arm_groups, relabelled_deseq2, enrichr, MDD_DN
from fig3bcd_runs_eval import TERMS


def mlog(r, t):
    m = r[r.Term == t]
    return float(-np.log10(m['Adjusted P-value'].iloc[0])) if len(m) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', default=['consh4', 'consh4s'])
    ap.add_argument('--n_null', type=int, default=300)
    a = ap.parse_args()
    _, outpath, _ = setup_env()
    from eclare.post_hoc_utils import get_brain_gmt
    gmt, _ = get_brain_gmt(); de = relabelled_deseq2(outpath); mdd = set(gmt[MDD_DN])
    out = os.path.join(outpath, 'downstream', 'mdd_enrichment', 'runs_eval')
    terms = [t for t in TERMS if t != MDD_DN]
    rows = []
    rng = np.random.default_rng(0)
    for arm in a.arms:
        pooled, universe, tested_u = set(), set(), set()
        for g, kept, tested in arm_groups(outpath, arm):
            bg = de[g].index[de[g]['padj'].notna()]
            r = enrichr(kept, gmt, background=bg); m = r[r.Term == MDD_DN]
            if len(m) and float(m['Adjusted P-value'].iloc[0]) < 0.05:
                pooled |= set(kept) & mdd; universe |= set(bg); tested_u |= set(tested)
        obs = enrichr(sorted(pooled), gmt, background=sorted(universe))
        pools = {'tested': sorted(mdd & tested_u & universe), 'all': sorted(mdd & universe)}
        n = len(pooled)
        for null, pool in pools.items():
            vals = {t: [] for t in terms}
            for _ in range(a.n_null):
                s = rng.choice(pool, size=min(n, len(pool)), replace=False)
                rn = enrichr(list(s), gmt, background=sorted(universe))
                for t in terms:
                    vals[t].append(mlog(rn, t))
            for t in terms:
                v = np.array(vals[t]); o = mlog(obs, t)
                rows.append(dict(arm=arm, null=null, n_pooled=n, n_pool=len(pool), term=t, obs_mlog10fdr=round(o, 2),
                                 null_median=round(float(np.median(v)), 2), null_q95=round(float(np.quantile(v, 0.95)), 2),
                                 frac_null_below=round(float((v < o).mean()), 3)))
            print(arm, null, n, len(pool), flush=True)
    df = pd.DataFrame(rows)
    path = os.path.join(out, 'c_inherited.csv')
    if os.path.exists(path):
        old = pd.read_csv(path); df = pd.concat([old[~old.arm.isin(a.arms)], df], ignore_index=True)
    df.to_csv(path, index=False)
    pd.set_option('display.width', 220)
    print(df[df.arm.isin(a.arms)].to_string(index=False))


if __name__ == '__main__':
    main()
