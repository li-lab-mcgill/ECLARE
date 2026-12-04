"""
Fig. 3b / 3c on consensus targets of the Fig. 3-student runs at every threshold (2026-12-02): MDD-DN enrichment per group (expressed-gene
background, Bonferroni over 14) and the two-step enrichment ranks, for the consensus sets consh4{,x,s,c}_<k> of mdd_enrichment.
  python fig3b_consensus_sweep.py --variants '' x s c --ks 5 6 7 8 9 10 11 12
  -> $OUTPATH/downstream/mdd_enrichment/runs_eval/b_consensus_sweep.csv, c_consensus_sweep.csv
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
from mdd_enrichment import arm_groups, relabelled_deseq2, enrichr, MDD_DN, N_GROUPS, CONSENSUS_SETS
from fig3bcd_runs_eval import TERMS, available


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='+', default=[''])
    ap.add_argument('--ks', nargs='+', type=int, default=[5, 6, 7, 8, 9, 10, 11, 12])
    a = ap.parse_args()
    _, outpath, _ = setup_env()
    from eclare.post_hoc_utils import get_brain_gmt
    gmt, _ = get_brain_gmt(); de = relabelled_deseq2(outpath); mdd = set(gmt[MDD_DN])
    out = os.path.join(outpath, 'downstream', 'mdd_enrichment', 'runs_eval')
    brows, crows = [], []
    for v in a.variants:
        for k in a.ks:
            name = f'consh4{v}' + ('' if k == 8 else f'_{k}')
            runs, _ = CONSENSUS_SETS[name]
            if not all(available(outpath, r) for r in runs):
                print(f'skip {name}: runs incomplete', flush=True); continue
            elig, pooled, universe = [], set(), set()
            for g, kept, _ in arm_groups(outpath, name):
                bg = de[g].index[de[g]['padj'].notna()]
                r = enrichr(kept, gmt, background=bg).set_index('Term') if kept else pd.DataFrame()
                pa = float(r.loc[MDD_DN, 'Adjusted P-value']) if MDD_DN in r.index else np.nan
                ov = int(str(r.loc[MDD_DN, 'Overlap']).split('/')[0]) if MDD_DN in r.index else 0
                brows.append(dict(variant=v or 'h4', k=k, group=g, n_kept=len(kept), overlap=ov, padj=pa, bonferroni=min(1, pa * N_GROUPS) if pa == pa else np.nan))
                if pa < 0.05:
                    elig.append(g); pooled |= (set(kept) & mdd); universe |= set(bg)
            if pooled:
                r = enrichr(sorted(pooled), gmt, background=sorted(universe)).sort_values('Adjusted P-value').reset_index(drop=True)
                r['rank'] = np.arange(1, len(r) + 1)
                for t in TERMS:
                    m = r[r.Term == t]
                    crows.append(dict(variant=v or 'h4', k=k, term=t, rank=int(m['rank'].iloc[0]) if len(m) else np.nan,
                                      fdr=float(m['Adjusted P-value'].iloc[0]) if len(m) else np.nan, n_pooled=len(pooled), groups=';'.join(elig)))
            print(f'{name}: eligible {elig}', flush=True)
    b, c = pd.DataFrame(brows), pd.DataFrame(crows)
    for df, f in [(b, 'b_consensus_sweep.csv'), (c, 'c_consensus_sweep.csv')]:
        path = os.path.join(out, f)
        if os.path.exists(path):
            old = pd.read_csv(path); old['variant'] = old['variant'].astype(str)
            df = pd.concat([old[~old.variant.isin(set(df.variant))], df], ignore_index=True)
        df.to_csv(path, index=False)
    print('written', out)


if __name__ == '__main__':
    main()
