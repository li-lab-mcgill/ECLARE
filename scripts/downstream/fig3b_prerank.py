"""
Fig. 3b, preranked check (user question 2026-11-20): does the sc-compReg ranking of the tested regulatory target genes place MDD-DN genes
near the top more than a random ranking does? Per arm x group: gseapy prerank of the tested target genes ranked by sc-compReg LR (higher =
stronger differential regulation), Brain.GMT gene sets; the gene-set permutation null = MDD-DN-sized random sets of the same ranked
list, i.e. a random ranking of the tested genes. Arms: ECLARE pairings (P2 published checkpoint, P1s0 / P1s1 published procedure, N6, R6)
and random pairing within group (C0, C1) as control.
  python fig3b_prerank.py -> $OUTPATH/downstream/mdd_enrichment/fig3b_prerank.csv
  python fig3b_prerank.py H4B0pub [arm ...] -> fig3b_prerank_extra.csv (2026-11-30)
"""
import os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import setup_env
from mdd_enrichment import MDD_DN
from mdd_data import SEXES, CELLTYPES
import gseapy as gp
from eclare.post_hoc_utils import get_brain_gmt

_, outpath, _ = setup_env()
gmt, _ = get_brain_gmt()
rows = []
ARMS = sys.argv[1:] or ['P2', 'P1s0', 'P1s1', 'N6', 'R6', 'C0', 'C1']  # arms given on the command line are written to fig3b_prerank_extra.csv (the main file is not touched)
for arm in ARMS:
    for sex in SEXES:
        for ct in CELLTYPES:
            f = os.path.join(outpath, 'downstream', 'mdd_grn', arm, 'groups', f'{sex}_{ct}', 'results.pkl')
            if not os.path.exists(f):
                continue
            lr = pd.read_pickle(f)['LR'].dropna()
            rnk = lr.rank(method='first').astype(float).sort_values(ascending=False)  # rank-based statistic (LR scale differs by group)
            res = gp.prerank(rnk=rnk, gene_sets={MDD_DN: gmt[MDD_DN]}, permutation_num=2000, min_size=5, max_size=5000, seed=0,
                             outdir=None, threads=2, verbose=False).res2d
            r = res.iloc[0]
            rows.append(dict(arm=arm, group=f'{sex}_{ct}', n_tested=len(lr), n_mdd_dn=int(len(set(gmt[MDD_DN]) & set(lr.index))),
                             nes=float(r['NES']), p=float(r['NOM p-val']), lead=r['Lead_genes'].count(';') + 1 if isinstance(r['Lead_genes'], str) else 0))
            print(rows[-1], flush=True)
df = pd.DataFrame(rows)
df['p_bonf_groups'] = (df.p * df.groupby('arm').group.transform('count')).clip(upper=1)
df.to_csv(os.path.join(outpath, 'downstream', 'mdd_enrichment', 'fig3b_prerank.csv' if len(sys.argv) == 1 else 'fig3b_prerank_extra.csv'), index=False)
pd.set_option('display.width', 200)
print(df.pivot(index='group', columns='arm', values='nes').round(2).to_string())
print(df.pivot(index='group', columns='arm', values='p').round(3).to_string())
