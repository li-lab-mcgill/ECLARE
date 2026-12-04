"""
Fig. 3b / 3c rebase test (user 2026-11-30): do the Fig. 3b group-level enrichment and the Fig. 3c two-step terms, computed with the rules of
fig3b_panel.py / fig3c_panel.py (expressed-gene background, Bonferroni over 14 groups), come out the same for another arm of mdd_grn.py as for
the published outputs (arm P0)? The earlier arms (re-runs of the published procedure P1s0 / P1s1, other students N4 / N6 / R6, random
pairing C0 / C1) give the draw-to-draw noise floor.
  python fig3bc_arm_check.py [--arms P0 P1s0 ... H4B0pub]
Outputs: $OUTPATH/downstream/mdd_enrichment/rebase_check/{fig3b_by_arm.csv, fig3c_terms_<arm>.csv, summary.md}
"""
import os
import sys
import warnings
import argparse
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from common import setup_env
from mdd_enrichment import arm_groups, relabelled_deseq2, enrichr, MDD_DN, N_GROUPS
from eclare.post_hoc_utils import get_brain_gmt

p = argparse.ArgumentParser()
p.add_argument('--arms', nargs='+', default=['P0', 'P1s0', 'P1s1', 'P2', 'N4', 'N6', 'R6', 'C0', 'C1', 'H4B0pub'])
a = p.parse_args()
_, outpath, _ = setup_env()
out = os.path.join(outpath, 'downstream', 'mdd_enrichment', 'rebase_check'); os.makedirs(out, exist_ok=True)
gmt, _ = get_brain_gmt(); mdd = set(gmt[MDD_DN])
de = relabelled_deseq2(outpath)
N_TERMS = 15

rows, terms = [], {}
for arm in a.arms:
    groups = {g: (kept, set(de[g].index[de[g]['padj'].notna()])) for g, kept, _ in arm_groups(outpath, arm) if g in de}
    elig, pooled, universe = [], set(), set()
    for g, (kept, expr) in groups.items():
        r = enrichr(kept, gmt, background=expr); m = r[r['Term'] == MDD_DN]
        padj = float(m['Adjusted P-value'].iloc[0]) if len(m) else np.nan
        rows.append(dict(arm=arm, group=g, n_prioritized=len(kept), padj=padj, bonferroni=min(1.0, padj * N_GROUPS) if padj == padj else np.nan))
        if padj == padj and padj < 0.05:
            elig.append(g); pooled |= (kept & mdd); universe |= expr
    if pooled:
        r = enrichr(sorted(pooled), gmt, background=sorted(universe)).sort_values('Adjusted P-value').reset_index(drop=True)
        r.to_csv(os.path.join(out, f'fig3c_terms_{arm}.csv'), index=False)
        terms[arm] = (r, len(pooled), elig)
    print(arm, 'eligible', len(elig), 'pooled MDD-DN genes', len(pooled), flush=True)
df = pd.DataFrame(rows); df.to_csv(os.path.join(out, 'fig3b_by_arm.csv'), index=False)

# ---------------------------------------------------------------- summary against the published outputs (P0)
sig = {arm: set(g.group[g.padj < 0.05]) for arm, g in df.groupby('arm')}
bon = {arm: set(g.group[g.bonferroni < 0.05]) for arm, g in df.groupby('arm')}
top = {arm: [t for t in r.Term if t != MDD_DN][:N_TERMS] for arm, (r, _, _) in terms.items()}
KEY = ['LU_AGING_BRAIN_UP', 'COLIN_PILOCYTIC_ASTROCYTOMA_VS_GLIOBLASTOMA_UP']
jac = lambda x, y: len(x & y) / max(1, len(x | y))
L = ['# Fig. 3b / 3c rebase test: expressed-gene background, Bonferroni over 14 groups\n',
     'P0 = published outputs; P1s0 / P1s1 = re-runs of the published procedure (noise floor); N4 / N6 / R6 = other students; C0 / C1 = random pairing; H4B0pub = the 4-epoch full-pool student, seed 0.\n',
     '| arm | groups padj < 0.05 | groups Bonferroni < 0.05 | Jaccard of the Bonferroni set with P0 | pooled MDD-DN genes | top-15 terms shared with P0 | Jaccard of top-15 with P0 | rank of ' + ' / '.join(KEY) + ' |',
     '|---|---|---|---|---|---|---|---|']
for arm in a.arms:
    if arm not in sig:
        continue
    r = terms[arm][0] if arm in terms else None
    ranks = '–'
    if r is not None:
        rk = []
        for k in KEY:
            hit = [i + 1 for i, t in enumerate([t for t in r.Term if t != MDD_DN]) if k in t]
            rk.append(str(hit[0]) if hit else '>' + str(len(r)))
        ranks = ' / '.join(rk)
    shared = len(set(top.get(arm, [])) & set(top.get('P0', []))) if arm in top else 0
    L.append(f"| {arm} | {len(sig[arm])} | {len(bon[arm])} | {jac(bon[arm], bon.get('P0', set())):.2f} | {terms[arm][1] if arm in terms else 0} | {shared}/{N_TERMS} | {jac(set(top.get(arm, [])), set(top.get('P0', []))):.2f} | {ranks} |")
L += ['', '## Groups with Bonferroni-significant MDD-DN enrichment, per arm', '']
for arm in a.arms:
    if arm in bon:
        L.append(f"- {arm}: {', '.join(sorted(bon[arm])) or 'none'}")
L += ['', '## Top 5 terms (MDD-DN excluded)', '']
for arm in a.arms:
    if arm in top:
        L.append(f"- {arm}: {'; '.join(top[arm][:5])}")
open(os.path.join(out, 'summary.md'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
