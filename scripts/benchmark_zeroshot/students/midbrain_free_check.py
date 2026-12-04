"""Does the cortical selection (lambda 0 vs 0.1, MMD weight 3 vs 10) depend on Midbrain being a teacher?

Students for the three cortical paired targets (DLPFC_Anderson, DLPFC_Ma, PFC_Zhu) distilled from the TWO other cortical teachers only
(`regime_sweep.py --methods eclare2 --exclude_teachers Midbrain_Adams`; leaves eclare2_<config>/<target>/<a+b>/<rep>), compared with
the existing three-teacher students (student_regime/mmd_tuning/long.csv, same configurations, no dropout, LOSO consensus, 10 epochs).
Scores: uniform = mean(1-FOSCTTM, iLISI, NMI, ARI); compound = 0.5 iLISI + 0.25 NMI + 0.25 ARI; label-free = 0.5 iLISI + 0.5 (1-FOSCTTM).
Writes $OUTPATH/student_regime/selection/midbrain_free/{leaves.csv, summary.md, contrasts.csv}
"""
import glob
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

OUT = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
SR = os.path.join(OUT, 'student_regime')
DEST = os.path.join(SR, 'selection', 'midbrain_free')
os.makedirs(DEST, exist_ok=True)
CORT = ['DLPFC_Anderson', 'DLPFC_Ma', 'PFC_Zhu']
CFG = {  # (lambda, gamma) -> config
    (0.1, 10): 'p0+mmd10+mid+otfused+fraw+wloso',
    (0.0, 10): 'p0+mmd10+mid+otfused+fraw+wloso+lam0',
    (0.1, 3): 'p0+mmd3+mid+otfused+fraw+wloso',
    (0.0, 3): 'p0+mmd3+mid+otfused+fraw+wloso+lam0',
}
SC = ['uni', 'cmp', 'lf']
SCN = {'uni': 'equal weights (primary)', 'cmp': 'compound, iLISI 0.5 (sensitivity)', 'lf': 'label-free (sensitivity)'}


def scores(g):
    g = g.copy()
    g['uni'] = g[['pair', 'ilisi', 'nmi', 'ari']].mean(1)
    g['cmp'] = 0.5 * g.ilisi + 0.25 * g.nmi + 0.25 * g.ari
    g['lf'] = 0.5 * g.ilisi + 0.5 * g.pair
    return g


rows = []
for (lam, w), cfg in CFG.items():
    for f in glob.glob(os.path.join(SR, f'eclare2_{cfg}', '*', '*', '*', 'metrics_summary.json')):
        t, src, rep = f.split(os.sep)[-4:-1]
        if t not in CORT or 'Midbrain_Adams' in src.split('+'):
            continue
        d = json.load(open(f))['target']
        rows.append(dict(lam=lam, w=w, target=t, rep=int(rep), pair=1 - d['foscttm_score'], ilisi=d['ilisis'], nmi=d['nmi'], ari=d['ari']))
free = scores(pd.DataFrame(rows))
free.to_csv(os.path.join(DEST, 'leaves.csv'), index=False)
grid = pd.read_csv(os.path.join(SR, 'mmd_tuning', 'long.csv'))
grid = scores(grid[(grid.family == 'p0') & grid.target.isin(CORT)])


def cell(df, lam, w, col):
    x = df[(df.lam == lam) & (df.w == w)].set_index(['target', 'rep'])[col]
    return x[~x.index.duplicated()]


out = ['# Midbrain-free check (cortical targets; two cortical teachers vs three teachers)\n',
       'n leaves found per configuration (of 9): ' + ', '.join(f'λ{lam:g} γ{w}: {len(free[(free.lam == lam) & (free.w == w)])}' for (lam, w) in CFG) + '\n']
# scores per configuration, with vs without Midbrain
hdr = '| λ | γ | ' + ' | '.join(f'{SCN[k]}: with / without' for k in SC) + ' | iLISI with / without | NMI with / without | ARI with / without |'
out += ['## Cortical scores with (three teachers) vs without (two cortical teachers) the Midbrain teacher\n', hdr, '|' + '---|' * (2 + len(SC) + 3)]
for (lam, w) in CFG:
    a = free[(free.lam == lam) & (free.w == w)]
    b = grid[(grid.lam == lam) & (grid.w == w)]
    if a.empty:
        continue
    m = lambda df, col: df.groupby('target')[col].mean().mean()
    out.append(f'| {lam:g} | {w} | ' + ' | '.join(f'{m(b, k):.3f} / {m(a, k):.3f}' for k in SC) + ' | ' + ' | '.join(f'{m(b, k):.3f} / {m(a, k):.3f}' for k in ['ilisi', 'nmi', 'ari']) + ' |')
# contrasts within the Midbrain-free setting vs with Midbrain
con = []
out += ['\n## λ = 0 minus λ = 0.1 at equal γ, cortical cells (alternative wins / cells, Wilcoxon p), with and without the Midbrain teacher\n',
        '| γ | score | with Midbrain: Δ (cells, p) | without Midbrain: Δ (cells, p) |', '|---|---|---|---|']
for w in [10, 3]:
    for k in SC:
        rec = {}
        for tag, df in [('with', grid), ('without', free)]:
            if df[(df.lam == 0.0) & (df.w == w)].empty or df[(df.lam == 0.1) & (df.w == w)].empty:
                rec[tag] = 'n/a'
                continue
            d = (cell(df, 0.0, w, k) - cell(df, 0.1, w, k)).dropna()
            p = wilcoxon(d).pvalue if len(d) >= 6 and (d != 0).any() else np.nan
            rec[tag] = f'{d.mean():+.3f} ({int((d > 0).sum())}/{len(d)}, {p:.3f})'
            con.append(dict(gamma=w, score=k, setting=tag, delta=d.mean(), wins=int((d > 0).sum()), n=len(d), p=p))
        out.append(f'| {w} | {SCN[k]} | {rec["with"]} | {rec["without"]} |')
pd.DataFrame(con).to_csv(os.path.join(DEST, 'contrasts.csv'), index=False)
# gamma 3 vs 10 at lambda 0.1 and lambda 0
out += ['\n## γ = 3 minus γ = 10, cortical cells, with and without the Midbrain teacher\n', '| λ | score | with Midbrain | without Midbrain |', '|---|---|---|---|']
for lam in [0.1, 0.0]:
    for k in SC:
        rec = {}
        for tag, df in [('with', grid), ('without', free)]:
            if df[(df.lam == lam) & (df.w == 3)].empty or df[(df.lam == lam) & (df.w == 10)].empty:
                rec[tag] = 'n/a'
                continue
            d = (cell(df, lam, 3, k) - cell(df, lam, 10, k)).dropna()
            p = wilcoxon(d).pvalue if len(d) >= 6 and (d != 0).any() else np.nan
            rec[tag] = f'{d.mean():+.3f} ({int((d > 0).sum())}/{len(d)}, {p:.3f})'
        out.append(f'| {lam:g} | {SCN[k]} | {rec["with"]} | {rec["without"]} |')
open(os.path.join(DEST, 'summary.md'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
