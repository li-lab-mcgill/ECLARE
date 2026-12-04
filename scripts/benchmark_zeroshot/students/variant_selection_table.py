"""Supplementary table: student variant selection on the paired datasets, four scores.

Scores (per leaf, then mean over reps, then over targets; the earlier custom 0.2/0.2/0.3/0.3 weighting was dropped, 2026-11-30):
  uni  equal weights = mean(1-FOSCTTM, iLISI, NMI, ARI): PRIMARY. The manuscript compound metric (0.5 iLISI + 0.25 NMI + 0.25 ARI) extended
       to paired data: the integration weight 0.5 is split equally between iLISI and 1-FOSCTTM (user, 2026-11-30)
  cmp  compound = 0.5*iLISI + 0.25*NMI + 0.25*ARI       (the manuscript's Optuna compound metric; no pairing term)  [sensitivity]
  lf   label-free = 0.5*iLISI + 0.5*(1-FOSCTTM)         (the manuscript's label-free criterion; no labels)           [sensitivity]
  ls   label-free + silhouette = 0.25*iLISI + 0.25*(1-FOSCTTM) + 0.5*silhouette   [sensitivity; the same 0.5 / 0.5 integration / clustering
       split with the clustering term replaced by the silhouette of unsupervised Leiden clusters of the joint embedding (resolution 1,
       labelfree_cluster.py); no labels]
Target sets: 3 cortical paired targets (DLPFC_Anderson, DLPFC_Ma, PFC_Zhu; primary) and all 4 paired targets (adds Midbrain_Adams).
Panels:
  (a) variant scores: lambda x gamma (no dropout and clean-pass), lambda grid at gamma 10, teacher rule, kernel bandwidths, temperature
  (b) paired contrasts of alternatives against the current setting (and lambda 0 vs 0.1 at equal gamma): mean difference, cells favouring the alternative, Wilcoxon p over the 9 cortical (target x replicate) cells; Midbrain-target difference
  (c) Midbrain as a teacher: cortical targets with vs without the Midbrain teacher (leave-one-teacher-out subsets)
  (d) resolution check of the silhouette score: key contrasts at Leiden resolutions 0.5, 1 and 2
Needs OUTPATH/student_regime/selection/variant_selection_table/labelfree_cluster_leaves.csv (labelfree_cluster.py).
Writes the same folder: table_{a,b,c,d}.csv, variant_selection_table.md, variant_selection_table.tex
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

OUT = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
SR = os.path.join(OUT, 'student_regime')
DEST = os.path.join(SR, 'selection', 'variant_selection_table')
os.makedirs(DEST, exist_ok=True)

CORT = ['DLPFC_Anderson', 'DLPFC_Ma', 'PFC_Zhu']
ALL4 = CORT + ['Midbrain_Adams']
MID = 'Midbrain_Adams'
SC = ['uni', 'cmp', 'lf', 'ls']
SCN = {'uni': 'equal weights (primary)', 'cmp': 'compound, iLISI 0.5 (sensitivity)', 'lf': 'label-free (sensitivity)',
       'ls': 'label-free + silhouette (sensitivity)'}
RES = [0.5, 1.0, 2.0]
RES0 = 1.0

# ---------------------------------------------------------------- silhouettes (labelfree_cluster.py)
SILCSV = pd.read_csv(f'{DEST}/labelfree_cluster_leaves.csv')
SILCSV['src'] = SILCSV.source.map(lambda s: s if s == 'all' else '+'.join(sorted(s.split('+'))))
SILD = {(r.dir, r.target, r.src, int(r.rep), float(r.res)): r.sil for r in SILCSV.itertuples()}
NCL = {(r.dir, r.target, r.src, int(r.rep), float(r.res)): r.ncl for r in SILCSV.itertuples()}


def add_scores(g):
    g = g.copy()
    if 'sil' not in g:
        g['sil'] = np.nan
    g['uni'] = g[['pair', 'ilisi', 'nmi', 'ari']].mean(1)
    g['cmp'] = 0.5 * g.ilisi + 0.25 * g.nmi + 0.25 * g.ari
    g['lf'] = 0.5 * g.ilisi + 0.5 * g.pair
    g['ls'] = 0.25 * g.ilisi + 0.25 * g.pair + 0.5 * g.sil
    return g


# ---------------------------------------------------------------- sources
grid = pd.read_csv(f'{SR}/mmd_tuning/long.csv')
grid = grid[grid.target.isin(ALL4)]
leaf = pd.read_csv(f'{SR}/selection/avg_oracle_leaves.csv')
leaf = leaf[leaf.target.isin(ALL4)]
COLS = ['target', 'rep', 'pair', 'ilisi', 'nmi', 'ari']
P0 = 'eclare_p0+'


def grid_dir(fam, lam, w):
    return f'eclare_{fam}+mmd{w}+mid+otfused+fraw+wloso' + ('+lam0' if lam == 0 else '')


def attach(g, dirname, res):
    g = g.copy()
    g['sil'] = [SILD.get((dirname, t, 'all', int(r), float(res)), np.nan) for t, r in zip(g.target, g.rep)]
    g['ncl'] = [NCL.get((dirname, t, 'all', int(r), float(res)), np.nan) for t, r in zip(g.target, g.rep)]
    return g


def from_grid(fam, lam, w, res=RES0):
    g = grid[(grid.family == fam) & (grid.lam == lam) & (grid.w == w)][COLS]
    return add_scores(attach(g, grid_dir(fam, lam, w), res))


def from_dir(name, res=RES0):
    g = leaf[leaf.dir == name]
    if g.empty:
        raise KeyError(name)
    return add_scores(attach(g[COLS], name, res))


# ---------------------------------------------------------------- panel (a) rows
LAM = lambda lam: r'$\lambda=%g$' % lam


def build_rows(res):
    rows = []  # (block, label, df, is_current, key)
    for w in [0, 1, 3, 10, 30, 100]:
        for lam in [0.1, 0.0]:
            rows.append(('No dropout, LOSO consensus: $\\lambda\\times\\gamma$', f'{LAM(lam)}, $\\gamma={w}$', from_grid('p0', lam, w, res), lam == 0.1 and w == 10, ('p0', lam, w)))
    for lam, d in [(0.25, 'lam0.25'), (0.5, 'lam0.5'), (1.0, 'lam1')]:
        rows.append(('No dropout, LOSO consensus: $\\lambda$ at $\\gamma=10$', f'{LAM(lam)}, $\\gamma=10$', from_dir(f'{P0}mmd10+mid+otfused+fraw+wloso+{d}', res), False, ('p0', lam, 10)))
    rows.append(('Teacher combination ($\\lambda=0.1$, $\\gamma=10$)', 'most confident teacher (argmax)', from_dir(f'{P0}mmd10+mid', res), False, 'argmax'))
    rows.append(('Teacher combination ($\\lambda=0.1$, $\\gamma=10$)', 'consensus, uniform weights', from_dir(f'{P0}mmd10+mid+otfused+fraw', res), False, 'plain'))
    rows.append(('Teacher combination ($\\lambda=0.1$, $\\gamma=10$)', 'consensus, averaged-oracle weights', from_dir(f'{P0}mmd10+mid+otfused+fraw+wavg', res), False, 'wavg'))
    rows.append(('Teacher combination ($\\lambda=0.1$, $\\gamma=10$)', 'consensus, LOSO weights', from_grid('p0', 0.1, 10, res), True, 'loso'))
    rows.append(('Kernel bandwidths and temperature ($\\lambda=0.1$, $\\gamma=10$, LOSO)', 'wide kernels', from_dir(f'{P0}mmd10+wide+otfused+fraw+wloso', res), False, 'wide'))
    rows.append(('Kernel bandwidths and temperature ($\\lambda=0.1$, $\\gamma=10$, LOSO)', r'student temperature $\tau=0.5$', from_dir(f'{P0}mmd10+mid+otfused+fraw+wloso+T0.5', res), False, 'T0.5'))
    rows.append(('Kernel bandwidths and temperature ($\\lambda=0.1$, $\\gamma=10$, LOSO)', r'student temperature $\tau=2$', from_dir(f'{P0}mmd10+mid+otfused+fraw+wloso+T2', res), False, 'T2'))
    for w in [0, 1, 3, 10, 30, 100]:
        for lam in [0.1, 0.0]:
            rows.append(('Dropout 0.3 + clean-pass MMD (Fig. 4 family), LOSO consensus: $\\lambda\\times\\gamma$', f'{LAM(lam)}, $\\gamma={w}$', from_grid('clean', lam, w, res), False, ('clean', lam, w)))
    return rows


rows = build_rows(RES0)
REG = {r[4]: r[2] for r in rows}  # key -> df (resolution RES0)
REGR = {res: ({r[4]: r[2] for r in build_rows(res)} if res != RES0 else REG) for res in RES}


def target_means(g, col, targets):
    return g[g.target.isin(targets)].groupby('target')[col].mean().reindex(targets).mean()


A = []
for block, label, g, cur, key in rows:
    rec = dict(block=block, variant=label, current=cur)
    for m in ['pair', 'ilisi', 'nmi', 'ari', 'sil', 'ncl']:
        rec[m] = target_means(g, m, CORT)
    for sc in SC:
        rec[f'{sc}_cort'] = target_means(g, sc, CORT)
        rec[f'{sc}_all4'] = target_means(g, sc, ALL4)
        rec[f'{sc}_mid'] = target_means(g, sc, [MID])
    rec['n_cells_cort'] = int(g[g.target.isin(CORT)].groupby('target').rep.nunique().min() * 3)
    rec['n_sil_cort'] = int(g[g.target.isin(CORT)].sil.notna().sum())
    A.append(rec)
A = pd.DataFrame(A)
A.to_csv(f'{DEST}/table_a.csv', index=False)


# ---------------------------------------------------------------- panel (b) contrasts
def cells(g, col, targets):
    x = g[g.target.isin(targets)].set_index(['target', 'rep'])[col]
    return x[~x.index.duplicated()]


def contrast(alt, ref, label, group, reg=REG, scs=SC):
    rec = dict(group=group, contrast=label)
    for sc in scs:
        a, b = cells(reg[alt], sc, CORT), cells(reg[ref], sc, CORT)
        d = (a - b).dropna()
        rec[f'{sc}_d'] = d.mean()
        rec[f'{sc}_wins'] = int((d > 0).sum())
        rec[f'{sc}_n'] = len(d)
        rec[f'{sc}_p'] = wilcoxon(d).pvalue if len(d) >= 6 and (d != 0).any() else np.nan
        pt = (cells(reg[alt], sc, [MID]) - cells(reg[ref], sc, [MID])).dropna()
        rec[f'{sc}_mid'] = pt.mean()
        for t in CORT:
            rec[f'{sc}_{t}'] = (cells(reg[alt], sc, [t]) - cells(reg[ref], sc, [t])).dropna().mean()
    return rec


cur = ('p0', 0.1, 10)
CONTRASTS = [
    (('p0', 0.0, 10), cur, r'$\lambda=0$ vs $\lambda=0.1$, $\gamma=10$ (current)', 'Loss weight $\\lambda$'),
    (('p0', 0.0, 3), ('p0', 0.1, 3), r'$\lambda=0$ vs $\lambda=0.1$, $\gamma=3$', 'Loss weight $\\lambda$'),
    (('p0', 0.0, 1), ('p0', 0.1, 1), r'$\lambda=0$ vs $\lambda=0.1$, $\gamma=1$', 'Loss weight $\\lambda$'),
    (('p0', 0.0, 3), cur, r'$\lambda=0$, $\gamma=3$ vs current', 'Loss weight $\\lambda$'),
    (('p0', 0.25, 10), cur, r'$\lambda=0.25$ vs current ($\gamma=10$)', 'Loss weight $\\lambda$'),
    (('p0', 0.5, 10), cur, r'$\lambda=0.5$ vs current ($\gamma=10$)', 'Loss weight $\\lambda$'),
    (('p0', 1.0, 10), cur, r'$\lambda=1$ vs current ($\gamma=10$)', 'Loss weight $\\lambda$'),
    (('p0', 0.1, 3), cur, r'$\gamma=3$ vs $\gamma=10$ ($\lambda=0.1$)', 'MMD weight $\\gamma$'),
    (('p0', 0.1, 1), cur, r'$\gamma=1$ vs $\gamma=10$ ($\lambda=0.1$)', 'MMD weight $\\gamma$'),
    (('p0', 0.1, 30), cur, r'$\gamma=30$ vs $\gamma=10$ ($\lambda=0.1$)', 'MMD weight $\\gamma$'),
    (('p0', 0.1, 100), cur, r'$\gamma=100$ vs $\gamma=10$ ($\lambda=0.1$)', 'MMD weight $\\gamma$'),
    (('p0', 0.1, 0), cur, r'$\gamma=0$ vs $\gamma=10$ ($\lambda=0.1$)', 'MMD weight $\\gamma$'),
    ('plain', 'loso', 'uniform consensus vs LOSO', 'Teacher combination'),
    ('wavg', 'loso', 'averaged-oracle vs LOSO', 'Teacher combination'),
    ('argmax', 'loso', 'most confident teacher vs LOSO', 'Teacher combination'),
    (('clean', 0.1, 10), cur, 'dropout + clean-pass MMD vs no dropout (both $\\lambda=0.1$, $\\gamma=10$)', 'Training family'),
]
B = pd.DataFrame([contrast(a, b, lab, grp) for a, b, lab, grp in CONTRASTS])
B.to_csv(f'{DEST}/table_b.csv', index=False)

# ---------------------------------------------------------------- panel (c) Midbrain as a teacher
rr = pd.read_csv(f'{SR}/rule_reappraisal/long.csv')
rr = rr[rr.deg_mode.isna() & rr.target.isin(CORT) & rr.method.isin(['eclare', 'eclare2']) & rr.rule.isin(['loso', 'plain'])].copy()
BASE = {'P0': 'p0+mmd10+mid', 'P2': 'clean+mmd10+mid'}
SUF = {'loso': '+otfused+fraw+wloso', 'plain': '+otfused+fraw'}
rr['dir'] = [f"{'eclare' if m == 'eclare' else 'eclare2'}_{BASE[f]}{SUF[ru]}" for m, f, ru in zip(rr.method, rr.family, rr.rule)]
rr['src'] = np.where(rr.method == 'eclare', 'all', rr.subset)
rr['sil'] = [SILD.get((d, t, s, int(r), RES0), np.nan) for d, t, s, r in zip(rr.dir, rr.target, rr.src, rr.rep)]
rr = add_scores(rr)
ALLSET = {'DLPFC_Anderson', 'DLPFC_Ma', 'Midbrain_Adams', 'PFC_Zhu'}
C = []
for fam, fname in [('P0', 'no dropout'), ('P2', 'dropout + clean-pass MMD')]:
    for rule, rname in [('loso', 'LOSO'), ('plain', 'uniform')]:
        recs = []
        for t in CORT:
            S = ALLSET - {t}
            wo = '+'.join(sorted(S - {MID}))
            x = rr[(rr.family == fam) & (rr.rule == rule) & (rr.target == t)]
            a = x[(x.method == 'eclare')].set_index('rep')
            b = x[(x.method == 'eclare2') & (x.subset == wo)].set_index('rep')
            j = a[['pair', 'ilisi', 'nmi', 'ari', 'sil'] + SC].join(b[['pair', 'ilisi', 'nmi', 'ari', 'sil'] + SC], lsuffix='_w', rsuffix='_wo', how='inner')
            j['target'] = t
            recs.append(j.reset_index())
        J = pd.concat(recs)
        rec = dict(family=fname, consensus=rname, n=len(J))
        for sc in SC:
            d = (J[f'{sc}_w'] - J[f'{sc}_wo']).dropna()
            rec[f'{sc}_with'] = J.groupby('target')[f'{sc}_w'].mean().mean()
            rec[f'{sc}_without'] = J.groupby('target')[f'{sc}_wo'].mean().mean()
            rec[f'{sc}_d'] = d.mean()
            rec[f'{sc}_wins'] = int((d > 0).sum())
            rec[f'{sc}_p'] = wilcoxon(d).pvalue if len(d) >= 6 and (d != 0).any() else np.nan
        for m in ['ilisi', 'nmi', 'ari', 'sil']:
            rec[f'd_{m}'] = (J[f'{m}_w'] - J[f'{m}_wo']).mean()
        C.append(rec)
C = pd.DataFrame(C)
C.to_csv(f'{DEST}/table_c.csv', index=False)

# ---------------------------------------------------------------- panel (d) resolution check (silhouette-based score and silhouette alone)
KEYC = [c for c in CONTRASTS if c[2] in (
    r'$\lambda=0$ vs $\lambda=0.1$, $\gamma=10$ (current)', r'$\lambda=0$ vs $\lambda=0.1$, $\gamma=3$', r'$\lambda=0$, $\gamma=3$ vs current',
    r'$\lambda=0.25$ vs current ($\gamma=10$)', r'$\gamma=3$ vs $\gamma=10$ ($\lambda=0.1$)', r'$\gamma=1$ vs $\gamma=10$ ($\lambda=0.1$)',
    r'$\gamma=30$ vs $\gamma=10$ ($\lambda=0.1$)', 'uniform consensus vs LOSO', 'most confident teacher vs LOSO',
    'dropout + clean-pass MMD vs no dropout (both $\\lambda=0.1$, $\\gamma=10$)')]
D = []
for alt, ref, lab, grp in KEYC:
    rec = dict(group=grp, contrast=lab)
    for res in RES:
        c = contrast(alt, ref, lab, grp, reg=REGR[res], scs=['ls', 'sil'])
        for k in ['ls', 'sil']:
            rec[f'{k}_{res}_d'] = c[f'{k}_d']; rec[f'{k}_{res}_wins'] = c[f'{k}_wins']; rec[f'{k}_{res}_n'] = c[f'{k}_n']; rec[f'{k}_{res}_p'] = c[f'{k}_p']
        # cluster counts of the alternative and of the reference
        rec[f'ncl_{res}_alt'] = REGR[res][alt][REGR[res][alt].target.isin(CORT)].ncl.mean()
        rec[f'ncl_{res}_ref'] = REGR[res][ref][REGR[res][ref].target.isin(CORT)].ncl.mean()
    D.append(rec)
D = pd.DataFrame(D)
D.to_csv(f'{DEST}/table_d.csv', index=False)


# ---------------------------------------------------------------- formatting
def fp(p):
    if pd.isna(p):
        return 'n/a'
    return f'{p:.2f}' if p >= 0.1 else f'{p:.3f}' if p >= 0.001 else f'{p:.0e}'.replace('e-0', 'e-')


def sgn(x):
    return f'{x:+.3f}'.replace('-', '−')


def sgnt(x):
    return '$' + f'{x:+.3f}' + '$'


def mdclean(t):
    for a, b in [(r'\lambda', 'λ'), (r'\gamma', 'γ'), (r'\tau', 'τ'), (r'\times', '×'), ('$', ''), ('\\', '')]:
        t = t.replace(a, b)
    return t


NS = len(SC)


def md_a():
    h = '| variant | 1−FOSCTTM | iLISI | NMI | ARI | silhouette | ' + ' | '.join(f'{SCN[k]}: cortical | {SCN[k]}: 4 targets' for k in SC) + ' |'
    out = [h, '|' + '---|' * (6 + 2 * NS)]
    last = None
    for _, r in A.iterrows():
        if r.block != last:
            out.append(f'| **{mdclean(r.block)}** |' + ' |' * (5 + 2 * NS))
            last = r.block
        name = mdclean(r.variant)
        name = ('**' + name + ' (current)**') if r.current else name
        cells_ = ' | '.join(f'{r[f"{k}_cort"]:.3f} | {r[f"{k}_all4"]:.3f}' for k in SC)
        out.append(f'| {name} | {r.pair:.3f} | {r.ilisi:.3f} | {r.nmi:.3f} | {r.ari:.3f} | {r.sil:.3f} | {cells_} |')
    return '\n'.join(out)


def md_b():
    h = '| contrast (alternative − reference) | ' + ' | '.join(f'{SCN[k]}: Δ cortical (cells / 9, p) | {SCN[k]}: Δ Midbrain target' for k in SC) + ' |'
    out = [h, '|' + '---|' * (1 + 2 * NS)]
    last = None
    for _, r in B.iterrows():
        if r.group != last:
            out.append(f'| **{mdclean(r.group)}** |' + ' |' * (2 * NS))
            last = r.group
        cs = ' | '.join(f'{sgn(r[f"{k}_d"])} ({r[f"{k}_wins"]}/{r[f"{k}_n"]}, {fp(r[f"{k}_p"])}) | {sgn(r[f"{k}_mid"])}' for k in SC)
        out.append(f'| {mdclean(r.contrast)} | {cs} |')
    return '\n'.join(out)


def md_c():
    h = '| training family | consensus | ' + ' | '.join(f'{SCN[k]}: with / without | Δ (cells / 9, p)' for k in SC) + ' | ΔiLISI | ΔNMI | ΔARI | Δsilhouette |'
    out = [h, '|' + '---|' * (2 + 2 * NS + 4)]
    for _, r in C.iterrows():
        cs = ' | '.join(f'{r[f"{k}_with"]:.3f} / {r[f"{k}_without"]:.3f} | {sgn(r[f"{k}_d"])} ({r[f"{k}_wins"]}/{r.n}, {fp(r[f"{k}_p"])})' for k in SC)
        out.append(f'| {r.family} | {r.consensus} | {cs} | {sgn(r.d_ilisi)} | {sgn(r.d_nmi)} | {sgn(r.d_ari)} | {sgn(r.d_sil)} |')
    return '\n'.join(out)


def md_d():
    h = '| contrast (alternative − reference) | ' + ' | '.join(f'res {res}: Δ score (cells / 9, p) | res {res}: Δ silhouette | res {res}: clusters alt / ref' for res in RES) + ' |'
    out = [h, '|' + '---|' * (1 + 3 * len(RES))]
    for _, r in D.iterrows():
        cs = ' | '.join(f'{sgn(r[f"ls_{res}_d"])} ({r[f"ls_{res}_wins"]}/{r[f"ls_{res}_n"]}, {fp(r[f"ls_{res}_p"])}) | {sgn(r[f"sil_{res}_d"])} | {r[f"ncl_{res}_alt"]:.0f} / {r[f"ncl_{res}_ref"]:.0f}' for res in RES)
        out.append(f'| {mdclean(r.contrast)} | {cs} |')
    return '\n'.join(out)


TEXHEAD = [r'\begin{table}[ht]', r'\centering', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}', r'\resizebox{\textwidth}{!}{%']
TEXFOOT = [r'\hline', r'\end{tabular}}', r'\end{table}']


def tex_a():
    L = TEXHEAD + [r'\begin{tabular}{lccccc' + '|cc' * NS + '}', r'\hline',
                   r' & \multicolumn{5}{c}{metrics (cortical targets)} & ' + ' & '.join(r'\multicolumn{2}{|c}{%s}' % SCN[k] for k in SC) + r' \\',
                   r'variant & 1$-$FOSCTTM & iLISI & NMI & ARI & silhouette & ' + ' & '.join('cortical & 4 targets' for _ in SC) + r' \\ \hline']
    last = None
    for _, r in A.iterrows():
        if r.block != last:
            L.append(r'\multicolumn{%d}{l}{\textit{%s}} \\' % (6 + 2 * NS, r.block))
            last = r.block
        name = r.variant
        vals = [f'{r.pair:.3f}', f'{r.ilisi:.3f}', f'{r.nmi:.3f}', f'{r.ari:.3f}', f'{r.sil:.3f}'] + [f'{r[f"{k}_{t}"]:.3f}' for k in SC for t in ('cort', 'all4')]
        if r.current:
            name = r'\textbf{%s (current)}' % name
            vals = [r'\textbf{%s}' % v for v in vals]
        L.append(f'{name} & ' + ' & '.join(vals) + r' \\')
    return '\n'.join(L + TEXFOOT)


def tex_b():
    L = TEXHEAD + [r'\begin{tabular}{l' + '|cc' * NS + '}', r'\hline',
                   r' & ' + ' & '.join(r'\multicolumn{2}{|c}{%s}' % SCN[k] for k in SC) + r' \\',
                   r'alternative vs reference & ' + ' & '.join(r'$\Delta$ cortical (cells/9; $p$) & $\Delta$ Midbrain' for _ in SC) + r' \\ \hline']
    last = None
    for _, r in B.iterrows():
        if r.group != last:
            L.append(r'\multicolumn{%d}{l}{\textit{%s}} \\' % (1 + 2 * NS, r.group))
            last = r.group
        cs = ' & '.join(f'{sgnt(r[f"{k}_d"])} ({r[f"{k}_wins"]}/{r[f"{k}_n"]}; {fp(r[f"{k}_p"])}) & {sgnt(r[f"{k}_mid"])}' for k in SC)
        L.append(f'{r.contrast} & {cs} ' + r'\\')
    return '\n'.join(L + TEXFOOT)


def tex_c():
    L = TEXHEAD + [r'\begin{tabular}{ll' + '|cc' * NS + '|cccc}', r'\hline',
                   r' & & ' + ' & '.join(r'\multicolumn{2}{|c}{%s}' % SCN[k] for k in SC) + r' & \multicolumn{4}{|c}{change in metric} \\',
                   r'training family & consensus & ' + ' & '.join(r'with / without & $\Delta$ (cells/9; $p$)' for _ in SC) + r' & iLISI & NMI & ARI & silhouette \\ \hline']
    for _, r in C.iterrows():
        cs = ' & '.join(f'{r[f"{k}_with"]:.3f} / {r[f"{k}_without"]:.3f} & {sgnt(r[f"{k}_d"])} ({r[f"{k}_wins"]}/{r.n}; {fp(r[f"{k}_p"])})' for k in SC)
        L.append(f'{r.family} & {r.consensus} & {cs} & {sgnt(r.d_ilisi)} & {sgnt(r.d_nmi)} & {sgnt(r.d_ari)} & {sgnt(r.d_sil)} ' + r'\\')
    return '\n'.join(L + TEXFOOT)


def tex_d():
    L = TEXHEAD + [r'\begin{tabular}{l' + '|ccc' * len(RES) + '}', r'\hline',
                   r' & ' + ' & '.join(r'\multicolumn{3}{|c}{Leiden resolution %g}' % res for res in RES) + r' \\',
                   r'alternative vs reference & ' + ' & '.join(r'$\Delta$ score (cells/9; $p$) & $\Delta$ silhouette & clusters alt / ref' for _ in RES) + r' \\ \hline']
    for _, r in D.iterrows():
        cs = ' & '.join(f'{sgnt(r[f"ls_{res}_d"])} ({r[f"ls_{res}_wins"]}/{r[f"ls_{res}_n"]}; {fp(r[f"ls_{res}_p"])}) & {sgnt(r[f"sil_{res}_d"])} & {r[f"ncl_{res}_alt"]:.0f} / {r[f"ncl_{res}_ref"]:.0f}' for res in RES)
        L.append(f'{r.contrast} & {cs} ' + r'\\')
    return '\n'.join(L + TEXFOOT)


md = ('# Supplementary table: student variant selection on paired data, four scores\n\n'
      'Scores per leaf; mean over 3 replicates, then over targets. equal weights (primary) = mean(1−FOSCTTM, iLISI, NMI, ARI), i.e. the manuscript compound metric with its integration weight split equally between iLISI and 1−FOSCTTM; '
      'compound metric = 0.5·iLISI + 0.25·NMI + 0.25·ARI (manuscript Optuna objective); label-free = 0.5·iLISI + 0.5·(1−FOSCTTM) (manuscript label-free criterion); '
      'label-free + silhouette = 0.25·iLISI + 0.25·(1−FOSCTTM) + 0.5·silhouette of unsupervised Leiden clusters of the joint embedding (kNN 15, cosine, resolution 1; no cell-type labels). '
      'Cortical = DLPFC_Anderson, DLPFC_Ma, PFC_Zhu; 4 targets adds Midbrain_Adams. p = Wilcoxon signed-rank over cells (3 targets × 3 replicates), nominal and uncorrected; MDD is not used.\n\n'
      '## (a) Variant scores\n\n' + md_a() + '\n\n## (b) Paired contrasts\n\n' + md_b() + '\n\n## (c) Midbrain as a teacher (cortical targets)\n\n' + md_c()
      + '\n\n## (d) Resolution check of the silhouette score\n\n' + md_d() + '\n')
open(f'{DEST}/variant_selection_table.md', 'w').write(md)
open(f'{DEST}/variant_selection_table.tex', 'w').write('% (a)\n' + tex_a() + '\n\n% (b)\n' + tex_b() + '\n\n% (c)\n' + tex_c() + '\n\n% (d)\n' + tex_d() + '\n')
print(md)
