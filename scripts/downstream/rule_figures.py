"""
Internal figures for the plain vs LOSO consensus reappraisal (user request 2026-11-25; REVISION_FINDINGS §16; not manuscript panels).
Inputs: $OUTPATH/student_regime/rule_reappraisal/long.csv (students/rule_reappraisal.py), training logs, LOSO weight files, harness MDD
seed students ($OUTPATH/downstream/harness_students). No-dropout family (P0) unless stated.
  kdweights   ECLARE's confidence KD weights vs uniform: (a) logged weights, (b) same seeds with confidence vs uniform weights,
              (c) five student seeds on identical MDD teachers and data
  weights     clean LOSO weights per target, vs the quality of each teacher's own student, and the consensus target they produce
  scaling     metrics vs number of teachers (every subset), argmax / plain / LOSO; share of one-teacher additions that help
  badteacher  one bad teacher (shuffled pairs / class-swapped), reps 0-2: clean vs teacher omitted vs bad teacher kept, plain vs LOSO
  python rule_figures.py [kdweights weights scaling badteacher] -> $OUTPATH/pi_brief/rr_*.{png,pdf,csv}
"""
import os
import sys
import json
from glob import glob

os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, spearmanr

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
SR = os.path.join(OUTPATH, 'student_regime')
OUT = os.path.join(OUTPATH, 'pi_brief'); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
RULES = [('argmax', 'argmax OT', '#9a9a9a'), ('plain', 'plain consensus OT', '#d08c3c'), ('loso', 'LOSO consensus OT', '#2f4b6e')]
RCOL = {r: c for r, _, c in RULES}; RLAB = {r: l for r, l, _ in RULES}
DATASETS = ['DLPFC_Anderson', 'Midbrain_Adams', 'DLPFC_Ma', 'PFC_Zhu']
SRC_COL = {'DLPFC_Anderson': '#1b9e77', 'Midbrain_Adams': '#d95f02', 'DLPFC_Ma': '#7570b3', 'PFC_Zhu': '#e7298a'}
TM = {'DLPFC_Anderson': 'o', 'Midbrain_Adams': 's', 'DLPFC_Ma': '^', 'PFC_Zhu': 'D', 'MDD': 'P'}
P0 = 'p0+mmd10+mid'


def save(fig, name):
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=200, facecolor='white', bbox_inches='tight')
    plt.close(fig); print('written', os.path.join(OUT, name), flush=True)


def grid(ax):
    ax.grid(axis='y', color='#ececec', lw=0.5); ax.set_axisbelow(True)


def metrics(leaf):
    d = json.load(open(os.path.join(leaf, 'metrics_summary.json')))['target']
    return {'pair': 1 - d['foscttm_score'], 'ilisi': d['ilisis'], 'nmi': d['nmi'], 'ari': d['ari']}


def long():
    return pd.read_csv(os.path.join(SR, 'rule_reappraisal', 'long.csv'))


## ------------------------------------------------------------------ confidence KD weights
def fig_kdweights():
    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], hspace=0.55, wspace=0.38)
    ## a: logged weights (every leaf of the consensus and argmax configs that use them), deviation from 1/K per epoch
    ax = fig.add_subplot(gs[0, :3]); rows = []
    for cfg in [f'{P0}+otfused+fraw', P0, f'clean+mmd10+mid+otfused+fraw', 'clean+mmd10+mid']:
        for f in glob(os.path.join(SR, f'eclare_{cfg}', '*', 'all', '*', 'training_log.csv')):
            d = pd.read_csv(f); w = d[[c for c in d.columns if c.startswith('w_')]].iloc[1:]
            K = w.shape[1]
            for e, row in enumerate(w.values):
                for t, v in zip(w.columns, row):
                    rows.append(dict(cfg=cfg, target=f.split(os.sep)[-4], epoch=e, K=K, teacher=t[2:], w=v, dev=v - 1 / K))
    W = pd.DataFrame(rows); W.to_csv(os.path.join(OUT, 'rr_kdweights_logged.csv'), index=False)
    for K, col in [(3, '#4c78a8'), (4, '#b07aa1')]:
        x = W[W.K == K]
        ax.scatter(x.epoch + np.random.default_rng(K).uniform(-0.3, 0.3, len(x)), x.w, s=5, color=col, alpha=0.5, lw=0,
                   label=f'{"paired targets" if K == 3 else "MDD"}: K = {K} teachers (1/K = {1 / K:.3f})')
        ax.axhline(1 / K, color=col, lw=0.8, ls='--')
    ax.set_ylim(0, 0.5); ax.set_xlabel('epoch'); ax.set_ylabel('KD weight of a teacher')
    ax.set_title(f'a  ECLARE confidence KD weights as trained (every student, both families; max |w - 1/K| = {W.dev.abs().max():.4f})',
                 fontsize=9, loc='left')
    ax.legend(frameon=False, fontsize=7, loc='lower right'); grid(ax)
    ## b: same seeds, confidence vs exactly uniform weights (P0, paired 12 cells + MDD 3 reps): per-cell values
    keys = [('pair', '1-FOSCTTM'), ('ilisi', 'iLISI'), ('nmi', 'NMI'), ('ari', 'ARI')]
    rec = []
    for fam, base in [('P0', P0), ('P2', 'clean+mmd10+mid')]:
        for f in glob(os.path.join(SR, f'eclare_{base}+otfused+fraw+wuni', '*', 'all', '*', 'metrics_summary.json')):
            T, _, r = f.split(os.sep)[-4:-1]
            u = metrics(os.path.dirname(f)); c = metrics(os.path.join(SR, f'eclare_{base}+otfused+fraw', T, 'all', r))
            rec.append(dict(fam=fam, target=T, rep=int(r), **{f'conf_{k}': c[k] for k, _ in keys}, **{f'uni_{k}': u[k] for k, _ in keys}))
    D = pd.DataFrame(rec); D.to_csv(os.path.join(OUT, 'rr_kdweights_conf_vs_uniform.csv'), index=False)
    sub = gs[1, :].subgridspec(1, 5, wspace=0.42)
    for j, (k, name) in enumerate(keys):
        ax = fig.add_subplot(sub[j]); x = D[D.fam == 'P0']
        if k == 'pair':
            x = x[x.target != 'MDD']
        for T in x.target.unique():
            e = x[x.target == T]
            ax.scatter(e[f'conf_{k}'], e[f'uni_{k}'], marker=TM[T], s=24, color='#2f4b6e' if T != 'MDD' else '#b07aa1',
                       edgecolors='white', linewidths=0.4, zorder=3)
        lo = min(x[f'conf_{k}'].min(), x[f'uni_{k}'].min()); hi = max(x[f'conf_{k}'].max(), x[f'uni_{k}'].max()); pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color='#888888', lw=0.7, ls='--')
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel('confidence KD weights'); ax.set_ylabel('uniform KD weights' if j == 0 else '')
        dd = (x[f'uni_{k}'] - x[f'conf_{k}']).abs()
        ax.set_title(f'{"b  " if j == 0 else ""}{name}\nmean |d| {dd.mean():.3f} (n {len(dd)})', fontsize=8.5, loc='left')
    ## c: five student seeds, identical teachers / split (MDD, P0 harness students)
    ax = fig.add_subplot(sub[4]); hs = os.path.join(OUTPATH, 'downstream', 'harness_students'); rows = []
    for st, lab in [('P0l', 'LOSO'), ('P0u', 'uniform')]:
        for f in sorted(glob(os.path.join(hs, st, 'MDD', '?', 'metrics_summary.json'))):
            m = metrics(os.path.dirname(f)); rows.append(dict(set=lab, **m))
    S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT, 'rr_kdweights_mdd_seeds.csv'), index=False)
    for i, (k, name) in enumerate(keys[1:]):
        for j, (lab, col) in enumerate([('LOSO', '#2f4b6e'), ('uniform', '#d08c3c')]):
            v = S[S.set == lab][k].values; x0 = i + (j - 0.5) * 0.3
            ax.scatter(np.full(len(v), x0), v, s=18, color=col, edgecolors='white', linewidths=0.4, zorder=3, label=lab if i == 0 else None)
            ax.plot([x0 - 0.1, x0 + 0.1], [v.mean()] * 2, color='#222222', lw=1.4)
    ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n in keys[1:]]); grid(ax)
    ax.set_title('c  MDD: 5 student seeds,\nsame teachers and data', fontsize=8.5, loc='left')
    ax.legend(frameon=False, fontsize=7, loc='upper left', bbox_to_anchor=(1.0, 1.0), title='KD / OT weights', title_fontsize=7)
    fig.text(0.5, 0.005, 'b: no-dropout family; markers = target (paired: 4 targets x 3 reps; MDD +: 3 reps); the two arms differ only by weights within '
             f'{W.dev.abs().max():.4f} of 1/K. Pairing stays on the diagonal; iLISI / NMI / ARI move as much as between seeds (c): the training is '
             'chaotic, the weights are not the cause.', ha='center', fontsize=7, color='#555555')
    save(fig, 'rr_kdweights')
    print(D.groupby('fam').apply(lambda x: pd.Series({k: (x[f'uni_{k}'] - x[f'conf_{k}']).abs().mean() for k, _ in keys})).round(3))
    print(S.groupby('set')[['ilisi', 'nmi', 'ari']].agg(['mean', 'std']).round(3))


## ------------------------------------------------------------------ clean LOSO weights
def fig_weights():
    """clean LOSO weights and what earns them: each teacher's zero-shot pairing on the other paired datasets (what LOSO sees), and
    whether that transfer predicts the teacher's pairing on the target itself"""
    teach = os.path.join(OUTPATH, 'clip_teacher_nat08111004')
    zs = lambda V, S, r: 1 - json.load(open(os.path.join(teach, V, S, str(r), 'metrics_summary.json')))['target']['foscttm_score']
    rows = []
    for T in DATASETS + ['MDD']:
        for r in range(3):
            for S, w in json.load(open(os.path.join(SR, 'ensemble_diag', f'weights_{T}_{r}.json')))['loso'].items():
                vals = [zs(V, S, r) for V in DATASETS if V not in (S, T)]
                rows.append(dict(target=T, rep=r, teacher=S, weight=w, transfer=np.mean(vals), n_val=len(vals),
                                 on_target=zs(T, S, r) if T != 'MDD' else np.nan))
    W = pd.DataFrame(rows); W.to_csv(os.path.join(OUT, 'rr_loso_weights_clean.csv'), index=False)
    M = W.groupby(['target', 'teacher'])[['weight', 'transfer', 'on_target']].mean().reset_index()
    tg = DATASETS + ['MDD']
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1, 1], wspace=0.38))
    ## a: weights per target
    ax = axes[0]
    for i, T in enumerate(tg):
        d = W[W.target == T].groupby('teacher').weight.agg(['mean', 'min', 'max'])
        teachers = [t for t in SRC_COL if t in d.index]; n = len(teachers)
        for j, t in enumerate(teachers):
            x = i + (j - (n - 1) / 2) * 0.18
            ax.bar(x, d.loc[t, 'mean'], width=0.16, color=SRC_COL[t], edgecolor='white')
            ax.plot([x, x], [d.loc[t, 'min'], d.loc[t, 'max']], color='#222222', lw=0.8)
        ax.plot([i - 0.4, i + 0.4], [1 / n] * 2, color='#444444', lw=0.8, ls='--')
    ax.set_xticks(range(len(tg))); ax.set_xticklabels([t.replace('_', '\n') for t in tg], fontsize=7)
    ax.set_xlabel('target'); ax.set_ylabel('LOSO weight (mean of 3 reps; bar = range)'); ax.set_ylim(0, 0.55); grid(ax)
    ax.set_title('a  LOSO weight of each teacher (dashed = uniform)', fontsize=9, loc='left')
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=t) for t, c in SRC_COL.items()], frameon=False, fontsize=7,
              loc='upper right', ncol=2, title='teacher (source dataset)', title_fontsize=7)
    ## b: what earns the weight: drop in true-partner recovery on the held-out paired datasets when the teacher is removed (loso_contributions.py)
    ax = axes[1]; Cn = pd.read_csv(os.path.join(SR, 'rule_reappraisal', 'loso_contributions.csv'))
    G = Cn.groupby(['target', 'teacher']).agg(weight=('weight', 'mean'), d_ll=('d_ll', 'mean')).reset_index()
    G['factor'] = np.exp(G.d_ll); rhos = []
    for T in tg:
        e = G[G.target == T].sort_values('factor')
        ax.plot(e.factor, e.weight, color='#cccccc', lw=0.7, zorder=1)
        for _, x in e.iterrows():
            ax.scatter(x.factor, x.weight, marker=TM[T], s=42, color=SRC_COL[x.teacher], edgecolors='#222222', linewidths=0.4, zorder=3)
        rhos.append(spearmanr(e.factor, e.weight)[0])
    ax.set_xlabel('how much less likely the true partner becomes\nwhen this teacher is removed (x-fold; other paired datasets)')
    ax.set_ylabel('LOSO weight'); grid(ax)
    ax.set_title(f'b  What the teacher adds on other paired datasets\n(Spearman {spearmanr(G.factor, G.weight)[0]:+.2f} pooled; within target '
                 f'{", ".join(f"{r_:+.1f}" for r_ in rhos)})', fontsize=8, loc='left')
    ax.legend(handles=[plt.Line2D([], [], marker=TM[T], ls='', color='#888888', markeredgecolor='#222222', markersize=5, label=T) for T in tg],
              frameon=False, fontsize=6.5, loc='lower right', title='target (lines join its teachers)', title_fontsize=6.5)
    ## c: how much the weights change the alignment target (weights_match_change.py)
    ax = axes[2]; Mc = pd.read_csv(os.path.join(SR, 'rule_reappraisal', 'weights_match_change.csv'))
    comps = [('uniform vs LOSO weights', '#2f4b6e', 'LOSO instead of uniform weights'), ('uniform vs one teacher left out', '#d08c3c', 'one teacher left out'),
             ('one teacher vs another', '#aaaaaa', 'two single teachers')]
    for j, (c, col, lab) in enumerate(comps):
        v = Mc[Mc.comparison == c].groupby('target').changed.mean().reindex(tg)
        ax.bar(np.arange(len(tg)) + (j - 1) * 0.26, 100 * v.values, width=0.24, color=col, label=lab)
        for x, y in zip(np.arange(len(tg)) + (j - 1) * 0.26, v.values):
            ax.text(x, 100 * y + 1, f'{100 * y:.0f}', ha='center', fontsize=6)
    ax.set_xticks(range(len(tg))); ax.set_xticklabels([t.replace('_', '\n') for t in tg], fontsize=7); ax.set_ylim(0, 135)
    ax.set_ylabel('% of nuclei re-paired in the OT alignment target'); grid(ax)
    ax.set_title('c  Effect of the weights on the alignment target\n(800 x 800 target batches; one-to-one OT matches)', fontsize=8.5, loc='left')
    ax.legend(frameon=False, fontsize=6.5, loc='upper left', ncol=3, handlelength=1, columnspacing=0.8)
    fig.text(0.5, -0.05, 'LOSO weights are fitted without the target: the stacked teachers must recover the true RNA-ATAC partners of the other paired datasets '
             '(neither the teacher\'s training dataset nor the target). b: removing a teacher from that fit lowers the probability given to the true partner by '
             'the plotted factor (mean over validation datasets and reps). c: exact one-to-one matching is sensitive (two teachers disagree on almost every '
             'match); most re-pairings swap a partner for a near-equivalent nucleus of the same cell type.', ha='center', fontsize=7, color='#555555', wrap=True)
    save(fig, 'rr_loso_weights_clean')
    print(G.round(3).to_string())


## ------------------------------------------------------------------ number of teachers
def fig_scaling(fam='P0'):
    L = long(); L = L[(L.family == fam) & L.deg_mode.isna()]
    base = L[L.method.isin(['kdclip', 'eclare', 'eclare2', 'eclare3'])]
    G = pd.read_csv(os.path.join(SR, 'rule_reappraisal', f'superset_gains_{fam}.csv'))
    scopes = [('paired', DATASETS, [('pair', '1-FOSCTTM'), ('ilisi', 'iLISI'), ('nmi', 'NMI'), ('ari', 'ARI'), ('overall', 'overall')]),
              ('MDD', ['MDD'], [('ilisi', 'iLISI'), ('nmi', 'NMI'), ('ari', 'ARI'), ('overall', 'overall')])]
    fig, axes = plt.subplots(2, 6, figsize=(19, 7.2), gridspec_kw=dict(hspace=0.5, wspace=0.42))
    out = []
    for row, (scope, tg, keys) in enumerate(scopes):
        b = base[base.target.isin(tg)]
        for j, (k, name) in enumerate(keys):
            ax = axes[row, j]
            for rule, lab, col in RULES:
                x = pd.concat([b[b.method == 'kdclip'], b[(b.rule == rule) & (b.method != 'kdclip')]])
                per = x.groupby(['target', 'rep', 'k', 'subset'])[k].mean().reset_index()
                cell = per.groupby(['target', 'rep', 'k'])[k].agg(['mean', 'min', 'max']).reset_index()
                s = cell.groupby(['target', 'k'])[['mean', 'min', 'max']].mean().groupby('k').mean()
                off = {'argmax': -0.06, 'plain': 0, 'loso': 0.06}[rule]
                ax.fill_between(s.index + off, s['min'], s['max'], color=col, alpha=0.12, lw=0)
                ax.plot(s.index + off, s['mean'], marker='o', color=col, lw=1.6, ms=4, label=lab)
                for kk, v in s['mean'].items():
                    out.append(dict(scope=scope, rule=rule, metric=k, k=kk, mean=v, worst=s.loc[kk, 'min'], best=s.loc[kk, 'max']))
            ax.set_xticks(sorted(b.k.unique())); ax.set_xlabel('number of teachers (k = 1: KD-CLIP)')
            ax.set_title(f'{scope}: {name}', fontsize=9, loc='left'); grid(ax)
        ## % of one-teacher additions that improve the overall score
        ax = axes[row, 5] if scope == 'paired' else axes[row, 4]
        g = G[G.scope == scope]; steps = sorted(g.step.unique(), key=lambda s: int(s[0]))
        for i, (rule, lab, col) in enumerate(RULES):
            v = [100 * (g[(g.rule == rule) & (g.step == st)].overall > 0).mean() for st in steps]
            ax.bar(np.arange(len(steps)) + (i - 1) * 0.26, v, width=0.24, color=col)
            for xx, vv in zip(np.arange(len(steps)) + (i - 1) * 0.26, v):
                ax.text(xx, vv + 1, f'{vv:.0f}', ha='center', fontsize=6)
        ax.axhline(50, color='#444444', lw=0.7, ls='--'); ax.set_ylim(0, 105)
        ax.set_xticks(range(len(steps))); ax.set_xticklabels([s.replace('->', ' → ') for s in steps])
        n = [len(g[(g.rule == 'loso') & (g.step == st)]) for st in steps]
        ax.set_title(f'{scope}: % of additions improving overall\n(n = {", ".join(map(str, n))} subset → superset pairs)', fontsize=8.5, loc='left')
        grid(ax)
    axes[1, 5].axis('off')
    axes[0, 0].legend(frameon=False, fontsize=7, loc='lower right')
    fig.text(0.5, 0.01, f'{"No-dropout" if fam == "P0" else "Dropout + clean-MMD"} family. Line = mean over every k-teacher subset, then replicates and targets; '
             'band = worst to best subset. overall = 0.4 x integration (mean of 1-FOSCTTM and iLISI; MDD: iLISI) + 0.6 x mean(NMI, ARI). '
             'Paired targets: 4 x 3 reps (k ≤ 3); MDD: 3 reps (k ≤ 4).', ha='center', fontsize=7, color='#555555')
    save(fig, f'rr_teacher_scaling{"" if fam == "P0" else "_" + fam}')
    pd.DataFrame(out).to_csv(os.path.join(OUT, f'rr_teacher_scaling_{fam}.csv'), index=False)


## ------------------------------------------------------------------ one bad teacher
def fig_badteacher():
    L = long(); L = L[L.family == 'P0']
    rows = []
    for mode in ['shuf', 'ctswap']:
        for rule in ['plain', 'loso', 'argmax']:
            b = L[(L.deg_mode == mode) & (L.rule == rule)]
            for _, x in b.iterrows():
                omit = '+'.join(sorted(set(x.subset.split('+')) - {x.deg_source}))
                c = L[(L.method == 'eclare') & (L.rule == rule) & (L.target == x.target) & (L.rep == x.rep)]
                o = L[L.method.isin(['eclare2', 'eclare3']) & (L.rule == rule) & (L.target == x.target) & (L.rep == x.rep) & (L.subset == omit)]
                for kind, src in [('clean', c), ('omitted', o), ('bad', b.loc[[x.name]])]:
                    if len(src):
                        rows.append(dict(mode=mode, rule=rule, target=x.target, rep=x.rep, deg_source=x.deg_source, kind=kind,
                                         **{k: float(src[k].iloc[0]) for k in ['pair', 'ilisi', 'nmi', 'ari', 'overall']}))
    D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, 'rr_bad_teacher.csv'), index=False)
    cols = [('paired', 'pair', '1-FOSCTTM'), ('paired', 'ilisi', 'iLISI'), ('paired', 'ari', 'ARI'), ('MDD', 'ilisi', 'iLISI'), ('MDD', 'ari', 'ARI')]
    kinds = [('clean', 'all teachers healthy', '#ffffff'), ('omitted', 'bad teacher simply left out', '#dddddd'), ('bad', 'bad teacher kept', None)]
    titles = {'shuf': 'teacher trained on shuffled pairs (collapsed)', 'ctswap': 'teacher trained with every cell class paired to the wrong class'}
    fig, axes = plt.subplots(2, 5, figsize=(18, 7.6), gridspec_kw=dict(hspace=0.55, wspace=0.32))
    rng = np.random.default_rng(0)
    for i, mode in enumerate(['shuf', 'ctswap']):
        for j, (scope, k, name) in enumerate(cols):
            ax = axes[i, j]
            d = D[(D['mode'] == mode) & ((D.target == 'MDD') if scope == 'MDD' else (D.target != 'MDD'))]
            for g, rule in enumerate(['plain', 'loso']):
                col = RCOL[rule]
                for h, (kind, _, fill) in enumerate(kinds):
                    x0 = g + (h - 1) * 0.27; v = d[(d.rule == rule) & (d.kind == kind)][k].values
                    if not len(v):
                        continue
                    bp = ax.boxplot(v, positions=[x0], widths=0.22, patch_artist=True, showfliers=False, medianprops=dict(color='#222222', lw=1.4),
                                    whiskerprops=dict(color='#666666', lw=0.8), capprops=dict(color='#666666', lw=0.8), boxprops=dict(edgecolor=col, lw=1.2))
                    bp['boxes'][0].set_facecolor(fill or col); bp['boxes'][0].set_alpha(0.45 if fill is None else 1)
                    ax.scatter(x0 + rng.uniform(-0.06, 0.06, len(v)), v, s=6, color=col, alpha=0.6, lw=0, zorder=3)
                    ax.text(x0, np.max(v), f'{np.mean(v):.3f}', fontsize=6, ha='center', va='bottom', color='#333333')
            ## LOSO - plain with the bad teacher kept, per cell
            a = d[(d.rule == 'loso') & (d.kind == 'bad')].set_index(['target', 'rep', 'deg_source'])[k]
            p = d[(d.rule == 'plain') & (d.kind == 'bad')].set_index(['target', 'rep', 'deg_source'])[k]
            dd = (a - p).dropna(); pv = wilcoxon(dd).pvalue if len(dd) >= 6 else np.nan
            ax.set_xticks([0, 1]); ax.set_xticklabels(['plain consensus', 'LOSO consensus'], fontsize=7.5); grid(ax)
            ax.set_title(f'{scope} {name}\nLOSO - plain (bad kept): {dd.mean():+.3f}, {int((dd > 0).sum())}/{len(dd)}'
                         + (f', p {pv:.1g}' if pv == pv else ''), fontsize=8, loc='left')
        axes[i, 0].text(-0.32, 1.32, f'{"ab"[i]}  {titles[mode]}', transform=axes[i, 0].transAxes, fontsize=9.5, fontweight='bold')
    axes[0, -1].legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor=f or '#9aa7b8', edgecolor='#555555', label=l) for _, l, f in kinds],
                       frameon=False, fontsize=7.5, loc='upper left', bbox_to_anchor=(1.02, 1.0))
    fig.text(0.5, 0.01, 'No-dropout family, replicates 0-2. Paired: 4 targets x 3 choices of bad teacher x 3 reps = 36 cells; MDD: 4 choices x 3 reps = 12 cells. '
             '"left out" = the clean 2-teacher (paired) / 3-teacher (MDD) student without that teacher, same rule and replicate. '
             'LOSO weight of the bad teacher 0.013-0.039 (n = 96 weight fits).', ha='center', fontsize=7, color='#555555')
    save(fig, 'rr_bad_teacher')
    print(D.groupby(['mode', 'rule', 'kind', D.target == 'MDD'])[['pair', 'ilisi', 'ari']].mean().round(3).to_string())


def fig_bad_weights():
    """LOSO weight of the degraded teacher (shuf / ctswap reps 0-2, ctswap2 rep 0) vs the same source's clean weight and the healthy teachers"""
    rows = []
    for mode in ['shuf', 'ctswap', 'ctswap2']:
        for f in glob(os.path.join(SR, f'ensemble_diag_{mode}', 'weights_*_deg_*.json')):
            name = os.path.basename(f)[len('weights_'):-len('.json')]; tr, S = name.split('_deg_'); T, r = tr.rsplit('_', 1)
            clean = json.load(open(os.path.join(SR, 'ensemble_diag', f'weights_{T}_{r}.json')))['loso']
            for t, w in json.load(open(f))['loso'].items():
                rows.append(dict(mode=mode, target=T, rep=int(r), bad=S, teacher=t, weight=w, clean_weight=clean[t], K=len(clean)))
    B = pd.DataFrame(rows); B.to_csv(os.path.join(OUT, 'rr_bad_teacher_weights.csv'), index=False)
    titles = {'shuf': 'trained on shuffled pairs\n(collapsed)', 'ctswap': 'every cell class paired\nto the wrong class',
              'ctswap2': 'two most abundant classes\nswapped (rep 0)'}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True, gridspec_kw=dict(wspace=0.08))
    rng = np.random.default_rng(0); tg = DATASETS + ['MDD']
    for ax, mode in zip(axes, ['shuf', 'ctswap', 'ctswap2']):
        d = B[B['mode'] == mode]
        for i, T in enumerate(tg):
            e = d[d.target == T]
            if not len(e):
                continue
            good = e[e.teacher != e.bad]; bad = e[e.teacher == e.bad]
            ax.scatter(i - 0.18 + rng.uniform(-0.07, 0.07, len(good)), good.weight, s=10, color='#9ab0c8', lw=0, zorder=2)
            for _, x in bad.iterrows():
                xx = i + 0.18 + rng.uniform(-0.08, 0.08)
                ax.plot([xx - 0.12, xx], [x.clean_weight, x.weight], color=SRC_COL[x.bad], lw=0.6, alpha=0.6, zorder=2)
                ax.scatter(xx - 0.12, x.clean_weight, s=10, color=SRC_COL[x.bad], alpha=0.6, lw=0, zorder=3)
                ax.scatter(xx, x.weight, s=30, marker='X', color=SRC_COL[x.bad], edgecolors='#222222', linewidths=0.4, zorder=4)
            ax.plot([i - 0.4, i + 0.4], [1 / e.K.iloc[0]] * 2, color='#444444', lw=0.8, ls='--')
        bw = d[d.teacher == d.bad].weight
        ax.set_title(f'{titles[mode]}: bad-teacher weight {bw.mean():.3f} ({bw.min():.3f}-{bw.max():.3f}, n {len(bw)})', fontsize=8.5, loc='left')
        ax.set_xticks(range(len(tg))); ax.set_xticklabels([t.replace('_', '\n') for t in tg], fontsize=7); grid(ax)
    axes[0].set_ylabel('LOSO weight')
    axes[-1].legend(handles=[plt.Line2D([], [], marker='X', ls='', color='#777777', markeredgecolor='#222222', markersize=7, label='degraded teacher: its weight (colour = source)'),
                             plt.Line2D([], [], marker='o', ls='-', lw=0.6, color='#777777', markersize=3, label='same teacher before degrading\n(clean fit; line = drop)'),
                             plt.Line2D([], [], marker='o', ls='', color='#9ab0c8', markersize=4, label='the other teachers in the same fit\n(they take up the freed weight)'),
                             plt.Line2D([], [], color='#444444', ls='--', lw=0.8, label='uniform (1 / K)')],
                    frameon=False, fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1.0))
    fig.text(0.5, -0.03, 'LOSO weights fitted on the other paired datasets only (no target data, no labels), with the degraded teacher in place of the '
             'healthy one on the target and on the validation datasets. Shuffled-pair and class-swapped: reps 0-2; partial swap: rep 0.',
             ha='center', fontsize=7, color='#555555')
    save(fig, 'rr_bad_teacher_weights')
    print(B[B.teacher == B.bad].groupby(['mode', 'target']).weight.agg(['mean', 'min', 'max']).round(3).to_string())


if __name__ == '__main__':
    todo = sys.argv[1:] or ['kdweights', 'weights', 'scaling', 'badteacher']
    for t in todo:
        {'kdweights': fig_kdweights, 'weights': fig_weights, 'scaling': fig_scaling, 'scaling_P2': lambda: fig_scaling('P2'),
         'badteacher': fig_badteacher, 'badweights': fig_bad_weights}[t]()
