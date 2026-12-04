"""
Supplementary figure for R3.1 (2026-12-02): teachers trained on corrupted paired data (no title or statistics stamps; numbers go to the
caption and to the CSV written next to the figure). No-dropout family (the Fig. 2 setting), replicates 0-2.
  (a) LOSO weight of the corrupted teacher (fitted on the other paired datasets only, no target data and no labels) vs the healthy
      teachers of the same fit, for three corruptions: shuffled RNA-ATAC pairs, every cell class paired with the wrong class, the two
      most abundant classes swapped. Paired targets (3 teachers) and MDD (4 teachers). Corrupted teacher coloured AND shaped by the
      dataset it was trained on (Fig. 2 Dark2 colours; DLPFC_Anderson circle, Midbrain_Adams square, DLPFC_Ma triangle, PFC_Zhu diamond).
  (b) Students on the paired targets with one corrupted teacher among three: 1-FOSCTTM, iLISI, NMI, ARI with uniform-weight (plain)
      consensus OT vs LOSO-weighted consensus OT; box fill = all teachers healthy (open) / corrupted teacher left out (hatched) /
      corrupted teacher kept (solid); box colour = weighting rule. Rows = corruption (shuffled pairs, all classes swapped).
  (c) Single-teacher students inherit their teacher's quality: KD-CLIP student vs its CLIP teacher, target 1-FOSCTTM (36 runs = 4
      targets x 3 source datasets x 3 replicates; the CLIP teacher is trained on the paired source dataset and embeds the target's
      held-out evaluation nuclei zero-shot; the KD-CLIP student is trained on the target with its pairing hidden, distilled from that
      one teacher, and scored on the same evaluation nuclei).
2026-12-02 (canvas note r31-bad-teacher): (a) colour + shape by corrupted teacher's dataset; (b) unambiguous fills, NMI / ARI added;
MDD twin (supfig_bad_teacher_mdd: same layout, iLISI / NMI / ARI, 4 teachers, 12 runs per box); delta twin (supfig_bad_teacher_delta:
change vs all teachers healthy, same rule / target / replicate, paired and MDD) for comparison with the earlier replicate-0 plot
(pi_brief/pi_broken_teacher.png).
2026-12-04 (user): new row (d) in the main figure = change caused by keeping the corrupted teacher (kept - all teachers healthy, same
rule / target / replicate), paired targets, 4 metrics x 2 corruptions, uniform vs LOSO weights; boxes only (median; no mean marker, user);
MDD rows tried and dropped (user: S7 stays paired-only); LOSO - uniform difference of the
deltas tested with a paired Wilcoxon test (values CSV, caption).
Inputs: $OUTPATH/pi_brief/rr_bad_teacher.csv and rr_bad_teacher_weights.csv (rule_figures.py badteacher badweights, from
student_regime/rule_reappraisal/long.csv and ensemble_diag_*), native_benchmark_08111004/metrics_long.csv (kdclip_p0, clip_teacher).
  python supfig_bad_teacher.py -> $OUTPATH/student_regime/figures/supfig_bad_teacher{,_mdd,_delta}.{png,pdf}, supfig_bad_teacher_values.csv
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import spearmanr, wilcoxon

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
OUT = os.path.join(OUTPATH, 'student_regime', 'figures')
INK, INK2 = '#0b0b0b', '#52514e'
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'pdf.fonttype': 42,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK, 'hatch.linewidth': 0.7})
RULE = {'plain': ('uniform', '#d08c3c'), 'loso': ('LOSO', '#2f4b6e')}
## box style per kind: (label, face, hatch); face None = solid in the rule colour
KIND = [('clean', 'all teachers healthy', 'white', ''), ('omitted', 'corrupted teacher left out', 'white', '////'),
        ('bad', 'corrupted teacher kept', None, '')]
MODES = [('shuf', 'shuffled pairs'), ('ctswap', 'all classes swapped'), ('ctswap2', 'two classes swapped')]
DS = {'DLPFC_Anderson': ('#1b9e77', 'o'), 'Midbrain_Adams': ('#d95f02', 's'), 'DLPFC_Ma': ('#7570b3', '^'), 'PFC_Zhu': ('#e7298a', 'D')}
GOOD = '#b8c2cc'
METS = [('pair', '1-FOSCTTM'), ('ilisi', 'iLISI'), ('nmi', 'NMI'), ('ari', 'ARI')]


def label(ax, s, x=-0.30, y=1.06):
    ax.text(x, y, s.upper(), transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom')  # 2026-12-04: uppercase panel letters (Cell Press)


def rule_ticks(ax):
    ax.set_xticks([0, 1]); ax.set_xticklabels([RULE[r][0] for r in ['plain', 'loso']])
    for t, r in zip(ax.get_xticklabels(), ['plain', 'loso']):
        t.set_color(RULE[r][1]); t.set_fontweight('bold')
    ax.set_xlim(-0.5, 1.5)


def panel_weights(ax, lax, W, rng, vals):
    for i, (mode, lab) in enumerate(MODES):
        d = W[W['mode'] == mode]
        good, bad = d[d.teacher != d.bad], d[d.teacher == d.bad]
        ax.scatter(i - 0.17 + rng.uniform(-0.1, 0.1, len(good)), good.weight, s=7, color=GOOD, lw=0, zorder=2)
        for ds, (col, mk) in DS.items():
            b = bad[bad.bad == ds]
            ax.scatter(i + 0.17 + rng.uniform(-0.1, 0.1, len(b)), b.weight, s=18, marker=mk, color=col, edgecolors='white', linewidths=0.3,
                       alpha=0.9, zorder=3)
        vals.append(dict(panel='a', mode=mode, corrupted_mean=bad.weight.mean(), corrupted_min=bad.weight.min(), corrupted_max=bad.weight.max(),
                         n_fits=len(bad), healthy_mean=good.weight.mean(),
                         **{f'corrupted_mean_{ds}': bad[bad.bad == ds].weight.mean() for ds in DS}))
    ax.axhline(1 / 3, color=INK2, lw=0.7, ls='--', zorder=1)
    ax.axhline(1 / 4, color=INK2, lw=0.7, ls=':', zorder=1)
    ax.set_xticks(range(len(MODES))); ax.set_xticklabels(['shuffled\npairs', 'all classes\nswapped', 'two classes\nswapped'])
    ax.set_xlim(-0.6, len(MODES) - 0.4)
    ax.set_ylabel('teacher weight (LOSO)'); ax.set_ylim(0, None)
    ds_h = [Line2D([], [], marker=mk, ls='', color=col, markeredgecolor='white', markersize=6, label=ds) for ds, (col, mk) in DS.items()]
    other = [Line2D([], [], marker='o', ls='', color=GOOD, markersize=4, label='healthy teachers, same fit (A)'),
             Line2D([], [], color=INK2, lw=0.7, ls='--', label='uniform weight, 3 teachers (A)'),
             Line2D([], [], color=INK2, lw=0.7, ls=':', label='uniform weight, 4 teachers, MDD (A)'),
             Line2D([], [], color='#bdbdbd', lw=0.7, ls='--', label='identity line (C)')]
    lax.axis('off')
    hs = [h for pair in zip(ds_h, other) for h in pair]   # column-major fill: datasets on the first row
    lax.legend(handles=hs, ncol=4, frameon=False, fontsize=8, loc='center', columnspacing=1.4, handletextpad=0.4,
               title="dataset: training data of the corrupted teacher (A), target (C)", title_fontsize=8)


def panel_kd(ax, KT, vals):
    for T, (col, mk) in DS.items():
        e = KT[KT.target == T]
        ax.scatter(e.teacher, e.student, s=14, marker=mk, color=col, alpha=0.85, lw=0, label=T)
    lo, hi = min(KT.teacher.min(), KT.student.min()) - 0.01, max(KT.teacher.max(), KT.student.max()) + 0.01
    ax.plot([lo, hi], [lo, hi], color='#bdbdbd', lw=0.7, ls='--', zorder=0)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel('CLIP teacher 1-FOSCTTM'); ax.set_ylabel('KD-CLIP student 1-FOSCTTM')
    rho = spearmanr(KT.teacher, KT.student)[0]
    within = {T: spearmanr(e.teacher, e.student)[0] for T, e in KT.groupby('target')}
    vals.append(dict(panel='c', n_runs=len(KT), spearman=rho, within_min=min(within.values()), within_max=max(within.values()),
                     mean_student_minus_teacher=float((KT.student - KT.teacher).mean())))


def boxes(ax, D, mode, met, rng):
    for g, rule in enumerate(['plain', 'loso']):
        col = RULE[rule][1]
        for q, (kind, _, face, hatch) in enumerate(KIND):
            d = D[(D['mode'] == mode) & (D.rule == rule) & (D.kind == kind)]
            if kind == 'clean':
                d = d.drop_duplicates(['target', 'rep'])
            v = d[met].dropna().values
            x0 = g + (q - 1) * 0.27
            bp = ax.boxplot(v, positions=[x0], widths=0.22, patch_artist=True, showfliers=False,
                            medianprops=dict(color='#222222', lw=1.1), whiskerprops=dict(color='#777777', lw=0.6),
                            capprops=dict(color='#777777', lw=0.6), boxprops=dict(edgecolor=col, lw=1.0))
            b = bp['boxes'][0]; b.set_facecolor(face or col); b.set_hatch(hatch)
            if face is None:
                b.set_alpha(0.75)
            ax.scatter(x0 + rng.uniform(-0.05, 0.05, len(v)), v, s=3, color='#444444' if face is None else col, alpha=0.55, lw=0, zorder=3)
    rule_ticks(ax)


def stats(D, target_set, mode, met, vals):
    """mean per rule x kind; deltas vs all healthy (same rule, target, replicate); LOSO - uniform with the corrupted teacher kept"""
    sub = D[D['mode'] == mode]
    c = sub[sub.kind == 'clean'].drop_duplicates(['rule', 'target', 'rep']).set_index(['rule', 'target', 'rep'])[met]
    for rule in ['plain', 'loso']:
        row = dict(panel='b', targets=target_set, mode=mode, metric=met, rule=rule)
        for kind, *_ in KIND:
            d = sub[(sub.rule == rule) & (sub.kind == kind)]
            if kind == 'clean':
                d = d.drop_duplicates(['target', 'rep'])
            row[f'mean_{kind}'] = float(d[met].mean())
            if kind != 'clean':
                x = d.set_index(['rule', 'target', 'rep'])[met]
                row[f'delta_{kind}_vs_healthy'] = float((x - c.reindex(x.index).values).mean())
        row['n_runs'] = int(((sub.rule == rule) & (sub.kind == 'bad')).sum())
        vals.append(row)
    a_ = sub[(sub.rule == 'loso') & (sub.kind == 'bad')].set_index(['target', 'rep', 'deg_source'])[met]
    p_ = sub[(sub.rule == 'plain') & (sub.kind == 'bad')].set_index(['target', 'rep', 'deg_source'])[met]
    dd = (a_ - p_).dropna()
    if len(dd):
        vals.append(dict(panel='b', targets=target_set, mode=mode, metric=met, contrast='LOSO - uniform, corrupted teacher kept',
                         mean=float(dd.mean()), n_better=int((dd > 0).sum()), n=len(dd), p_wilcoxon=float(wilcoxon(dd).pvalue)))


def legend_b(fig, y, mean=False):
    hs = [Patch(facecolor=face or INK2, edgecolor=INK2, hatch=hatch, alpha=0.75 if face is None else 1, label=lab) for _, lab, face, hatch in KIND]
    hs += [Patch(facecolor='white', edgecolor=RULE[r][1], lw=1.4, label=f'{RULE[r][0]} teacher weights') for r in ['plain', 'loso']]
    if mean:   # 2026-12-04: mean marker of the delta row (d)
        hs += [Line2D([], [], marker='D', ls='', color='white', markeredgecolor=INK, markeredgewidth=0.9, markersize=5, label='mean (D)')]
    fig.legend(handles=hs, ncol=6 if mean else 5, frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, y), handlelength=1.6,
               columnspacing=1.0 if mean else 1.2)


def box_grid(fig, gs_rows, D, metrics, rng, letter=None, row0=0):
    """gs_rows: a GridSpec; rows row0, row0 + 1 hold the two corruptions, one column per metric"""
    for r, (mode, mlab) in enumerate(MODES[:2]):
        for h, (met, ylab) in enumerate(metrics):
            ax = fig.add_subplot(gs_rows[row0 + r, h])
            boxes(ax, D, mode, met, rng)
            ax.set_ylabel(ylab)
            if h == 0:
                ax.text(0.0, 1.05, mlab, transform=ax.transAxes, fontsize=8.5, ha='left', va='bottom', color=INK, fontstyle='italic')
                if r == 0 and letter:
                    label(ax, letter, x=-0.45, y=1.05)



def deltas(D, mode, rule, met):
    """kept - all healthy, matched on (rule, target, rep); index (target, deg_source, rep)"""
    sub = D[(D['mode'] == mode) & (D.rule == rule)]
    c = sub[sub.kind == 'clean'].drop_duplicates(['target', 'rep']).set_index(['target', 'rep'])[met]
    b = sub[sub.kind == 'bad'].set_index(['target', 'deg_source', 'rep'])[met]
    return (b - c.reindex(b.index.droplevel('deg_source')).values).dropna()


def panel_delta(fig, gs_row, D, rng, vals):
    """(d) change with the corrupted teacher kept vs all teachers healthy; one axes per metric; groups = corruption; boxes = rule"""
    axes = []
    for h, (met, ylab) in enumerate(METS):
        ax = fig.add_subplot(gs_row[0, h]); axes.append(ax)
        ax.axhline(0, color=INK2, lw=0.7, zorder=1)
        for i, (mode, _) in enumerate(MODES[:2]):
            dv = {}
            for g, rule in enumerate(['plain', 'loso']):
                col = RULE[rule][1]
                d = deltas(D, mode, rule, met); dv[rule] = d; v = d.values
                x0 = i + (g - 0.5) * 0.36
                bp = ax.boxplot(v, positions=[x0], widths=0.28, patch_artist=True, showfliers=False,
                                medianprops=dict(color='#222222', lw=1.1), whiskerprops=dict(color='#777777', lw=0.6),
                                capprops=dict(color='#777777', lw=0.6), boxprops=dict(edgecolor=col, lw=1.0))
                b = bp['boxes'][0]; b.set_facecolor(col); b.set_alpha(0.75)
                ax.scatter(x0 + rng.uniform(-0.07, 0.07, len(v)), v, s=3, color='#444444', alpha=0.55, lw=0, zorder=3)
                vals.append(dict(panel='d', targets='paired', mode=mode, metric=met, rule=rule, mean=float(v.mean()), median=float(np.median(v)),
                                 n=len(v), n_decrease=int((v < 0).sum()),
                                 **{f'mean_rep{r}': float(d.xs(r, level='rep').mean()) for r in sorted(d.index.get_level_values('rep').unique())}))
            dd = (dv['loso'] - dv['plain'].reindex(dv['loso'].index)).dropna()
            vals.append(dict(panel='d', targets='paired', mode=mode, metric=met, contrast='delta LOSO - delta uniform', mean=float(dd.mean()),
                             n_better=int((dd > 0).sum()), n=len(dd), p_wilcoxon=float(wilcoxon(dd).pvalue)))
        ax.set_xticks([0, 1]); ax.set_xticklabels(['shuffled\npairs', 'all classes\nswapped']); ax.set_xlim(-0.55, 1.55)
        ax.set_ylabel(f'Δ {ylab}')
    return axes


def main():
    W = pd.read_csv(os.path.join(OUTPATH, 'pi_brief', 'rr_bad_teacher_weights.csv'))
    D0 = pd.read_csv(os.path.join(OUTPATH, 'pi_brief', 'rr_bad_teacher.csv'))
    D0 = D0[D0.rule.isin(['plain', 'loso'])]
    D, DM = D0[D0.target != 'MDD'], D0[D0.target == 'MDD']
    m = pd.read_csv(os.path.join(OUTPATH, 'native_benchmark_08111004', 'metrics_long.csv'))
    k = m[(m.method == 'kdclip_p0') & ~m.is_mdd.astype(bool)].set_index(['target', 'source', 'rep'])['1 - foscttm']
    t = m[(m.method == 'clip_teacher') & (m.kind == 'target') & ~m.is_mdd.astype(bool)].set_index(['target', 'source', 'rep'])['1 - foscttm']
    KT = pd.concat([k.rename('student'), t.rename('teacher')], axis=1, join='inner').reset_index()
    rng = np.random.default_rng(0)
    vals = []
    os.makedirs(OUT, exist_ok=True)

    ## ---------------------------------------------------------------- main: a, c (top), b (paired targets, 2 x 4)
    fig = plt.figure(figsize=(7.6, 10.0))
    ## 2026-12-04 (user): plots widened to the width spanned by the legends (left / right margins, narrower gaps)
    ## 2026-12-04 (user, later): row (d) of deltas (corrupted teacher kept - all healthy) below (b); the (b) legend sits between them
    gs = fig.add_gridspec(6, 4, height_ratios=[1.25, 0.34, 1, 1, 0.08, 1.1], hspace=0.62, wspace=0.5, left=0.075, right=0.99)
    top = gs[0, :].subgridspec(1, 2, width_ratios=[4.0, 1.6], wspace=0.3)
    ax = fig.add_subplot(top[0, 0]); lax = fig.add_subplot(gs[1, :])
    panel_weights(ax, lax, W, rng, vals); label(ax, 'a', x=-0.16)
    ax = fig.add_subplot(top[0, 1]); ax.set_box_aspect(1); panel_kd(ax, KT, vals); label(ax, 'c', x=-0.62)
    box_grid(fig, gs, D, METS, rng, letter='b', row0=2)
    lb = gs[4, :].get_position(fig); legend_b(fig, lb.y1 + 0.012)
    dax = panel_delta(fig, gs[5, :].subgridspec(1, 4, wspace=0.5), D, rng, vals); label(dax[0], 'd', x=-0.45, y=1.05)
    dax[0].text(0.0, 1.05, 'change with the corrupted teacher kept', transform=dax[0].transAxes, fontsize=8.5, ha='left', va='bottom', color=INK,
                fontstyle='italic')
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(OUT, f'supfig_bad_teacher.{ext}'), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    for mode, _ in MODES[:2]:
        for met, _ in METS:
            stats(D, 'paired', mode, met, vals)
            if met != 'pair':
                stats(DM, 'MDD', mode, met, vals)

    ## ---------------------------------------------------------------- MDD twin (same layout as b; no 1-FOSCTTM, MDD is unpaired)
    fig = plt.figure(figsize=(5.9, 4.6))
    gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.62)
    box_grid(fig, gs, DM, METS[1:], rng)
    legend_b(fig, 0.02)
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(OUT, f'supfig_bad_teacher_mdd.{ext}'), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    ## ---------------------------------------------------------------- delta twin: change vs all teachers healthy
    rows = [('paired', D, 'shuf'), ('paired', D, 'ctswap'), ('MDD', DM, 'shuf'), ('MDD', DM, 'ctswap')]
    fig, axes = plt.subplots(len(rows), len(METS), figsize=(7.4, 7.6), squeeze=False)
    fig.subplots_adjust(hspace=0.75, wspace=0.6)
    for r, (tset, dd, mode) in enumerate(rows):
        sub = dd[dd['mode'] == mode]
        c = sub[sub.kind == 'clean'].drop_duplicates(['rule', 'target', 'rep']).set_index(['rule', 'target', 'rep'])
        for h, (met, ylab) in enumerate(METS):
            ax = axes[r, h]
            if tset == 'MDD' and met == 'pair':
                ax.axis('off'); ax.text(0.5, 0.5, 'MDD is unpaired:\nno 1-FOSCTTM', ha='center', va='center', fontsize=8, color=INK2,
                                        transform=ax.transAxes)
                continue
            ax.axhline(0, color=INK2, lw=0.7, zorder=1)
            for g, rule in enumerate(['plain', 'loso']):
                col = RULE[rule][1]
                for q, (kind, _, face, hatch) in enumerate(KIND[1:]):
                    x = sub[(sub.rule == rule) & (sub.kind == kind)].set_index(['rule', 'target', 'rep'])[met]
                    v = (x - c[met].reindex(x.index).values).dropna().values
                    x0 = g + (q - 0.5) * 0.34
                    bp = ax.boxplot(v, positions=[x0], widths=0.26, patch_artist=True, showfliers=False,
                                    medianprops=dict(color='#222222', lw=1.1), whiskerprops=dict(color='#777777', lw=0.6),
                                    capprops=dict(color='#777777', lw=0.6), boxprops=dict(edgecolor=col, lw=1.0))
                    b = bp['boxes'][0]; b.set_facecolor(face or col); b.set_hatch(hatch)
                    if face is None:
                        b.set_alpha(0.75)
                    ax.scatter(x0 + rng.uniform(-0.06, 0.06, len(v)), v, s=3, color='#444444' if face is None else col, alpha=0.55, lw=0, zorder=3)
                    ax.plot([x0 - 0.13, x0 + 0.13], [v.mean()] * 2, color='#c0392b', lw=1.2, zorder=4)
            rule_ticks(ax); ax.set_ylabel(f'Δ {ylab}')
            if h == 0 or (tset == 'MDD' and h == 1):
                ax.text(0.0, 1.06, f'{tset} targets, {dict(MODES)[mode]}', transform=ax.transAxes, fontsize=8.5, ha='left', va='bottom',
                        fontstyle='italic')
    hs = [Patch(facecolor=face or INK2, edgecolor=INK2, hatch=hatch, alpha=0.75 if face is None else 1, label=lab + ' − all healthy')
          for _, lab, face, hatch in KIND[1:]]
    hs += [Line2D([], [], color='#c0392b', lw=1.2, label='mean')]
    hs += [Patch(facecolor='white', edgecolor=RULE[r][1], lw=1.4, label=f'{RULE[r][0]} teacher weights') for r in ['plain', 'loso']]
    fig.legend(handles=hs, ncol=3, frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, 0.05))
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(OUT, f'supfig_bad_teacher_delta.{ext}'), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    V = pd.DataFrame(vals); V.to_csv(os.path.join(OUT, 'supfig_bad_teacher_values.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(V.round(4).to_string(index=False))
    print('written', OUT)


if __name__ == '__main__':
    main()
