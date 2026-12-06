"""
SI figure: number, choice and diversity of teachers (choice of teachers / teacher multiplicity / teacher weighting).
New regime (p0+mmd10+mid, dropout off at inference), paired targets, native protocol, ECLARE with consensus OT (uniform weights for
every k, so k = 1 / 2 / 3 are comparable; the Fig. 2 model adds LOSO weights at k = 3).
  a  metric vs number of teachers k: k = 1 = single-teacher KD-CLIP students (3 sources), k = 2 = ECLARE on each of the 3 teacher pairs,
     k = 3 = ECLARE on all three. Dots = one teacher set of one target (mean over 3 replicates); thin line = target mean; black = mean
     over targets.
  b  coefficient of variation within target: over replicate seeds (SD over replicates / mean, averaged over teacher sets) and over the
     choice of teacher set (SD of the replicate means over teacher sets / mean); dots = targets, bars = mean over targets.
  c  multiplicity vs diversity (teacher multiplicity): one teacher, three seeds of that one source, three different sources; one point per (target,
     replicate) (first two averaged over the 3 sources), n = 12.
No top titles or statistics stamps (figure-style convention); numbers go in the caption (teachers_si_values.csv).
  python plot_teachers.py -> $OUTPATH/student_regime/figures/teachers_si.{pdf,png}, teachers_si_values.csv
  --weights loso  LOSO teacher weights (renormalised over each subset; seeds of one source get equal weights)   -> teachers_si_loso
  --target MDD    unpaired MDD target, 4 teachers (k = 1..4; no 1-FOSCTTM; one target, so dots = teacher sets / replicates; panel c
                  compares 3 seeds of 1 source with 3 different sources, mean over the 4 three-teacher subsets)  -> teachers_si_mdd[_loso]
"""
import os
import sys
import glob
import json
from argparse import ArgumentParser

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from summarize_ensembles import leaves, SR, OUTPATH, ID, P
from plot_native_benchmark import COLORS, MARKERS, DATASETS, save

C = '+otfused+fraw'
SEED_C, SRC_C = '#bdbdbd', '#1b6ca8'
VAR_M = ['pair', 'ilisi']
NAMES = {'pair': '1-FOSCTTM', 'ilisi': 'iLISI', 'nmi': 'NMI', 'ari': 'ARI'}


def per_set(df):
    """one row per (target, teacher set): mean over replicates"""
    return df.groupby(['target', 'source'])[list(NAMES)].mean().reset_index()


def leaves_mdd(dirname):
    rows = []
    for f in glob.glob(os.path.join(dirname, 'MDD', '*', '*', 'metrics_summary.json')):
        parts = f.split(os.sep); d = json.load(open(f))['target']
        rows.append({'target': 'MDD', 'source': parts[-3], 'rep': int(parts[-2]), 'pair': np.nan, 'ilisi': d['ilisis'], 'nmi': d['nmi'], 'ari': d['ari']})
    return pd.DataFrame(rows, columns=['target', 'source', 'rep'] + list(NAMES))


def variability(df, arm):
    rows = []
    for t, g in df.groupby('target'):
        for m in VAR_M:
            sm = g.groupby('source')[m].agg(['mean', 'std'])
            rows.append({'arm': arm, 'target': t, 'metric': m, 'cv_seed': 100 * (sm['std'] / sm['mean']).mean(),
                         'cv_source': 100 * sm['mean'].std() / sm['mean'].mean() if len(sm) > 1 else np.nan})
    return rows


def main():
    global VAR_M
    ap = ArgumentParser(); ap.add_argument('--weights', default='uniform', choices=['uniform', 'loso']); ap.add_argument('--target', default='paired', choices=['paired', 'MDD'])
    opt = ap.parse_args()
    W = C + ('+wloso' if opt.weights == 'loso' else '')
    mdd = opt.target == 'MDD'
    ld = leaves_mdd if mdd else leaves
    tg = ['MDD'] if mdd else DATASETS
    col = (lambda t: '#7f7f7f') if mdd else (lambda t: COLORS[t]); mk = (lambda t: 'o') if mdd else (lambda t: MARKERS[t])
    A_M = ['ilisi', 'nmi', 'ari'] if mdd else list(NAMES)
    VAR_M = ['ilisi', 'ari'] if mdd else ['pair', 'ilisi']
    C_M = ['ilisi', 'ari'] if mdd else ['pair', 'ari']
    kd = ld(os.path.join(SR, f'kdclip_{P}'))
    e2 = ld(os.path.join(SR, f'eclare2_{P}{W}'))
    e3 = ld(os.path.join(SR, f'eclare3_{P}{W}')) if mdd else ld(os.path.join(SR, f'eclare_{P}{W}'))
    e4 = ld(os.path.join(SR, f'eclare_{P}{W}')) if mdd else None
    es = ld(os.path.join(SR, f'eclareseed_{P}{W}'))
    clip = ld(os.path.join(OUTPATH, f'clip_teacher_nat{ID}'))
    for n, d in [('kd', kd), ('e2', e2), ('e3', e3), ('e4', e4), ('es', es), ('clip', clip)]:
        if d is None: continue
        print(n, len(d), d.target.nunique())
    out = []

    fig = plt.figure(figsize=(7.4, 4.9))
    gs = fig.add_gridspec(2, 4, hspace=0.75, wspace=0.55)
    rng = np.random.default_rng(0)

    ## a. metric vs k
    K = {1: per_set(kd), 2: per_set(e2), 3: per_set(e3)}
    if mdd:
        K[4] = per_set(e4)
    for j, m in enumerate(A_M):
        ax = fig.add_subplot(gs[0, j])
        for t in tg:
            ys = []
            for k, d in K.items():
                v = d[d.target == t][m].values
                ax.scatter(k + rng.uniform(-0.09, 0.09, len(v)), v, s=12, c=[col(t)], marker=mk(t), alpha=0.5, linewidths=0, zorder=3)
                ys.append(v.mean())
            if not mdd:
                ax.plot(list(K), ys, color=COLORS[t], linewidth=0.7, alpha=0.6, zorder=2)
        mean = [d.groupby('target')[m].mean().mean() for d in K.values()]
        ax.plot(list(K), mean, color='#202020', linewidth=1.6, marker='_', markersize=10, zorder=4)
        out += [{'panel': 'a', 'metric': m, 'k': k, 'mean_over_targets': v} for k, v in zip(K, mean)]
        ax.set_xticks(list(K)); ax.set_xlim(0.6, max(K) + 0.4); ax.set_xlabel('Number of teachers'); ax.set_ylabel(NAMES[m])
        ax.grid(axis='y', color='#ececec', linewidth=0.5); ax.set_axisbelow(True)
        if j == 0:
            ax.text(-0.42, 1.06, 'A', transform=ax.transAxes, fontweight='bold', fontsize=10)

    ## b. CV over seeds vs over teacher choice
    arms = [('CLIP, 1 source', clip), ('KD-CLIP, 1 teacher', kd), ('ECLARE, 2 teachers', e2), ('ECLARE, 3 seeds of 1 source', es),
            ('ECLARE, 3 teachers', e3)] + ([('ECLARE, 4 teachers', e4)] if mdd else [])
    v = pd.DataFrame(sum([variability(d, a) for a, d in arms], []))
    w = 0.36
    for j, m in enumerate(VAR_M):
        ax = fig.add_subplot(gs[1, j])
        for i, (a, _) in enumerate(arms):
            x = v[(v.arm == a) & (v.metric == m)]
            for off, q, c in [(-w / 2, 'cv_seed', SEED_C), (w / 2, 'cv_source', SRC_C)]:
                if x[q].notna().any():
                    ax.bar(i + off, x[q].mean(), width=w, color=c, edgecolor='white', linewidth=0.5, zorder=2)
                    for _, r in x.iterrows():
                        ax.scatter(i + off + rng.uniform(-0.06, 0.06), r[q], s=9, c=[COLORS.get(r.target, '#7f7f7f')], marker=MARKERS.get(r.target, 'o'),
                                   alpha=0.8, linewidths=0, zorder=3)
                out.append({'panel': 'b', 'metric': m, 'arm': a.replace('\n', ' '), 'quantity': q, 'mean_over_targets': x[q].mean()})
        ax.set_xticks(range(len(arms))); ax.set_xticklabels([a for a, _ in arms], rotation=90, fontsize=6.5)
        ax.set_ylabel(f'CV of {NAMES[m]} (%)'); ax.grid(axis='y', color='#ececec', linewidth=0.5); ax.set_axisbelow(True)
        if j == 0:
            ax.text(-0.42, 1.06, 'B', transform=ax.transAxes, fontweight='bold', fontsize=10)
            ax.legend(handles=[Patch(color=SEED_C, label='CV over seeds'), Patch(color=SRC_C, label='CV over teacher choice')], frameon=False,
                      fontsize=6.5, loc='lower left', bbox_to_anchor=(0.05, 1.0), ncol=2, handlelength=1, columnspacing=1.2, borderaxespad=0.2)

    ## c. multiplicity vs diversity
    unit = lambda d: d.groupby(['target', 'rep'])[list(NAMES)].mean()
    grp = [('1 teacher', unit(kd)), ('3 seeds of 1 source', unit(es)), ('3 sources', unit(e3))]
    jw = 0.08 if mdd else 0.15
    jit = {k: rng.uniform(-jw, jw) for k in grp[2][1].index}
    for j, m in enumerate(C_M):
        ax = fig.add_subplot(gs[1, 2 + j])
        vals = [g[m] for _, g in grp]
        ax.boxplot([x.values for x in vals], positions=range(3), widths=0.6, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor='#e6e6e6', edgecolor='#8c8c8c', linewidth=0.6), medianprops=dict(color='#202020', linewidth=1.2, zorder=5),
                   whiskerprops=dict(color='#8c8c8c', linewidth=0.6), capprops=dict(color='#8c8c8c', linewidth=0.6))
        for i, x in enumerate(vals):
            for k, y in x.items():
                ax.scatter(i + jit.get(k, 0), y, s=12, c=[col(k[0])], marker=mk(k[0]), alpha=0.6, linewidths=0, zorder=4)
            out.append({'panel': 'c', 'metric': m, 'arm': grp[i][0].replace('\n', ' '), 'mean_over_units': x.mean(), 'n_units': len(x)})
        d1 = (vals[1] - vals[0]).dropna(); d2 = (vals[2] - vals[1]).dropna()
        out += [{'panel': 'c', 'metric': m, 'arm': 'seeds - 1 teacher', 'mean_over_units': d1.mean(), 'wins': f'{(d1 > 0).sum()}/{len(d1)}'},
                {'panel': 'c', 'metric': m, 'arm': 'sources - seeds', 'mean_over_units': d2.mean(), 'wins': f'{(d2 > 0).sum()}/{len(d2)}'}]
        ax.set_xticks(range(3)); ax.set_xticklabels([a for a, _ in grp], rotation=90, fontsize=6.5)
        ax.set_ylabel(NAMES[m]); ax.grid(axis='y', color='#ececec', linewidth=0.5); ax.set_axisbelow(True)
        if j == 0:
            ax.text(-0.42, 1.06, 'C', transform=ax.transAxes, fontweight='bold', fontsize=10)

    if mdd:
        handles = [Line2D([], [], marker='o', color='#7f7f7f', linestyle='', markersize=5, label='teacher set (A) / replicate (C)'),
                   Line2D([], [], color='#202020', linewidth=1.6, label='mean')]
    else:
        handles = [Line2D([], [], marker=MARKERS[t], color=COLORS[t], linestyle='', markersize=5, label=t) for t in DATASETS]
        handles.append(Line2D([], [], color='#202020', linewidth=1.6, label='mean over targets'))
    fig.legend(handles=handles, title='Target: MDD (unpaired)' if mdd else 'Target dataset', loc='lower center', ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 0.94),
               fontsize=7, title_fontsize=7)
    od = os.path.join(SR, 'figures')
    tag = 'teachers_si' + ('_mdd' if mdd else '') + ('_loso' if opt.weights == 'loso' else '')
    save(fig, os.path.join(od, tag))
    o = pd.DataFrame(out); o.to_csv(os.path.join(od, f'{tag}_values.csv'), index=False)
    print(o.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
