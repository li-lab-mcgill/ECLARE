"""
Supplementary figure for composition mismatch (composition mismatch, 2026-12-03): a cell type missing from the teachers' paired data, from the target, or from
one target modality. Microglia and other immune nuclei (2.7-10% of nuclei) are the withheld type. No titles or statistics stamps (the
numbers go to the caption and to the CSV written next to the figure).
  (a) CLIP teachers (zero-shot on the target's 5,000 held-out evaluation nuclei): one teacher trained with vs without microglia, and the
      average of the three teachers' RNA-ATAC cosine similarity matrices (the consensus-OT input) with none / one / all three teachers
      trained without microglia.
  (b) ECLARE students with consensus OT (the paper's setting, uniform-weight average of the teachers' similarities): full training data;
      one of three teachers without microglia; no teacher has seen microglia (target-only type); target training nuclei without microglia
      in both modalities (source-only type); target ATAC training nuclei without microglia, RNA unchanged (type in one modality only).
  Rows = scenario; columns = 1-FOSCTTM and cross-modal same-type nearest neighbour; vermillion = microglia / immune nuclei, blue = the
  other cell types (shared_* metrics of celltype_withheld.py: microglia removed from both modalities of the evaluation nuclei). Small
  dots = runs (target x replicate, x source teacher or x which teacher lacks microglia where applicable), tick = mean over targets of the
  per-target means (as summary.md). Dotted lines = the reference row of each block.
  (c) MDD (separate RNA and ATAC nuclei, no missing type): per-cell-type cross-modal nearest-neighbour agreement (mean of RNA->ATAC and
      ATAC->RNA) of the Fig. 2 ECLARE model (LOSO-weighted consensus OT) vs the difference in the type's share of ATAC and RNA nuclei;
      grey open circles = CLIP teachers (zero-shot, mean of 4 teachers x 3 replicates).
Inputs: $OUTPATH/student_regime/celltype_withheld/long.csv (celltype_withheld.py), $OUTPATH/student_regime/mdd_celltype_nn_long.csv,
MDD cell-type labels from io_utils.native_splits.
  python supfig_celltype_withheld.py -> $OUTPATH/student_regime/figures/supfig_celltype_withheld.{png,pdf}, supfig_celltype_withheld_values.csv
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from io_utils import native_splits, OUTPATH

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SR = os.path.join(OUTPATH, 'student_regime')
OUT = os.path.join(SR, 'figures')
INK, INK2 = '#0b0b0b', '#52514e'
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'pdf.fonttype': 42,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8})
## Okabe-Ito vermillion / blue (validated: CVD dE 21.9, normal 31.2)
GROUP = {'mic': ('Microglia / immune nuclei', '#D55E00', '#8f3f00'), 'shared': ('Other cell types', '#0072B2', '#004a75')}
TEACHERS = [('Single teacher', 'CLIP teacher'),
            ('Single teacher,\nwithout microglia', 'CLIP teacher without microglia'),
            ('Average of 3 teachers', 'Average of the 3 teachers (matrix level)'),
            ('Average, 1 of 3\nwithout microglia', 'Average, one teacher without microglia (matrix level)'),
            ('Average, 3 of 3\nwithout microglia', 'Average of 3 teachers without microglia (matrix level)')]
STUDENTS = [('Full training data', 'ECLARE consensus OT (new regime)'),
            ('1 of 3 teachers\nwithout microglia', 'ECLARE consensus OT, one teacher without microglia'),
            ('No teacher has seen\nmicroglia (target-only)', 'ECLARE consensus OT, no teacher has seen microglia'),
            ('Target without\nmicroglia (source-only)', 'ECLARE consensus OT, target training without microglia (source-only type)'),
            ('Target ATAC without\nmicroglia (one modality)', 'ECLARE consensus OT, ATAC training without microglia')]
## reference row per block (row index -> rows it serves)
REF_A = {0: [0, 1], 2: [2, 3, 4]}
REF_B = {0: [0, 1, 2, 3, 4]}
METRICS = [('foscttm', '1-FOSCTTM', (0.6, 1.0), [0.6, 0.7, 0.8, 0.9, 1.0], ['0.6', '0.7', '0.8', '0.9', '1']),
           ('nn_ct', 'Same-type nearest neighbour', (0.0, 1.0), [0, 0.25, 0.5, 0.75, 1], ['0', '0.25', '0.5', '0.75', '1'])]
ALL_METRICS = ['mic_foscttm', 'mic_nn_ct', 'mic_recall', 'other_foscttm', 'other_nn_ct', 'shared_foscttm', 'shared_nn_ct']
MDD_ARM, MDD_REF = 'ECLARE new, consensus OT + LOSO', 'CLIP teacher (zero-shot)'
## MDD label offsets (points) for the per-type text labels of panel c
MDD_LAB = {'Ast': (-4, 5, 'right'), 'OPC': (3, 6, 'left'), 'Mic': (4, -9, 'left'), 'InN': (-5, -9, 'right'), 'ExN': (0, 6, 'center'),
           'Oli': (0, 6, 'center'), 'End': (5, 0, 'left')}


def two_level_mean(x, col):
    """mean over targets of the per-target means (summary.md convention)"""
    return float(x.groupby('target')[col].mean().mean())


def label(ax, s, x, y=1.02):
    ax.text(x, y, s.upper(), transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')  # 2026-12-04: uppercase panel letters (Cell Press)


def panel_rows(axes, d, arms, refs, rng, rows, pname):
    for j, (m, xlabel, xlim, xt, xtl) in enumerate(METRICS):
        ax = axes[j]
        ny = len(arms)
        means = {}
        for i, (lab, arm) in enumerate(arms):
            x = d[d.arm == arm]
            assert len(x), arm
            y0 = ny - 1 - i
            for g, off in [('mic', 0.17), ('shared', -0.17)]:
                col = f'{g}_{m}'
                c, cd = GROUP[g][1], GROUP[g][2]
                ax.scatter(x[col], y0 + off + rng.uniform(-0.07, 0.07, len(x)), s=7, color=c, alpha=0.45, linewidths=0, zorder=2,
                           rasterized=True)
                mu = two_level_mean(x, col)
                means[(i, g)] = mu
                ax.plot([mu], [y0 + off], marker='|', markersize=11, markeredgewidth=2.2, color=cd, zorder=4)
        for r, served in refs.items():
            for g, off in [('mic', 0.17), ('shared', -0.17)]:
                ys = [ny - 1 - k for k in served]
                ax.plot([means[(r, g)]] * 2, [min(ys) - 0.42, max(ys) + 0.42], color=GROUP[g][1], linestyle=(0, (1, 1.5)), linewidth=0.8,
                        zorder=1)
        if len(refs) > 1:
            for r in list(refs)[1:]:
                ax.axhline(ny - 1 - r + 0.5, color='#c8c8c8', linewidth=0.6, zorder=0)
        ax.set_ylim(-0.6, ny - 0.4)
        ax.set_xlim(*xlim); ax.set_xticks(xt); ax.set_xticklabels(xtl)
        ax.set_yticks(range(ny))
        ax.set_yticklabels([lab for lab, _ in arms][::-1] if j == 0 else [])
        ax.tick_params(axis='y', length=0)
        ax.set_xlabel(xlabel)
        ax.grid(axis='x', color='#ececec', linewidth=0.5); ax.set_axisbelow(True)
        ax.spines['left'].set_visible(False)
        for i, (lab, arm) in enumerate(arms):
            x = d[d.arm == arm]
            for g in ['mic', 'shared']:
                rows.append({'panel': pname, 'row': lab.replace('\n', ' '), 'data_arm': arm, 'group': GROUP[g][0], 'metric': xlabel,
                             'column': f'{g}_{m}', 'mean': means[(i, g)], 'mean_rep0_only': two_level_mean(x[x.rep == 0], f'{g}_{m}'),
                             'n_points': len(x), 'n_targets': x.target.nunique(), 'replicates': ','.join(map(str, sorted(x.rep.unique())))})


def main():
    d = pd.read_csv(os.path.join(SR, 'celltype_withheld', 'long.csv'))
    rng = np.random.default_rng(0)
    rows = []

    fig = plt.figure(figsize=(7.0, 5.0))
    L, W, G = 0.215, 0.2, 0.05          # left edge, width, gap of the two metric columns of a / b
    axA = [fig.add_axes([L, 0.585, W, 0.335]), fig.add_axes([L + W + G, 0.585, W, 0.335])]
    axB = [fig.add_axes([L, 0.105, W, 0.335]), fig.add_axes([L + W + G, 0.105, W, 0.335])]
    axC = fig.add_axes([0.785, 0.105, 0.2, 0.715])   # 2026-12-04 (user): top margin cleared for the two-item legend

    panel_rows(axA, d, TEACHERS, REF_A, rng, rows, 'a')
    panel_rows(axB, d, STUDENTS, REF_B, rng, rows, 'b')
    label(axA[0], 'a', -0.98)
    label(axB[0], 'b', -0.98)
    ## extra (unplotted) metrics of the plotted arms, for the caption
    for pname, arms in [('a', TEACHERS), ('b', STUDENTS)]:
        for lab, arm in arms:
            x = d[d.arm == arm]
            for col in ['mic_recall', 'other_foscttm', 'other_nn_ct']:
                rows.append({'panel': pname + ' (not plotted)', 'row': lab.replace('\n', ' '), 'data_arm': arm, 'group': '', 'metric': col,
                             'column': col, 'mean': two_level_mean(x, col), 'mean_rep0_only': two_level_mean(x[x.rep == 0], col),
                             'n_points': len(x), 'n_targets': x.target.nunique(), 'replicates': ','.join(map(str, sorted(x.rep.unique())))})

    handles = [Line2D([], [], marker='o', linestyle='', color=GROUP['mic'][1], markersize=6, label=GROUP['mic'][0]),
               Line2D([], [], marker='o', linestyle='', color=GROUP['shared'][1], markersize=6, label=GROUP['shared'][0]),
               Line2D([], [], marker='o', linestyle='', color='#9a9a9a', alpha=0.6, markersize=3.5, label='run'),
               Line2D([], [], marker='|', linestyle='', color='#303030', markersize=10, markeredgewidth=2, label='mean')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.0, 1.0), ncol=4, frameon=False, fontsize=8, handletextpad=0.3,
               columnspacing=1.4, borderaxespad=0.3)

    ## (c) MDD: proportion difference vs per-type agreement
    _, _, meta = native_splits('MDD', 0)
    prop = pd.DataFrame({m: meta[m]['cell_type'].astype(str).value_counts(normalize=True) * 100 for m in ['rna', 'atac']})
    prop['diff'] = prop['atac'] - prop['rna']
    nn = pd.read_csv(os.path.join(SR, 'mdd_celltype_nn_long.csv'))
    nn['agree'] = 0.5 * (nn.rna_to_atac + nn.atac_to_rna)
    e = nn[nn.arm == MDD_ARM]; t = nn[nn.arm == MDD_REF]
    assert e.rep.nunique() == 3 and len(e) == 21, len(e)
    em = e.groupby('type').agree.mean(); tm = t.groupby('type').agree.mean()
    ax = axC
    ax.axvline(0, color='#c8c8c8', linewidth=0.6, zorder=0)
    ax.scatter(prop.loc[tm.index, 'diff'], tm, s=26, facecolors='none', edgecolors='#9a9a9a', linewidths=0.9, zorder=2, rasterized=True)
    col = {k: (GROUP['mic'][1] if k == 'Mic' else GROUP['shared'][1]) for k in em.index}
    for k in em.index:
        xr = prop.loc[k, 'diff']
        ax.scatter(np.full((e.type == k).sum(), xr), e.loc[e.type == k, 'agree'], s=7, color=col[k], alpha=0.45, linewidths=0, zorder=3,
                   rasterized=True)
        ax.scatter([xr], [em[k]], s=30, color=col[k], edgecolors='white', linewidths=0.6, zorder=4, rasterized=True)
        dx, dy, ha = MDD_LAB[k]
        ax.annotate(k, (xr, em[k]), xytext=(dx, dy), textcoords='offset points', ha=ha, va='center', fontsize=8, color=INK)
    ax.set_xlim(-18, 26); ax.set_ylim(0.4, 1.0); ax.set_xticks([-10, 0, 10, 20])
    ax.set_xlabel('ATAC \u2212 RNA share of\nnuclei (percentage points)')
    ax.set_ylabel('Same-type nearest neighbour')
    ax.grid(color='#ececec', linewidth=0.5); ax.set_axisbelow(True)
    label(ax, 'c', -0.42, y=(0.92 + 0.02 * 0.335 - 0.105) / 0.715)   # aligned with a
    ax.legend(handles=[Line2D([], [], marker='o', linestyle='', color=GROUP['shared'][1], markersize=5, label='ECLARE'),
                       Line2D([], [], marker='o', linestyle='', markerfacecolor='none', markeredgecolor='#9a9a9a', markersize=5,
                              label='CLIP teachers')],
              loc='lower left', bbox_to_anchor=(-0.04, 1.0), ncol=1, frameon=False, fontsize=8, handletextpad=0.3, borderaxespad=0.2)
    for k in em.index:
        rows.append({'panel': 'c', 'row': k, 'data_arm': MDD_ARM, 'group': 'MDD', 'metric': 'per-type NN agreement', 'column': 'agree',
                     'mean': em[k], 'mean_rep0_only': float(e[(e.type == k) & (e.rep == 0)].agree.mean()), 'n_points': int((e.type == k).sum()),
                     'n_targets': 1, 'replicates': '0,1,2', 'rna_pct': prop.loc[k, 'rna'], 'atac_pct': prop.loc[k, 'atac'],
                     'atac_minus_rna_pp': prop.loc[k, 'diff'], 'teacher_mean': tm[k]})
    rows.append({'panel': 'c', 'row': 'macro (mean over 7 types)', 'data_arm': MDD_ARM, 'group': 'MDD', 'metric': 'per-type NN agreement',
                 'column': 'agree', 'mean': float(em.mean()), 'n_targets': 1, 'replicates': '0,1,2', 'teacher_mean': float(tm.mean())})

    os.makedirs(OUT, exist_ok=True)
    base = os.path.join(OUT, 'supfig_celltype_withheld')
    fig.savefig(base + '.png', dpi=300)
    fig.savefig(base + '.pdf', dpi=300)
    v = pd.DataFrame(rows)
    v.to_csv(base + '_values.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_colwidth', 45):
        print(v.drop(columns=['data_arm']).round(3).to_string())
    print('n RNA / ATAC MDD nuclei:', len(meta['rna']), len(meta['atac']))
    print('wrote', base + '.{png,pdf}', base + '_values.csv')


if __name__ == '__main__':
    main()
