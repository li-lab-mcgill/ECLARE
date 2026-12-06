"""
Draft Fig. 3d / SI module panels from the per-run module tests of fig3bcd_runs_eval.py : complete gene sets, Welch test with
SEACells as units, on the SEACells of one run (default: seed-0 Fig. 3 student with exact-sex male groups, 'H4B0pub@x'), BH within gene set
over a family of groups (the groups pooled in Fig. 3c for a consensus set, or all 14). Same display as fig3d_panel.py.
  python fig3d_from_runs.py --run H4B0pub@x --family consh4c [--si] [--terms ...]
  -> $OUTPATH/downstream/mdd_modules/fig3d_runs_<run>_<family>{_si}.{png,pdf,csv}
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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
from fig3d_panel import UP, DOWN
from mdd_data import SEXES, CELLTYPES

OUTPATH = os.environ['OUTPATH']
MAIN = ['ASTON_MAJOR_DEPRESSIVE_DISORDER_DN', 'DESCARTES_MAIN_FETAL_OLIGODENDROCYTES']   # 2026-12-03 (user): was ZHONG_PFC_C4_PTGDS_POS_OPC
AX_W, AX_H = 0.33 * 7, 0.95   # inches per axes, as Fig. 3b (fig3b_panel.py)


## 2026-12-04 canvas note (fig3d-c15): no grey crosses for p >= 0.05 (as Fig. 3b), larger markers, denser hatching (same hatch as 3b).
## --old_style restores the 2026-12-03 render (crosses, area 8 + 12|t|, hatch '/////').
STYLE = dict(crosses=False, s0=14, s1=20, hatch='//////////', ns=True)
## 2026-12-05 (PI meeting; user): tests with p >= 0.05 are drawn as light grey dots on the same |t| size scale instead of empty cells,
## with a key for solid / hatched / n.s. (dotplot_keys.py, shared with Fig. 3B and GREAT).
from dotplot_keys import ns_dot, sig_legend


def tsize(t):
    """Marker area (pt^2) for |t| (same scale in the main and SI panels)."""
    return STYLE['s0'] + STYLE['s1'] * abs(t)


def draw_t(ax, e, label, cts, sexes, xlabels):
    for y, s in enumerate(sexes):
        for x, c in enumerate(cts):
            g = f'{s}_{c}'
            if g in e.index and e.loc[g, 'p'] < 0.05:
                r = e.loc[g]
                ax.scatter(x, y, s=tsize(r.t), color=UP if r.t > 0 else DOWN, edgecolors='#202020', linewidths=0.5, zorder=3)
                if r.p_adj >= 0.05:
                    ax.scatter(x, y, s=tsize(r.t), facecolors='none', edgecolors='white', hatch=STYLE['hatch'], linewidths=0, zorder=4)
            elif g in e.index and STYLE['crosses']:
                ax.scatter(x, y, s=18, marker='+', color='#9a9a9a', linewidths=0.8, zorder=2)
            elif g in e.index and STYLE['ns']:
                ns_dot(ax, x, y, tsize(e.loc[g, 't']))
    ax.set_xticks(range(len(cts))); ax.set_xticklabels(cts if xlabels else [], fontsize=7)
    ax.set_yticks(range(len(sexes))); ax.set_yticklabels(sexes, fontsize=7); ax.tick_params(length=2, pad=1.5)
    ax.set_xlim(-0.6, len(cts) - 0.4); ax.set_ylim(-0.6, len(sexes) - 0.4)
    ax.grid(color='#ececec', linewidth=0.5); ax.set_axisbelow(True)
    ax.text(0.0, 1.05, label, transform=ax.transAxes, fontsize=6.5, ha='left', va='bottom')


SI8 = ['ASTON_MAJOR_DEPRESSIVE_DISORDER_DN', 'FAN_EMBRYONIC_CTX_OLIG', 'LEIN_OLIGODENDROCYTE_MARKERS', 'ZHONG_PFC_C4_PTGDS_POS_OPC',
       'DESCARTES_FETAL_CEREBRUM_OLIGODENDROCYTES', 'DESCARTES_MAIN_FETAL_OLIGODENDROCYTES', 'Oligodendrocyte_Mature_Darmanis_PNAS_2015', 'LU_AGING_BRAIN_UP']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='H4B0pub@x')
    ap.add_argument('--family', default='consh4c', help="consensus set whose Fig. 3c groups form the family, or 'all'")
    ap.add_argument('--si', action='store_true'); ap.add_argument('--terms', nargs='+', default=None)
    ap.add_argument('--old_style', action='store_true', help='2026-12-03 style: grey crosses for p >= 0.05, smaller markers')
    a = ap.parse_args()
    if a.old_style:
        STYLE.update(crosses=True, s0=8, s1=12, hatch='/////', ns=False)
    from statsmodels.stats.multitest import multipletests
    R = os.path.join(OUTPATH, 'downstream', 'mdd_enrichment', 'runs_eval')
    m = pd.read_csv(os.path.join(R, 'modules_long.csv')); m = m[m.run == a.run].copy()
    if a.family == 'all':
        fam = [f'{s}_{c}' for s in SEXES for c in CELLTYPES]
    else:
        c = pd.read_csv(os.path.join(R, 'c_consensus_sweep.csv')); c['variant'] = c.variant.astype(str)
        v = a.family.replace('consh4', '') or 'h4'
        fam = c[(c.variant == v) & (c.k == 8)].groups.iloc[0].split(';')
    terms = a.terms or (SI8 if a.si else MAIN)
    d = m[m.group.isin(fam) & m.term.isin(terms)].copy()
    d['p_adj'] = np.nan
    for t, idx in d.groupby('term').groups.items():
        d.loc[idx, 'p_adj'] = multipletests(d.loc[idx, 'p'], method='fdr_bh')[1]
    d['t_published'], d['p_published'] = d['t'], d['p']
    tsfx = '' if a.terms is None or (not a.si and list(a.terms) == MAIN) else '_' + '-'.join(t.split('_')[0] for t in terms)
    tag = f"fig3d_runs_{a.run.replace('@', '_')}_{a.family}" + ('_si' if a.si else '') + tsfx
    out = os.path.join(OUTPATH, 'downstream', 'mdd_modules')
    d.to_csv(os.path.join(out, tag + '.csv'), index=False)
    cts, sexes = list(CELLTYPES), list(SEXES)
    ## layout (2026-12-03 canvas note): each axes AX_W x AX_H in, as Fig. 3b (same width and x limits, so the cell-type ticks line up);
    ## marker area proportional to |t|; colour legend (direction) and size legend (|t|) stacked vertically on the right
    ncol = 2 if a.si else 1
    nrow = (len(terms) + ncol - 1) // ncol
    W, H, GAPY, GAPX, R, TOP = AX_W, AX_H, 0.42, 0.75, (1.0 if a.old_style else 1.95), 0.2
    FW = ncol * W + (ncol - 1) * GAPX + R; FH = TOP + nrow * H + (nrow - 1) * GAPY
    fig = plt.figure(figsize=(FW, FH))
    for i, t in enumerate(terms):
        r, c = divmod(i, ncol)
        ax = fig.add_axes([c * (W + GAPX) / FW, (FH - TOP - H - r * (H + GAPY)) / FH, W / FW, H / FH])
        e = d[d.term == t].set_index('group')
        draw_t(ax, e, t, cts, sexes, xlabels=(r == nrow - 1) or (i + ncol >= len(terms)))
    lx = (ncol * W + (ncol - 1) * GAPX + 0.12) / FW
    h1 = [Line2D([], [], marker='o', ls='', color=UP, markeredgecolor='#202020', markeredgewidth=0.5, markersize=6, label='higher in cases'),
          Line2D([], [], marker='o', ls='', color=DOWN, markeredgecolor='#202020', markeredgewidth=0.5, markersize=6, label='lower in cases')]
    l1 = fig.legend(handles=h1, frameon=False, fontsize=5.5, loc='lower left', bbox_to_anchor=(lx, 0.5 + 0.02 * (8 / FH)), handletextpad=0.3,
                    labelspacing=0.5, borderaxespad=0.0)
    h2 = [Line2D([], [], marker='o', ls='', color='#bbbbbb', markeredgecolor='#202020', markeredgewidth=0.5, markersize=float(np.sqrt(tsize(v))),
                 label=str(v)) for v in (2, 4, 8)]
    fig.legend(handles=h2, frameon=False, fontsize=5.5, loc='upper left', bbox_to_anchor=(lx, 0.5 - 0.02 * (8 / FH)), title='|t|', title_fontsize=6,
               handletextpad=0.3 if a.old_style else 0.8, labelspacing=0.7 if a.old_style else 1.0, borderaxespad=0.0)
    if STYLE['ns']:
        sig_legend(fig, 'BH q < 0.05', 'p < 0.05,\nq \u2265 0.05', 'n.s. (p \u2265 0.05)', loc='center left',
                   bbox_to_anchor=(lx + 0.95 / FW, 0.5), labelspacing=0.9)
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(out, f'{tag}.{ext}'), dpi=300, bbox_inches='tight', facecolor='white')
    print('family', fam)
    print(d[['group', 'term', 't', 'p', 'p_adj']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
