"""
Fig. 3b regenerated : MDD-DN (Brain.GMT) enrichment of the target genes prioritized by sc-compReg in each sex x
cell type (published run, arm P0), Enrichr (gseapy) with the genes expressed in that group (genes tested by pyDESeq2, relabelled) as
background. Dots: adjusted p < 0.05, colour = -log10 adjusted p, size = overlapping genes; hatched = not significant after Bonferroni over
the 14 groups (as published).
  python fig3b_panel.py -> $OUTPATH/downstream/mdd_enrichment/{fig3b_expressed_bg.csv, fig3b_expressed_bg.{png,pdf}}
  python fig3b_panel.py --arm H4B0pub -> same files with suffix _H4B0pub (2026-12-01: rebase comparison; default = published P0)
"""
import argparse
import os
import sys
import warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import setup_env
from mdd_enrichment import arm_groups, relabelled_deseq2, enrichr, MDD_DN, N_GROUPS
from mdd_data import SEXES, CELLTYPES
from eclare.post_hoc_utils import get_brain_gmt

AX_H = 0.95   # axes height in inches (2026-12-03: was 1.45)
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})


## 2026-12-04 canvas note (fig3d-c15, applied to 3b and 3d alike): larger markers (area 14 + 2.4 x overlap before) and denser hatching
## ('/////' before), so the hatch of non-Bonferroni-significant dots is visible.
## 2026-12-05 (PI meeting): tests that are not significant are shown as light grey dots (sized by overlap, as the others) instead of empty cells, and a key explains the
## solid / hatched / tiny-dot encoding (dotplot_keys.py, shared with Fig. 3D, the SI module scores and GREAT).
from dotplot_keys import HATCH, ns_dot, sig_legend


def osize(n):
    """Marker area (pt^2) for the number of overlapping genes."""
    return 20 + 4.0 * n


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', default='P0', help='sc-compReg arm (P0 = published outputs; e.g. H4B0pub = rebase arm)')
    arm = p.parse_args().arm
    sfx = '' if arm == 'P0' else f'_{arm}'
    _, outpath, _ = setup_env()
    out = os.path.join(outpath, 'downstream', 'mdd_enrichment')
    gmt, _ = get_brain_gmt()
    de = relabelled_deseq2(outpath)
    rows = []
    for group, kept, _ in arm_groups(outpath, arm):
        bg = de[group].index[de[group]['padj'].notna()]
        r = enrichr(kept, gmt, background=bg); m = r[r['Term'] == MDD_DN]
        ov = int(str(m['Overlap'].iloc[0]).split('/')[0]) if len(m) else 0
        padj = float(m['Adjusted P-value'].iloc[0]) if len(m) else np.nan
        sex, ct = group.split('_', 1)
        rows.append(dict(sex=sex, celltype=ct, n_prioritized=len(kept), n_background=len(bg), overlap=ov, padj=padj,
                         bonferroni=min(1.0, padj * N_GROUPS)))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, f'fig3b_expressed_bg{sfx}.csv'), index=False)
    print(df.round(4).to_string(index=False))
    cts = [c for c in CELLTYPES if c in set(df.celltype)]; sexes = [s for s in SEXES if s in set(df.sex)]
    ## compact layout : no title (background and hatching rule go to the caption). 2026-12-03 (canvas note "less tall"):
    ## axes 0.33 in per cell type x AX_H in (same axes width and x limits as Fig. 3d, so the cell-type ticks line up), size legend and
    ## colour bar side by side on the right
    W, H, R = 0.33 * len(cts), AX_H, 2.35
    fig = plt.figure(figsize=(W + R, H))
    ax = fig.add_axes([0.0, 0.0, W / (W + R), 1.0])
    sig = df[df.padj < 0.05]
    v = -np.log10(sig.padj.clip(lower=1e-10)); vmax = max(4, float(v.max()))
    for _, r in df[~(df.padj < 0.05)].iterrows():
        ns_dot(ax, cts.index(r.celltype), sexes.index(r.sex), osize(r.overlap))
    for _, r in sig.iterrows():
        x, y = cts.index(r.celltype), sexes.index(r.sex)
        s = osize(r.overlap)
        sc_ = ax.scatter(x, y, s=s, c=[-np.log10(max(r.padj, 1e-10))], cmap='viridis_r', vmin=1.3, vmax=vmax, edgecolors='#202020', linewidths=0.5, zorder=3)
        if r.bonferroni >= 0.05:
            ax.scatter(x, y, s=s, facecolors='none', edgecolors='white', hatch=HATCH, linewidths=0, zorder=4)
    ax.set_xticks(range(len(cts))); ax.set_xticklabels(cts, fontsize=7)
    ax.set_yticks(range(len(sexes))); ax.set_yticklabels(sexes, fontsize=7); ax.tick_params(length=2, pad=1.5)
    ax.set_xlim(-0.6, len(cts) - 0.4); ax.set_ylim(-0.6, len(sexes) - 0.4); ax.grid(color='#ececec', linewidth=0.5); ax.set_axisbelow(True)
    for n in [5, 15, 25]:
        ax.scatter([], [], s=osize(n), c='#bbbbbb', edgecolors='#202020', linewidths=0.5, label=str(n))
    ax.legend(fontsize=5.5, frameon=False, loc='center left', bbox_to_anchor=(1.02, 0.5), title='overlap', title_fontsize=6,
              labelspacing=0.55, handletextpad=0.3, borderaxespad=0.0)
    cax = fig.add_axes([(W + 0.55) / (W + R), 0.08, 0.06 / (W + R), 0.84])
    cb = fig.colorbar(sc_, cax=cax); cb.set_label('-log10 adj. p', fontsize=6); cb.ax.tick_params(labelsize=5.5, length=2, pad=1)
    sig_legend(fig, f'Bonferroni\np < 0.05 ({N_GROUPS} groups)', 'adj. p < 0.05,\nnot Bonferroni', 'n.s.', loc='center left',
               bbox_to_anchor=((W + 1.05) / (W + R), 0.5), labelspacing=0.9)
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(out, f'fig3b_expressed_bg{sfx}.{ext}'), dpi=300, bbox_inches='tight')


if __name__ == '__main__':
    main()
