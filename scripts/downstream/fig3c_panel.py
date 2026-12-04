"""
Fig. 3c regenerated (2026-11-20), consistent with the new Fig. 3b (fig3b_panel.py; expressed-gene background): two-step enrichment as
published (mdd_enrichment.py docstring). Step 1: the groups (sex x cell type) whose sc-compReg target genes are enriched for MDD-DN
(adjusted p < 0.05, expressed-gene background). Step 2: the MDD-DN genes among those target genes, pooled over the eligible groups, are
submitted to Enrichr (Brain.GMT) with the genes expressed in any eligible group as background. Layout as published: top terms by FDR,
x = -log10 FDR with a broken axis for MDD-DN, dot size = % of the term's genes in the pooled set, colour = combined score.
Also reported: the published-rule variant (default background in both steps) for comparison.
  python fig3c_panel.py -> $OUTPATH/downstream/mdd_enrichment/{fig3c_expressed_bg.{png,pdf}, fig3c_expressed_bg_terms.csv,
                                                                fig3c_default_bg_terms.csv}
  python fig3c_panel.py --arm H4B0pub -> same files with suffix _H4B0pub (2026-12-01: rebase comparison; default = published P0)
"""
import argparse
import os
import sys
import warnings
import textwrap
MAXLEN = 44   # longest term label shown in full (characters)
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import setup_env
from mdd_enrichment import arm_groups, relabelled_deseq2, enrichr, MDD_DN
from eclare.post_hoc_utils import get_brain_gmt

plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42})
N_TERMS = 15


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', default='P0', help='sc-compReg arm (P0 = published outputs; e.g. H4B0pub = rebase arm)')
    arm = p.parse_args().arm
    sfx = '' if arm == 'P0' else f'_{arm}'
    _, outpath, _ = setup_env()
    out = os.path.join(outpath, 'downstream', 'mdd_enrichment')
    gmt, _ = get_brain_gmt()
    mdd = set(gmt[MDD_DN])
    de = relabelled_deseq2(outpath)
    groups = {g: (kept, set(de[g].index[de[g]['padj'].notna()])) for g, kept, _ in arm_groups(outpath, arm)}
    res = {}
    for name in ['expressed_bg', 'default_bg']:
        elig, pooled, universe = [], set(), set()
        for g, (kept, expr) in groups.items():
            r = enrichr(kept, gmt, background=expr if name == 'expressed_bg' else None); m = r[r['Term'] == MDD_DN]
            if len(m) and float(m['Adjusted P-value'].iloc[0]) < 0.05:
                elig.append(g); pooled |= (kept & mdd); universe |= expr
        r = enrichr(sorted(pooled), gmt, background=sorted(universe) if name == 'expressed_bg' else None)
        r = r.sort_values('Adjusted P-value').reset_index(drop=True)
        r['n_overlap'] = r['Overlap'].str.split('/').str[0].astype(int); r['term_size'] = r['Overlap'].str.split('/').str[1].astype(int)
        r['pct_in_set'] = 100 * r.n_overlap / r.term_size
        r.to_csv(os.path.join(out, f'fig3c_{name}_terms{sfx}.csv'), index=False)
        res[name] = r
        print(name, 'eligible groups:', elig, '| pooled MDD-DN genes:', len(pooled))
        print(r.head(N_TERMS)[['Term', 'Overlap', 'Adjusted P-value', 'Combined Score']].to_string(index=False))
    ## narrow layout (2026-11-22): term names wrapped at underscores, broken x axis with parallel break marks (drawn as markers in
    ## point units, so both have the same angle whatever the axes widths), size legend below the axis, thin colour bar on the right
    r = res['expressed_bg'].head(N_TERMS).iloc[::-1].reset_index(drop=True)
    x = -np.log10(r['Adjusted P-value'].clip(lower=1e-300))
    is_mdd = r.Term == MDD_DN
    hi = x[is_mdd].max() if is_mdd.any() else x.max()
    lo_max = x[~is_mdd].max()
    ## 2026-11-23: shorter panel, single-line horizontal term labels in a smaller font (labels extend left of the axes; the tight
    ## bounding box keeps them), two-line size-legend title
    fig = plt.figure(figsize=(1.9, 2.35))
    L, W1, W2, gap, B, H = 0.0, 0.62, 0.15, 0.03, 0.12, 0.86
    a1 = fig.add_axes([L, B, W1, H]); a2 = fig.add_axes([L + W1 + gap, B, W2, H], sharey=a1)
    cs = r['Combined Score']; norm = plt.Normalize(cs[~is_mdd].min(), cs[~is_mdd].max())
    size = lambda pct: 4 + 1.6 * pct
    for ax in (a1, a2):
        sc_ = ax.scatter(x, range(len(r)), s=size(r.pct_in_set), c=cs.clip(upper=cs[~is_mdd].max()), cmap='viridis', norm=norm,
                         edgecolors='#303030', linewidths=0.35, zorder=3)
        ax.axvline(-np.log10(0.05), color='#888888', ls='--', lw=0.6)
        ax.grid(axis='y', color='#ececec', linewidth=0.5); ax.set_axisbelow(True)
        ax.tick_params(labelsize=6, length=2, pad=1.5)
        for sp in ['top', 'right']:
            ax.spines[sp].set_visible(False)
    a1.set_xlim(0, lo_max * 1.12); a2.set_xlim(hi * 0.93, hi * 1.07); a2.set_xticks([round(hi / 10) * 10])
    a2.spines['left'].set_visible(False); a2.tick_params(left=False, labelleft=False)
    kw = dict(marker=[(-1, -2), (1, 2)], markersize=5, linestyle='none', color='k', mec='k', mew=0.8, clip_on=False)
    a1.plot([1], [0], transform=a1.transAxes, **kw); a2.plot([0], [0], transform=a2.transAxes, **kw)
    ## 2026-12-03 canvas note: shorten excessively long term names (middle ellipsis) so the panel is not driven by one label
    def short(t):
        if len(t) <= MAXLEN:
            return t
        tok = t.split('_'); head, tail = [tok.pop(0)], [tok.pop()]
        while tok:   # add whole words alternately to the end and the start while the label fits
            if len(head) >= len(tail):
                h2, t2, rest = head, tail + [tok[-1]], tok[:-1]
            else:
                h2, t2, rest = head + [tok[0]], tail, tok[1:]
            if len('_'.join(h2) + '_…_' + '_'.join(t2[::-1])) > MAXLEN:
                break
            head, tail, tok = h2, t2, rest
        return '_'.join(head) + '_…_' + '_'.join(tail[::-1])
    a1.set_yticks(range(len(r))); a1.set_yticklabels([short(t) for t in r.Term], fontsize=4.6, rotation=0)
    a1.set_ylim(-0.6, len(r) - 0.4)
    fig.text(L + (W1 + gap + W2) / 2, B - 0.085, '-log10(FDR)', ha='center', fontsize=6.5)
    cax = fig.add_axes([L + W1 + gap + W2 + 0.05, B + 0.5 * H, 0.04, 0.45 * H])
    cb = fig.colorbar(sc_, cax=cax); cb.set_label('combined score', fontsize=6); cb.ax.tick_params(labelsize=5.5, length=2, pad=1)
    for v in [10, 30, 50]:
        a1.scatter([], [], s=size(v), c='#bbbbbb', edgecolors='#303030', linewidths=0.35, label=f'{v}%')
    fig.legend(*a1.get_legend_handles_labels(), title='% of term\ngenes in set', fontsize=5.5, title_fontsize=5.8, frameon=False,
               loc='upper left', bbox_to_anchor=(L + W1 + gap + W2 + 0.0, B + 0.44 * H), ncol=1, labelspacing=0.8, handletextpad=0.2)   # 12-03 note: more space between 30% / 50%
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(out, f'fig3c_expressed_bg{sfx}.{ext}'), dpi=300, bbox_inches='tight')


if __name__ == '__main__':
    main()
