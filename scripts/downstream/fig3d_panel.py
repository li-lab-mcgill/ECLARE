"""
Fig. 3d (2026-12-02; rebase of Fig. 3b-3d on the seed-0 Fig. 3 student, user decision): case-control tests of SEACell module scores for
the two gene sets of the published panel, ASTON_MAJOR_DEPRESSIVE_DISORDER_DN (top) and Oligodendrocyte_Mature_Darmanis_PNAS_2015
(bottom), per sex x cell type, as published: weighted Welch t-test (statsmodels DescrStatsW, weights = nuclei per SEACell) of the
term's overlap genes scored on the SEACell RNA pseudobulks (mdd_modules.py, column t_published / p_published, genes = the arm's own
overlap genes). Display rule as Fig. 3b: dot where p < 0.05, hatched where not significant after Bonferroni over the 14 groups;
colour = direction (purple: higher in cases, orange: lower in cases); '+' = term not enriched in that group, or p >= 0.05.
No title or statistics stamps.
  python fig3d_panel.py [--arm H4B0pub] [--genes published] [--si]   (default P0 = published outputs, to check the reproduction of the published panel)
  -> $OUTPATH/downstream/mdd_modules/fig3d{_ARM}.{png,pdf,csv}; --si: supfig_modules{_ARM} (eight gene sets of the submitted mdd_figS2)
"""
import os
import sys
from argparse import ArgumentParser

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mdd_data import SEXES, CELLTYPES

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
TERMS = [('ASTON_MAJOR_DEPRESSIVE_DISORDER_DN', 'ASTON_MAJOR_DEPRESSIVE_DISORDER_DN'),
         ('Oligodendrocyte_Mature_Darmanis_PNAS_2015', 'Oligodendrocyte_Mature_Darmanis_PNAS_2015')]
UP, DOWN = '#8e44ad', '#f5b041'   # purple = higher in cases ("up reg."), orange = lower in cases ("down reg."), as published
N_GROUPS = 14


SI_TERMS = ['ASTON_MAJOR_DEPRESSIVE_DISORDER_DN', 'FAN_EMBRYONIC_CTX_OLIG', 'Oligodendrocyte_Mature_Darmanis_PNAS_2015',
            'LEIN_OLIGODENDROCYTE_MARKERS', 'ZHONG_PFC_C4_PTGDS_POS_OPC', 'LU_AGING_BRAIN_UP', 'BLALOCK_ALZHEIMERS_DISEASE_UP',
            'Gandal_2018_Schizophrenia_Upregulated_Cortex']  # terms of the submitted supfig:modules (mdd_figS2)


def draw(ax, e, label, cts, sexes, xlabels, tested=None):
    for y, s in enumerate(sexes):
        for x, c in enumerate(cts):
            g = f'{s}_{c}'
            if g in e.index and e.loc[g, 'p_published'] < 0.05:
                r = e.loc[g]
                ax.scatter(x, y, s=95, color=UP if r.t_published > 0 else DOWN, edgecolors='#202020', linewidths=0.5, zorder=3)
                if r.p_adj >= 0.05:
                    ax.scatter(x, y, s=95, facecolors='none', edgecolors='white', hatch='/////', linewidths=0, zorder=4)
            elif tested is None or g in tested:
                ax.scatter(x, y, s=18, marker='+', color='#9a9a9a', linewidths=0.8, zorder=2)
    ax.set_xticks(range(len(cts))); ax.set_xticklabels(cts if xlabels else [], fontsize=7)
    ax.set_yticks(range(len(sexes))); ax.set_yticklabels(sexes, fontsize=7); ax.tick_params(length=2, pad=1.5)
    ax.set_xlim(-0.6, len(cts) - 0.4); ax.set_ylim(-0.6, len(sexes) - 0.4)
    ax.grid(color='#ececec', linewidth=0.5); ax.set_axisbelow(True)
    ax.text(0.0, 1.06, label, transform=ax.transAxes, fontsize=6.5, ha='left')


def main():
    p = ArgumentParser()
    p.add_argument('--arm', default='P0')
    p.add_argument('--genes', choices=['own', 'published', 'full', 'consensus'], default='own',
                   help="own = the arm's own overlap genes (as published); published = the published run's overlap genes per group (fixed gene sets, user decision 2026-12-02)")
    p.add_argument('--test', choices=['published', 'seacell'], default='published',
                   help='published = weighted Welch test (frequency weights, as published); seacell = Welch test with SEACells as units')
    p.add_argument('--si', action='store_true', help='SI version (supfig:modules): the eight gene sets of the submitted mdd_figS2')
    p.add_argument('--family', choices=['all', 'enriched', 'mdddn'], default='all',
                   help='all = test every group; enriched = only the groups in which the gene set is Enrichr-enriched (adjusted p < 0.05,\n'
                        'expressed-gene background) among the consensus sc-compReg targets; mdddn = the groups in which MDD-DN is enriched\n'
                        'among the consensus targets, i.e. the groups pooled in Fig. 3c, for every gene set (two-step logic of Fig. 3b-c; 2026-12-02)')
    p.add_argument('--correction', choices=['bonferroni', 'bh'], default='bonferroni',
                   help='bonferroni = x 14 groups (as published); bh = Benjamini-Hochberg within each gene set over its tested groups')
    p.add_argument('--terms', nargs='+', default=None, help='gene sets to draw (default: the two of the published panel)')
    p.add_argument('--consensus_arm', default='consensus', help='consensus set defining the --family groups (mdd_enrichment.CONSENSUS_SETS; 2026-12-02: consoff2/3/4 = dropout-off runs)')
    a = p.parse_args()
    sfx = ('' if a.arm == 'P0' else f'_{a.arm}') + {'own': '', 'published': '_pubgenes' if a.arm != 'P0' else '', 'full': '_fullterm', 'consensus': '_consensus'}[a.genes] + ('_seacelltest' if a.test == 'seacell' else '') + ({'all': '', 'enriched': '_enrfam', 'mdddn': '_mdddnfam'}[a.family]) + ('_bh' if a.correction == 'bh' else '') + ('_' + '-'.join(t.split('_')[0] for t in a.terms) if a.terms else '') + ('' if a.consensus_arm == 'consensus' else f'_{a.consensus_arm}')
    name = 'supfig_modules' if a.si else 'fig3d'
    terms = a.terms or (SI_TERMS if a.si else [t for t, _ in TERMS])
    out = os.path.join(OUTPATH, 'downstream', 'mdd_modules')
    d = pd.read_csv(os.path.join(out, 'seacell_tests.csv'))
    if a.genes in ('full', 'consensus'):
        ## the full Brain.GMT term in every group (mdd_modules.py --full_term; not contingent on any enrichment run)
        d = d[(d.arm == a.arm) & (d.genes == a.genes) & d.term.isin(terms)].copy()
    elif a.genes == 'published' and a.arm != 'P0':
        ## fixed gene sets: the published overlap genes of the groups in which the published run had the term enriched
        d = d[(d.arm == a.arm) & (d.genes == 'published') & d.term.isin(terms)].copy()
    else:
        d = d[(d.arm == a.arm) & (d.genes == 'own') & d.enriched.astype(bool) & d.term.isin(terms)].copy()
    if a.test == 'seacell':  # draw() reads t_published / p_published: substitute the SEACell-unit test
        d['t_published'], d['p_published'] = d['t_seacell'], d['p_seacell']
    if a.family in ('enriched', 'mdddn'):
        from mdd_enrichment import arm_groups, relabelled_deseq2, enrichr
        from eclare.post_hoc_utils import get_brain_gmt
        gmt, _ = get_brain_gmt(); de = relabelled_deseq2(OUTPATH); keep = set()
        for g, kept, _ in arm_groups(OUTPATH, a.consensus_arm):
            r = enrichr(kept, gmt, background=de[g].index[de[g]['padj'].notna()])
            sig = set(r.loc[r['Adjusted P-value'] < 0.05, 'Term'])
            if a.family == 'enriched':
                keep |= {(g, t) for t in sig if t in terms}
            elif 'ASTON_MAJOR_DEPRESSIVE_DISORDER_DN' in sig:
                keep |= {(g, t) for t in terms}
        d = d[[(g, t) in keep for g, t in zip(d.group, d.term)]].copy()
    if a.correction == 'bh':
        from statsmodels.stats.multitest import multipletests
        d['p_adj'] = np.nan
        for t, idx in d.groupby('term').groups.items():
            d.loc[idx, 'p_adj'] = multipletests(d.loc[idx, 'p_published'], method='fdr_bh')[1]
    else:
        d['p_adj'] = (d.p_published * N_GROUPS).clip(upper=1)
    d['bonferroni'] = (d.p_published * N_GROUPS).clip(upper=1)
    d.to_csv(os.path.join(out, f'{name}{sfx}.csv'), index=False)
    cts = [c for c in CELLTYPES]; sexes = [s for s in SEXES]
    if a.si:
        nr = (len(terms) + 1) // 2
        fig, axes = plt.subplots(nr, 2, figsize=(2 * (0.33 * len(cts) + 0.9), 1.4 * nr), gridspec_kw=dict(hspace=0.75, wspace=0.3))
        axes = axes.ravel()
    else:
        fig, axes = plt.subplots(len(terms), 1, figsize=(0.33 * len(cts) + 1.0, 1.45 * len(terms)), gridspec_kw=dict(hspace=0.75))
        axes = np.atleast_1d(axes)
    for i, (ax, term) in enumerate(zip(axes, terms)):
        e = d[d.term == term].set_index('group')
        draw(ax, e, term, cts, sexes, xlabels=i >= len(terms) - (2 if a.si else 1), tested=set(e.index) if a.family != 'all' else None)
    fig.legend(handles=[Line2D([], [], marker='o', ls='', color=UP, markeredgecolor='#202020', markersize=6, label='higher in cases'),
                        Line2D([], [], marker='o', ls='', color=DOWN, markeredgecolor='#202020', markersize=6, label='lower in cases')],
               frameon=False, fontsize=6, loc='center left', bbox_to_anchor=(0.92, 0.5))
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(out, f'{name}{sfx}.{ext}'), dpi=300, bbox_inches='tight', facecolor='white')
    print(d[['group', 'term', 'n_genes', 't_published', 'p_published', 'p_adj']].round(4).to_string(index=False))
    print('written', os.path.join(out, f'{name}{sfx}.png'))


if __name__ == '__main__':
    main()
