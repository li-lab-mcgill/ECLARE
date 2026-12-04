"""
Supplementary figure for R1.6a (2026-12-03): exploratory donor-level estimates behind Fig. 5e (ordinal pseudotime) and Fig. 5g (EGR1
eRegulon cell score) on the publication clusters (fig5_final/Lw01e8s0_off/joint9_r0.113, root + 4 + 4). Redraw of the published-cluster
version (tiered_inference.donor_figure -> stats/tiers/donors_fig5{e,g}_*.png) from the tier files written by fig5_final_tiers.py; nothing is
recomputed (the primary tier-3 LMM is main Fig. 5d and is not repeated here).
  a  5e: donor means of cluster-centred ordinal pseudotime per branch x modality component (L23 / L46 x RNA / ATAC), case vs control,
     female and male donors (tiers/donors_fig5e_pseudotime.csv)
  b  5g: the same for the EGR1 score; gene-based (RNA) and region-based (ATAC) components on separate axes, their scales differ ~40x
     (tiers/donors_fig5g_egr1.csv)
  c  forest: case - control estimate and 95% CI per estimator, female and male, 5e (left) and 5g (right) (tiers/tier2.csv,
     tiers/tier2_component_average.csv). Bars: stratified donor-bootstrap CI where the tier file has one (unadjusted estimators),
     otherwise the t-based CI (covariate-adjusted donor OLS; single components, Welch). p-values (permutation) in the caption and in
     supfig_donor_estimates_values.csv. Each sex is estimated separately (no model mixes male and female donors).
No statistics on the panels (figure-style rule).

  python supfig_donor_estimates.py [--dir <variant>]  -> <dir>/supfig_donor_estimates.{png,pdf}, supfig_donor_estimates_values.csv
"""
import os
import argparse
import warnings
os.environ.setdefault('MKL_THREADING_LAYER', 'GNU'); os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import t as tdist

DIR = os.path.join(os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs'), 'downstream', 'dev_mdd', 'branch',
                   'fig5_final', 'Lw01e8s0_off', 'joint9_r0.113')
COL = {0: '#5b8fd6', 1: '#e7738a'}            # control, case (as Fig. 5e/5g)
SEXCOL = {'female': 'black', 'male': '#8a877f'}  # as Fig. 5d
SEXES = [('female', 'Female'), ('male', 'Male')]
COMP = ['L23_RNA', 'L23_ATAC', 'L46_RNA', 'L46_ATAC']

## forest rows: (label, outcome suffix or None, source, analysis); outcome '{o}' = fig5e_pseudotime / fig5g_egr1
ROWS = [
    ('Component mean', 'ca', '{o}', 'mean of component differences'),
    ('Component mean + age', 'ca', '{o}', 'mean of component differences + age'),
    ('Composite', 't2', '{o}', 'primary: composite, all donors'),
    ('Composite + age', 't2', '{o}', 'composite + age (donor OLS)'),
    ('Composite + age, PMI, pH', 't2', '{o}', 'composite + age + PMI + pH (donor OLS)'),
    ('Composite, both modalities', 't2', '{o}', 'composite, complete donors (4 components)'),
    ('Composite, gene-based only', 't2', 'fig5g_egr1_rna_only', 'primary: composite, all donors'),
    ('L23 branch', 't2', 'fig5g_egr1_pooled_L23', 'primary: composite, all donors'),
    ('L46 branch', 't2', 'fig5g_egr1_pooled_L46', 'primary: composite, all donors'),
    ('L23 RNA', 't2', '{o}', 'component L23_RNA'),
    ('L23 ATAC', 't2', '{o}', 'component L23_ATAC'),
    ('L46 RNA', 't2', '{o}', 'component L46_RNA'),
    ('L46 ATAC', 't2', '{o}', 'component L46_ATAC'),
]
SEPARATORS = [5.5, 8.5]

plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.titlesize': 9,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                     'ytick.major.width': 0.6, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})


def strip(ax, dm, comps, rng, labels):
    for i, c in enumerate(comps):
        for case, off in [(0, -0.2), (1, 0.2)]:
            v = dm.loc[dm.case == case, c].dropna().values
            xs = i + off + rng.uniform(-0.075, 0.075, len(v))
            ax.scatter(xs, v, s=11, color=COL[case], edgecolor='white', linewidth=0.35, alpha=0.9, zorder=3, rasterized=True)
            m = v.mean(); h = tdist.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
            ax.errorbar(i + off + 0.13, m, yerr=h, fmt='o', color='black', ms=2.8, lw=1.0, capsize=0, zorder=4)
    ax.axhline(0, color='#b5b3ad', lw=0.6, zorder=1)
    ax.set_xticks(range(len(comps))); ax.set_xticklabels(labels); ax.set_xlim(-0.55, len(comps) - 0.45)
    ax.tick_params(axis='x', length=0)


def forest_rows(t2, ca, outcome):
    rows = []
    for k, (label, kind, src, analysis) in enumerate(ROWS):
        src = src.format(o=outcome)
        if src.startswith('fig5g') and outcome != 'fig5g_egr1':
            continue
        for sex, _ in SEXES:
            if kind == 'ca':
                r = ca[(ca.outcome == src) & (ca.analysis == analysis) & (ca.sex == sex)].iloc[0]
                rows.append(dict(row=k, label=label, outcome=outcome, sex=sex, effect=r.effect, ci_low=r.boot_ci_low, ci_high=r.boot_ci_high,
                                 ci_type='stratified donor bootstrap', p_perm=r.p_perm, p_param=np.nan, hedges_g=np.nan,
                                 n_case=r.n_case, n_control=r.n_control, source=f'tiers/tier2_component_average.csv: {src} / {analysis}'))
            else:
                r = t2[(t2.outcome == src) & (t2.analysis == analysis) & (t2.sex == sex)].iloc[0]
                boot = pd.notna(r.boot_ci_low)
                rows.append(dict(row=k, label=label, outcome=outcome, sex=sex, effect=r.effect,
                                 ci_low=r.boot_ci_low if boot else r.ci_low, ci_high=r.boot_ci_high if boot else r.ci_high,
                                 ci_type='stratified donor bootstrap' if boot else ('t (donor OLS)' if 'OLS' in analysis else 't (Welch)'),
                                 p_perm=r.p_perm, p_param=r.p, hedges_g=r.hedges_g, n_case=r.n_case, n_control=r.n_control,
                                 source=f'tiers/tier2.csv: {src} / {analysis}'))
    return pd.DataFrame(rows)


def forest(ax, fr, xlabel):
    for _, r in fr.iterrows():
        y = r.row + (-0.17 if r.sex == 'female' else 0.17)
        ax.plot([r.ci_low, r.ci_high], [y, y], color=SEXCOL[r.sex], lw=1.4, solid_capstyle='round')
        ax.plot(r.effect, y, 'o', ms=4.2, color=SEXCOL[r.sex], mec='white', mew=0.6, zorder=3)
    ax.axvline(0, color='#8a877f', lw=0.8, ls='--', zorder=0)
    for s in SEPARATORS:
        ax.axhline(s, color='#d8d6d0', lw=0.6, zorder=0)
    ax.set_ylim(len(ROWS) - 0.5, -0.6)
    lo, hi = ax.get_xlim(); m = max(abs(lo), abs(hi)); ax.set_xlim(-m, m)
    ax.set_xlabel(xlabel); ax.tick_params(axis='y', length=0)


def letter(fig, ax, s, dx=0.06):
    bb = ax.get_position()
    fig.text(bb.x0 - dx, bb.y1 + 0.01, s.upper(), fontsize=11, fontweight='bold', ha='left', va='bottom')


def main():
    a = argparse.ArgumentParser(); a.add_argument('--dir', default=DIR); a = a.parse_args()
    td = os.path.join(a.dir, 'tiers')
    de = pd.read_csv(os.path.join(td, 'donors_fig5e_pseudotime.csv'), index_col=0)
    dg = pd.read_csv(os.path.join(td, 'donors_fig5g_egr1.csv'), index_col=0)
    t2 = pd.read_csv(os.path.join(td, 'tier2.csv')); ca = pd.read_csv(os.path.join(td, 'tier2_component_average.csv'))
    rng = np.random.default_rng(0)

    fig = plt.figure(figsize=(7.0, 8.3))
    gs = fig.add_gridspec(3, 1, left=0.115, right=0.985, top=0.95, bottom=0.06, hspace=0.42, height_ratios=[1, 1, 1.55])
    ## a: 5e components
    g = gs[0].subgridspec(1, 2, wspace=0.08)
    first = None
    for j, (sex, slab) in enumerate(SEXES):
        ax = fig.add_subplot(g[0, j], sharey=first); first = first or ax
        strip(ax, de[de.sex == sex], COMP, rng, [c.replace('_', '\n') for c in COMP])
        ax.set_title(slab, loc='left', pad=3)
        if j == 0:
            ax.set_ylabel('Ordinal pseudotime, cluster-\ncentred (donor mean)'); letter(fig, ax, 'a')
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
    ## b: 5g components, gene-based (RNA) and region-based (ATAC) on separate axes
    g = gs[1].subgridspec(1, 4, wspace=0.42)
    shared = {}
    for j, (sex, slab) in enumerate(SEXES):
        for k, mod in enumerate(['RNA', 'ATAC']):
            ax = fig.add_subplot(g[0, 2 * j + k], sharey=shared.get(mod)); shared.setdefault(mod, ax)
            comps = [f'L23_{mod}', f'L46_{mod}']
            strip(ax, dg[dg.sex == sex], comps, rng, ['L23', 'L46'])
            ax.set_title(f'{slab}, {mod}', loc='left', pad=3)
            if j == 0 and k == 0:
                ax.set_ylabel('EGR1 score, cluster-\ncentred (donor mean)'); letter(fig, ax, 'b')
    ## c: forest
    g = gs[2].subgridspec(1, 2, wspace=0.1)
    fr = pd.concat([forest_rows(t2, ca, 'fig5e_pseudotime'), forest_rows(t2, ca, 'fig5g_egr1')])
    ax5e = fig.add_subplot(g[0, 0]); ax5g = fig.add_subplot(g[0, 1], sharey=ax5e)
    forest(ax5e, fr[fr.outcome == 'fig5e_pseudotime'], 'Case − control, ordinal pseudotime')
    forest(ax5g, fr[fr.outcome == 'fig5g_egr1'], 'Case − control, EGR1 score')
    ax5e.set_yticks(range(len(ROWS))); ax5e.set_yticklabels([r[0] for r in ROWS])
    plt.setp(ax5g.get_yticklabels(), visible=False)
    for k, (label, kind, src, _) in enumerate(ROWS):
        if src.startswith('fig5g'):
            ax5e.text(0, k, 'n/a', ha='center', va='center', color='#8a877f', fontsize=8,
                      bbox=dict(facecolor='white', edgecolor='none', pad=1.0), zorder=5)
    ## shift the forest right so the row labels fit
    b0, b1 = ax5e.get_position(), ax5g.get_position()
    left = 0.245; w = (0.985 - left - 0.03) / 2
    ax5e.set_position([left, b0.y0, w, b0.height]); ax5g.set_position([left + w + 0.03, b1.y0, w, b1.height])
    fig.text(0.02, b0.y1 + 0.01, 'C', fontsize=11, fontweight='bold', ha='left', va='bottom')
    ax5e.set_title('Fig. 5E', loc='left', pad=3); ax5g.set_title('Fig. 5G', loc='left', pad=3)
    ax5g.legend(handles=[Line2D([], [], marker='o', color=SEXCOL[s], lw=1.4, ms=4.2, label=l) for s, l in SEXES],
                loc='lower right', frameon=False, fontsize=8, handlelength=1.6)
    fig.legend(handles=[Line2D([], [], marker='o', ls='', color=COL[0], ms=5, label='Control donor'),
                        Line2D([], [], marker='o', ls='', color=COL[1], ms=5, label='MDD case donor'),
                        Line2D([], [], marker='o', ls='', color='black', ms=4, label='Mean, 95% CI')],
               loc='upper right', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.995, 0.998), handletextpad=0.3, columnspacing=1.2)
    out = os.path.join(a.dir, 'supfig_donor_estimates')
    fig.savefig(out + '.png', dpi=300); fig.savefig(out + '.pdf', dpi=300)
    fr.to_csv(out + '_values.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
    print(fr.drop(columns=['source']).to_string(float_format=lambda z: f'{z:.4g}'))
    print('saved', out + '.png')


if __name__ == '__main__':
    main()
