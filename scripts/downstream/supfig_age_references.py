"""
Supplementary figure for R1.6b (2026-12-03): is the Fig. 5 ordinal-pseudotime axis age-related, and do references independent of the
developmental teacher / CORAL model reproduce the female case shift?  Drawn only from the existing donor-level tables of
dev_mdd_stats.py (--aging) and aging_references.py (no embedding involved, nothing retrained):
  a   donor-mean ordinal pseudotime (Fig. 5 nuclei) vs chronological age, RNA and ATAC nuclei, female and male donors
      (donor_means.csv, scope 'both'; the statistics are those of age_check.csv)
  b   two transcriptomic age clocks vs donor-mean ordinal pseudotime (RNA nuclei), and the clock by condition and sex, adjusted for age
      (aging_clocks_donors.csv; statistics aging_clocks_tests.csv): adult clock trained on MDD control donors (years); developmental-to-
      adult clock trained on CTX_Velmeshev (log10 days since conception)
  c   LU_AGING_BRAIN_DN donor score vs donor-mean ordinal pseudotime (RNA nuclei), and by condition and sex, adjusted for age, PMI and pH
      (aging_donor_scores.csv; statistics aging_tests.csv)
Every statistic is per sex (user rule 2026-12-03: no model mixes male and female donors). Adjusted values in the right-hand panels are
partial residuals of the per-sex OLS used for the test (y - sum_k b_k (x_k - mean_k), covariates centred within sex), so the difference
between the case and control means equals the model's case coefficient. No statistics on the panels (figure-style rule); the numbers go in
the caption and in supfig_age_references_values.csv; plotted donor values in supfig_age_references_donors.csv.

  python supfig_age_references.py  -> $OUTPATH/downstream/dev_mdd/stats/supfig_age_references.{png,pdf}, *_values.csv, *_donors.csv
"""
import os
import warnings
os.environ.setdefault('MKL_THREADING_LAYER', 'GNU'); os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr, t as tdist
import statsmodels.formula.api as smf

STATS = os.path.join(os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs'), 'downstream', 'dev_mdd', 'stats')
COL = {0: '#5b8fd6', 1: '#e7738a'}            # control, case (as Fig. 5e/5g)
COND = {0: 'Control', 1: 'MDD case'}
SEXES = [('female', 'Female'), ('male', 'Male')]
GREY = '#8a877f'

plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.titlesize': 9,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                     'ytick.major.width': 0.6, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})


def scatter(ax, x, y, case, trend=True):
    for c in (0, 1):
        m = case == c
        ax.scatter(x[m], y[m], s=16, color=COL[c], edgecolor='white', linewidth=0.4, alpha=0.9, zorder=3, rasterized=True)
    if trend and len(x) > 3:
        b = np.polyfit(x, y, 1); xs = np.array([np.min(x), np.max(x)])
        ax.plot(xs, np.polyval(b, xs), color=GREY, lw=0.9, ls='--', zorder=2)


def partial_resid(d, y, covs):
    """Per-sex OLS y ~ case + covs; returns y adjusted to the sex's mean covariates, and the fit."""
    f = smf.ols(f'{y} ~ case + ' + ' + '.join(covs), d).fit()
    adj = d[y].copy()
    for c in covs:
        adj = adj - f.params[c] * (d[c] - d[c].mean())
    return adj, f


def strip(ax, groups, offsets, rng):
    """groups: list of (x position, values, case)."""
    for xpos, v, c in groups:
        v = np.asarray(v, float)
        xs = xpos + rng.uniform(-0.09, 0.09, len(v))
        ax.scatter(xs, v, s=14, color=COL[c], edgecolor='white', linewidth=0.4, alpha=0.9, zorder=3, rasterized=True)
        m = v.mean(); h = tdist.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        ax.errorbar(xpos + offsets, m, yerr=h, fmt='o', color='black', ms=3.2, lw=1.1, capsize=0, zorder=4)


def letter(fig, ax, s):
    bb = ax.get_position()
    fig.text(bb.x0 - 0.065, bb.y1 + 0.012, s.upper(), fontsize=11, fontweight='bold', ha='left', va='bottom')


def main():
    dmean = pd.read_csv(os.path.join(STATS, 'donor_means.csv')); dmean = dmean[dmean.scope == 'both']
    age_check = pd.read_csv(os.path.join(STATS, 'age_check.csv'))
    clocks = pd.read_csv(os.path.join(STATS, 'aging_clocks_donors.csv'), index_col=0)
    clock_tests = pd.read_csv(os.path.join(STATS, 'aging_clocks_tests.csv'))
    lu = pd.read_csv(os.path.join(STATS, 'aging_donor_scores.csv')); lu = lu[lu.term == 'LU_AGING_BRAIN_DN'].set_index('donor')
    aging_tests = pd.read_csv(os.path.join(STATS, 'aging_tests.csv'))
    vals, donors = [], []

    fig = plt.figure(figsize=(7.0, 8.4))
    gs = fig.add_gridspec(4, 1, left=0.095, right=0.985, top=0.945, bottom=0.055, hspace=0.62)
    gs_a = gs[0].subgridspec(1, 4, wspace=0.12)
    rng = np.random.default_rng(0)

    ## ---------------------------------------------------------------- a: pseudotime vs chronological age
    axes_a = []
    for j, (mod, (sex, slab)) in enumerate([(m, s) for m in ['RNA', 'ATAC'] for s in SEXES]):
        ax = fig.add_subplot(gs_a[0, j], sharey=axes_a[0] if axes_a else None, sharex=axes_a[0] if axes_a else None)
        axes_a.append(ax)
        x = dmean[(dmean.sex == sex) & (dmean.modality == mod)].dropna(subset=['pt', 'age'])
        scatter(ax, x.age.values, x.pt.values, x.case.values)
        ax.set_title(f'{slab}, {mod}', loc='left', pad=3)
        ax.set_xlabel('Age (years)')
        if j == 0:
            ax.set_ylabel('Ordinal pseudotime\n(donor mean)')
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        r = spearmanr(x.pt, x.age)
        ref = age_check[(age_check.sex == sex) & (age_check.modality == mod) & (age_check.donors == 'all donors')].iloc[0]
        assert abs(ref.spearman - r[0]) < 1e-6 and ref.n == len(x)
        refc = age_check[(age_check.sex == sex) & (age_check.modality == mod) & (age_check.donors == 'controls')].iloc[0]
        vals += [dict(panel='a', sex=sex, measure=f'ordinal pseudotime ({mod}) vs age, all donors', statistic='Spearman rho',
                      value=r[0], p=r[1], n=len(x), source='age_check.csv (recomputed from donor_means.csv)'),
                 dict(panel='a (caption)', sex=sex, measure=f'ordinal pseudotime ({mod}) vs age, controls', statistic='Spearman rho',
                      value=refc.spearman, p=refc.spearman_p, n=refc.n, source='age_check.csv'),
                 dict(panel='a (caption)', sex=sex, measure=f'ordinal pseudotime ({mod}) vs age, all donors', statistic='OLS slope (pt units per year)',
                      value=ref.slope_pt_per_year, p=np.nan, n=ref.n, source='age_check.csv')]
        donors.append(x.assign(panel='a', x=x.age, y=x.pt)[['panel', 'donor', 'sex', 'case', 'modality', 'x', 'y']])
    letter(fig, axes_a[0], 'a')

    ## ---------------------------------------------------------------- b, c: references vs pseudotime + adjusted by condition
    refs = [('adult_clock', 'Adult clock\n(predicted age, years)', 'Age-adjusted (years)', ['age'], clocks, 'pt_RNA'),
            ('velmeshev_clock', 'Developmental clock\n(log$_{10}$ days)', 'Age-adjusted (log$_{10}$ days)', ['age'], clocks, 'pt_RNA'),
            ('LU_AGING_BRAIN_DN', 'LU_AGING_BRAIN_DN\n(donor score)', 'Adjusted for age, PMI, pH', ['age_z', 'pmi_z', 'ph_z'], lu, 'pt')]
    for i, (name, ylab, ylab_adj, covs, tab, ptcol) in enumerate(refs):
        row = i + 1
        ycol = 'score' if name == 'LU_AGING_BRAIN_DN' else name
        first = None
        gs_r = gs[row].subgridspec(1, 4, width_ratios=[1, 1, 0.34, 1], wspace=0.1)
        for j, (sex, slab) in enumerate(SEXES):
            ax = fig.add_subplot(gs_r[0, j], sharey=first, sharex=first)
            first = first or ax
            x = tab[tab.sex == sex].dropna(subset=[ycol, ptcol])
            scatter(ax, x[ptcol].values, x[ycol].values, x.case.values)
            ax.set_title(slab, loc='left', pad=3)
            ax.set_xlabel('Ordinal pseudotime (RNA)')
            if j == 0:
                ax.set_ylabel(ylab)
                if row in (1, 3):
                    letter(fig, ax, 'b' if row == 1 else 'c')
            else:
                plt.setp(ax.get_yticklabels(), visible=False)
            r = spearmanr(x[ycol], x[ptcol])
            if name == 'LU_AGING_BRAIN_DN':
                t = aging_tests[(aging_tests.term == name) & (aging_tests.sex == sex)].iloc[0]
                assert abs(t.rho_with_ordinal_pt - r[0]) < 1e-6
                src = 'aging_tests.csv (recomputed from aging_donor_scores.csv)'
            else:
                t = clock_tests[(clock_tests.clock == name) & (clock_tests.sex == sex)].iloc[0]
                assert abs(t.rho_with_ordinal_pt_rna - r[0]) < 1e-6
                src = 'aging_clocks_tests.csv (recomputed from aging_clocks_donors.csv)'
                vals += [dict(panel='b (caption)', sex=sex, measure=f'{name} vs ordinal pseudotime (ATAC)', statistic='Spearman rho',
                              value=t.rho_with_ordinal_pt_atac, p=t.p_with_ordinal_pt_atac, n=np.nan, source='aging_clocks_tests.csv'),
                         dict(panel='b (caption)', sex=sex, measure=f'{name} vs chronological age, all donors', statistic='Spearman rho',
                              value=t.rho_age_all, p=t.p_age_all, n=t.n_donors, source='aging_clocks_tests.csv'),
                         dict(panel='b (caption)', sex=sex, measure=f'{name} vs chronological age, controls', statistic='Spearman rho',
                              value=t.rho_age_controls, p=t.p_age_controls, n=np.nan, source='aging_clocks_tests.csv')]
            vals.append(dict(panel='b' if row < 3 else 'c', sex=sex, measure=f'{name} vs ordinal pseudotime (RNA)', statistic='Spearman rho',
                             value=r[0], p=r[1], n=len(x), source=src))
            donors.append(x.assign(panel='b' if row < 3 else 'c', modality='RNA', x=x[ptcol], y=x[ycol], measure=f'{name} vs pt')
                          .reset_index().rename(columns={'index': 'donor'})[['panel', 'donor', 'sex', 'case', 'modality', 'measure', 'x', 'y']])
        ## adjusted by condition and sex
        ax = fig.add_subplot(gs_r[0, 3])
        groups = []
        for k, (sex, slab) in enumerate(SEXES):
            x = tab[tab.sex == sex].dropna(subset=[ycol] + covs).copy()
            adj, f = partial_resid(x, ycol, covs)
            ci = f.conf_int().loc['case']
            if name == 'LU_AGING_BRAIN_DN':
                t = aging_tests[(aging_tests.term == name) & (aging_tests.sex == sex)].iloc[0]
                assert abs(t.case_effect_adj - f.params['case']) < 1e-9 and abs(t.case_p_adj - f.pvalues['case']) < 1e-9
                f0 = smf.ols(f'{ycol} ~ case', x).fit()
                vals += [dict(panel='c', sex=sex, measure=f'{name} case effect adjusted for age, PMI, pH', statistic='OLS case coefficient',
                              value=f.params['case'], ci_low=ci[0], ci_high=ci[1], p=f.pvalues['case'], n=len(x), n_case=int(x.case.sum()),
                              fdr_bh_18_tests_incl_pooled=t.case_fdr_adj, source='aging_tests.csv (refitted per sex from aging_donor_scores.csv)'),
                         dict(panel='c (caption)', sex=sex, measure=f'{name} case effect, unadjusted', statistic='OLS case coefficient',
                              value=f0.params['case'], p=f0.pvalues['case'], n=len(x), source='aging_tests.csv'),
                         dict(panel='c (caption)', sex=sex, measure=f'{name} vs age, controls', statistic='Spearman rho',
                              value=t.rho_age_controls, p=t.p_age_controls, n=np.nan, source='aging_tests.csv')]
            else:
                t = clock_tests[(clock_tests.clock == name) & (clock_tests.sex == sex)].iloc[0]
                assert abs(t.case_effect_age_adj - f.params['case']) < 1e-9 and abs(t.case_p_age_adj - f.pvalues['case']) < 1e-9
                vals += [dict(panel='b', sex=sex, measure=f'{name} case effect adjusted for age', statistic='OLS case coefficient',
                              value=f.params['case'], ci_low=ci[0], ci_high=ci[1], p=f.pvalues['case'], n=len(x), n_case=int(x.case.sum()),
                              source='aging_clocks_tests.csv (refitted per sex from aging_clocks_donors.csv)'),
                         dict(panel='b (caption)', sex=sex, measure=f'{name} case effect adjusted for age, PMI, pH', statistic='OLS case p',
                              value=np.nan, p=t.case_p_age_pmi_ph_adj, n=np.nan, source='aging_clocks_tests.csv')]
            for c in (0, 1):
                groups.append((k + (0.2 if c else -0.2), adj[x.case == c].values, c))
            donors.append(x.assign(panel='b' if row < 3 else 'c', modality='RNA', x=np.nan, y=adj, measure=f'{name} adjusted')
                          .reset_index().rename(columns={'index': 'donor'})[['panel', 'donor', 'sex', 'case', 'modality', 'measure', 'x', 'y']])
        strip(ax, groups, 0.13, rng)
        ax.set_xticks([0, 1]); ax.set_xticklabels([s[1] for s in SEXES]); ax.set_xlim(-0.55, 1.55)
        ax.set_ylabel(ylab_adj)
    fig.legend(handles=[Line2D([], [], marker='o', ls='', color=COL[0], ms=5, label=COND[0]),
                        Line2D([], [], marker='o', ls='', color=COL[1], ms=5, label=COND[1]),
                        Line2D([], [], marker='o', ls='', color='black', ms=4, label='Mean, 95% CI'),
                        Line2D([], [], ls='--', color=GREY, lw=0.9, label='Least-squares line')],
               loc='upper right', ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.995, 0.997), handletextpad=0.3, columnspacing=1.2)
    out = os.path.join(STATS, 'supfig_age_references')
    fig.savefig(out + '.png', dpi=300); fig.savefig(out + '.pdf', dpi=300)
    v = pd.DataFrame(vals)
    v.to_csv(out + '_values.csv', index=False)
    pd.concat(donors).to_csv(out + '_donors.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70)
    print(v.drop(columns=['source']).to_string(float_format=lambda z: f'{z:.4g}'))
    print('saved', out + '.png')


if __name__ == '__main__':
    main()
