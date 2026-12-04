"""
Candidate Fig. 5d (2026-12-03): donor-level case - control effects behind Fig. 5e and 5g, female vs male, from the tier-3 joint LMMs
(donor random effects; age, PMI, pH) of a fig5_final variant (tier3.csv, written by fig5_final.py):
  top     5e ordinal pseudotime, joint RNA + ATAC model ('joint LMM + age + PMI + pH')
  bottom  5g EGR1 eRegulon score, RNA (gene-based) nuclei, SD units ('RNA-only LMM + age + PMI + pH')
Point = estimate, bar = 95% CI. Default: no statistics on the panel (figure-style rule); numbers go in the caption.
--annotate (user question 2026-12-03): nominal p and Bonferroni-adjusted p (x 2 sexes) above each estimate -> fig5d_effects_annot.*
--sex female|male (2026-12-04, user canvas note fig5d-fx: female results in the main Fig. 5d, male results in the SI): one sex per
  panel, same figure size so both panels keep the vertical space of the two-sex version -> fig5d_effects[_annot]_<sex>.*
  python fig5d_effects.py [--dir <variant>] [--annotate] [--sex female|male]  -> <dir>/fig5d_effects[_annot][_<sex>].{png,pdf}
--sd (2026-12-04, user): one panel per sex with both quantities as rows on a shared case - control axis in SD units. The EGR1 score
  is already in SD units (z-scored within modality over all MDD nuclei before the LMM); the pseudotime estimate and CI are divided by
  the pooled within-modality SD of ordinal pseudotime over the same nuclei (both sexes; exact linear rescaling, p unchanged; cached in
  <dir>/fig5d_scales.csv). Narrow panel, stacked y tick labels, same x range for the female (main) and male (SI) versions.
  python fig5d_effects.py --sd --annotate --sex female|male  -> <dir>/fig5d_effects_sd_annot_<sex>.{png,pdf}
"""
import os, argparse
os.environ.setdefault('MPLBACKEND', 'Agg')
import pandas as pd, matplotlib.pyplot as plt

DIR = os.path.join(os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs'), 'downstream', 'dev_mdd', 'branch',
                   'fig5_final', 'Lw01e8s0_off', 'joint9_r0.113')
ROWS = [('fig5e_pseudotime', 'joint LMM + age + PMI + pH', 'ordinal pseudotime'),
        ('fig5g_egr1', 'RNA-only LMM + age + PMI + pH', 'EGR1 eRegulon score (SD)')]
SEX = [('female', 'Female', 'k'), ('male', 'Male', '#8a877f')]


def main():
    a = argparse.ArgumentParser(); a.add_argument('--dir', default=DIR); a.add_argument('--annotate', action='store_true')
    a.add_argument('--sex', choices=['female', 'male']); a.add_argument('--sd', action='store_true'); a = a.parse_args()
    if a.sd:
        return shared_sd(a)
    sexes = [(s, l, 'k') for s, l, _ in SEX if s == a.sex] if a.sex else SEX
    t = pd.read_csv(os.path.join(a.dir, 'tier3.csv'))
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 1, figsize=(4.2, 4.2 if a.annotate else 3.6), layout='constrained')
    for ax, (outcome, model, xlabel) in zip(axes, ROWS):
        for y, (sex, lab, col) in enumerate(sexes):
            r = t[(t.outcome == outcome) & (t.model == model) & (t.sex == sex)].iloc[0]
            ax.plot([r.ci_low, r.ci_high], [y, y], color=col, lw=2.2, solid_capstyle='round')
            ax.plot(r.effect, y, 'o', ms=9, color=col, mec='white', mew=1.2, zorder=3)
            if a.annotate:
                f = lambda v: f'{v:.2f}' if v >= 0.1 else f'{v:.3f}'
                ax.text(r.effect, y - 0.22, f'p = {f(r.p)}, p$_{{Bonf}}$ = {f(min(1.0, 2 * r.p))}', ha='center', va='bottom', fontsize=9.5, color=col,
                        bbox=dict(facecolor='white', edgecolor='none', pad=0.5), zorder=4)
        ax.axvline(0, color='#8a877f', lw=1, ls='--', zorder=0)
        ax.set_yticks(range(len(sexes))); ax.set_yticklabels([s[1] for s in sexes])
        ax.set_ylim(len(sexes) - (0.4 if len(sexes) > 1 else 0.55), -0.85 if a.annotate else -0.6)
        ax.set_xlabel(f'Case − control, {xlabel}'); ax.tick_params(axis='y', length=0)
        lo, hi = ax.get_xlim(); m = max(abs(lo), abs(hi))
        if a.sex:   # single-sex panels share the x range of the two-sex version (female main panel vs male SI panel comparable)
            both = t[(t.outcome == outcome) & (t.model == model) & t.sex.isin(['female', 'male'])]
            m = max(m, 1.05 * float(both[['ci_low', 'ci_high']].abs().max().max()))
        ax.set_xlim(-m, m)   # symmetric about zero
    name = f'fig5d_effects{"_annot" if a.annotate else ""}{"_" + a.sex if a.sex else ""}'
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(a.dir, f'{name}.{ext}'), dpi=300)
    print('saved', os.path.join(a.dir, f'{name}.png'))


def pseudotime_sd(d):
    """pooled within-modality SD of ordinal pseudotime over the MDD nuclei of the co-embedding (as the within-modality z-scoring of
    the EGR1 score); cached in <dir>/fig5d_scales.csv"""
    f = os.path.join(d, 'fig5d_scales.csv')
    if os.path.exists(f):
        return float(pd.read_csv(f).set_index('quantity').loc['ordinal_pseudotime', 'sd'])
    from dev_mdd_stats import target_obs
    o = target_obs(); o['modality'] = o['modality'].astype(str)
    g = o.groupby('modality')['pt']; v, n = g.var(), g.count()
    sd = float(((v * (n - 1)).sum() / (n - 1).sum()) ** 0.5)
    pd.DataFrame([dict(quantity='ordinal_pseudotime', sd=sd, n_nuclei=int(n.sum()), definition='pooled within-modality SD, both sexes')]).to_csv(f, index=False)
    return sd


def shared_sd(a):
    t = pd.read_csv(os.path.join(a.dir, 'tier3.csv'))
    sd = pseudotime_sd(a.dir)
    rows = [('fig5e_pseudotime', 'joint LMM + age + PMI + pH', 'Ordinal\npseudotime', sd),
            ('fig5g_egr1', 'RNA-only LMM + age + PMI + pH', 'EGR1\neRegulon\nscore', 1.0)]
    sexes = [a.sex] if a.sex else ['female', 'male']
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(3.2, 2.5 if a.annotate else 2.1), layout='constrained')
    m = 0
    for y, (outcome, model, _, scale) in enumerate(rows):
        both = t[(t.outcome == outcome) & (t.model == model) & t.sex.isin(['female', 'male'])]
        m = max(m, 1.08 * float(both[['ci_low', 'ci_high']].abs().max().max()) / scale)   # same range for both sexes
        for sex in sexes:
            r = t[(t.outcome == outcome) & (t.model == model) & (t.sex == sex)].iloc[0]
            ax.plot([r.ci_low / scale, r.ci_high / scale], [y, y], color='k', lw=2.2, solid_capstyle='round')
            ax.plot(r.effect / scale, y, 'o', ms=9, color='k', mec='white', mew=1.2, zorder=3)
            if a.annotate:
                f = lambda v: f'{v:.2f}' if v >= 0.1 else f'{v:.3f}'
                ax.text(0, y - 0.2, f'p = {f(r.p)}, p$_{{Bonf}}$ = {f(min(1.0, 2 * r.p))}', ha='center', va='bottom',   # centred on the axis
                        fontsize=8.5, color='k', bbox=dict(facecolor='white', edgecolor='none', pad=0.3), zorder=4)
    ax.axvline(0, color='#8a877f', lw=1, ls='--', zorder=0)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[2] for r in rows], fontsize=10, linespacing=1.0)
    ax.set_ylim(len(rows) - 0.6, -0.75 if a.annotate else -0.45)
    ax.set_xlim(-m, m); ax.set_xlabel('Case − control (SD)'); ax.tick_params(axis='y', length=0)
    name = f'fig5d_effects_sd{"_annot" if a.annotate else ""}{"_" + a.sex if a.sex else ""}'
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(a.dir, f'{name}.{ext}'), dpi=300)
    print('saved', os.path.join(a.dir, f'{name}.png'), 'pseudotime SD', round(sd, 3))


if __name__ == '__main__':
    main()
