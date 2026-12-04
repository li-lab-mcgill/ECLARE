"""
Summary tables of the Fig. 5d / 5e / 5g case - control results (2026-12-04, user request), as PNG + CSV:
  1. fig5_results_robust      pre-specified analyses on all donors, adjusted for age, PMI, pH (+ late-fusion meta-analysis of the
                              two sexes for EGR1: inverse-variance fixed effect of the per-sex estimates; no pooled-sex model)
  2. fig5_results_descriptive fragile analyses (unadjusted, donor subsets, single branches, single clusters) for descriptive use
Corrections: Bonferroni over the two sexes (x 2); Benjamini-Hochberg within a panel for per-cluster tests (cluster_tests.csv).
Reads <dir>/tier3.csv, <dir>/tiers/tier2.csv, <dir>/cluster_tests.csv.
  python fig5_results_tables.py [--dir <fig5_final variant>]  -> <dir>/fig5_results_{robust,descriptive}.{png,pdf,csv}
"""
import os, argparse
os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import norm, chi2, t as tdist

DIR = os.path.join(os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs'), 'downstream', 'dev_mdd', 'branch',
                   'fig5_final', 'Lw01e8s0_off', 'joint9_r0.113')
SEX = {'female': 'Female', 'male': 'Male'}


def fp(p):
    return '' if p is None or (isinstance(p, float) and np.isnan(p)) else ('< 0.001' if p < 0.001 else f'{p:.3f}' if p < 0.1 else f'{p:.2f}')


def num(v):
    return (f'{v:+.3f}' if abs(v) < 0.01 else f'{v:+.2f}').replace('-', '−')


def ci(e, lo, hi):
    return f'{num(e)} ({num(lo)}, {num(hi)})'


def meta(e, se):
    e, se = np.asarray(e, float), np.asarray(se, float); w = 1 / se ** 2
    m = (w * e).sum() / w.sum(); s = w.sum() ** -0.5; q = (w * (e - m) ** 2).sum()
    return m, m - 1.96 * s, m + 1.96 * s, 2 * norm.sf(abs(m / s)), chi2.sf(q, 1)


def ols_se(lo, hi, n, k=5):
    return (hi - lo) / 2 / tdist.ppf(0.975, n - k)


def build(d):
    t3 = pd.read_csv(os.path.join(d, 'tier3.csv')); t2 = pd.read_csv(os.path.join(d, 'tiers', 'tier2.csv'))
    ct = pd.read_csv(os.path.join(d, 'cluster_tests.csv'), dtype={'leiden': str})
    g3 = lambda o, m, s: t3[(t3.outcome == o) & (t3.model == m) & (t3.sex == s)].iloc[0]
    g2 = lambda o, a, s: t2[(t2.outcome == o) & (t2.analysis == a) & (t2.sex == s)].iloc[0]
    rob, des = [], []

    ## 1. robust ---------------------------------------------------------------------------------------------------------
    for panel, o, m, out, unit in [('5d, 5g', 'fig5g_egr1', 'RNA-only LMM + age + PMI + pH', 'EGR1 eRegulon score', 'SD'),
                                   ('5d, 5e', 'fig5e_pseudotime', 'joint LMM + age + PMI + pH', 'Ordinal pseudotime', 'pseudotime')]:
        rr = []
        for s in ['female', 'male']:
            r = g3(o, m, s); rr.append(r)
            n2 = g2('fig5g_egr1_rna_only' if o == 'fig5g_egr1' else o, 'primary: composite, all donors', s)
            assert int(n2.n_case + n2.n_control) == int(r.n_donors)
            rob.append(dict(Panel=panel, Outcome=f'{out} ({unit})', Sex=SEX[s], Analysis='Mixed model on nuclei; + age, PMI, pH',
                            Donors=f'{int(n2.n_case)} / {int(n2.n_control)}', NC=(int(n2.n_case), int(n2.n_control)), Effect=ci(r.effect, r.ci_low, r.ci_high), p=r.p, p_corr=min(1, 2 * r.p),
                            Correction='Bonferroni, 2 sexes'))
        if o == 'fig5g_egr1':
            mm = meta([r.effect for r in rr], [r.se for r in rr])
            rob.append(dict(Panel=panel, Outcome=f'{out} ({unit})', Sex='Both (meta)',
                            Analysis=f'Meta-analysis of the two rows above (fixed effect; sex heterogeneity p = {mm[4]:.2f})',
                            Donors=' / '.join(str(sum(x['NC'][k] for x in rob[-2:])) for k in (0, 1)), Effect=ci(*mm[:3]), p=mm[3], p_corr=np.nan,
                            Correction='single test'))
    for panel, o, out, unit in [('5g', 'fig5g_egr1_rna_only', 'EGR1 eRegulon score', 'score units'),
                                ('5e', 'fig5e_pseudotime', 'Ordinal pseudotime', 'pseudotime')]:
        rr = []
        for s in ['female', 'male']:
            r = g2(o, 'composite + age + PMI + pH (donor OLS)', s); rr.append(r)
            rob.append(dict(Panel=panel, Outcome=f'{out} ({unit})', Sex=SEX[s], Analysis='Donor averages, OLS; + age, PMI, pH',
                            Donors=f'{int(r.n_case)} / {int(r.n_control)}', Effect=ci(r.effect, r.ci_low, r.ci_high), p=r.p,
                            p_corr=min(1, 2 * r.p), Correction='Bonferroni, 2 sexes'))
        if o.startswith('fig5g'):
            se = [ols_se(r.ci_low, r.ci_high, int(r.n_case + r.n_control)) for r in rr]
            mm = meta([r.effect for r in rr], se)
            rob.append(dict(Panel=panel, Outcome=f'{out} ({unit})', Sex='Both (meta)',
                            Analysis=f'Meta-analysis of the two rows above (fixed effect; sex heterogeneity p = {mm[4]:.2f})',
                            Donors=f'{sum(int(r.n_case) for r in rr)} / {sum(int(r.n_control) for r in rr)}', Effect=ci(*mm[:3]),
                            p=mm[3], p_corr=np.nan, Correction='single test'))

    ## 2. descriptive ----------------------------------------------------------------------------------------------------
    for panel, o, a, out, unit, lab in [
            ('5g', 'fig5g_egr1_rna_only', 'primary: composite, all donors', 'EGR1 eRegulon score', 'score units', 'Donor averages, both branches; no covariates'),
            ('5g', 'fig5g_egr1_rna_only', 'component L23_RNA', 'EGR1 eRegulon score', 'score units', 'Donor averages, L23 branch only; no covariates'),
            ('5g', 'fig5g_egr1_rna_only', 'component L46_RNA', 'EGR1 eRegulon score', 'score units', 'Donor averages, L46 branch only; no covariates'),
            ('5e', 'fig5e_pseudotime', 'composite, complete donors (4 components)', 'Ordinal pseudotime', 'pseudotime',
             'Donor averages, only donors with all 4 branch × modality groups; no covariates')]:
        rr = [g2(o, a, s) for s in ['female', 'male']]
        for s, r in zip(['female', 'male'], rr):
            des.append(dict(Panel=panel, Outcome=f'{out} ({unit})', Sex=SEX[s], Analysis=lab, Donors=f'{int(r.n_case)} / {int(r.n_control)}',
                            Effect=ci(r.effect, r.ci_low, r.ci_high), p=r.p, p_corr=min(1, 2 * r.p), Correction='Bonferroni, 2 sexes'))
    rr = [g2('fig5e_pseudotime', 'primary: composite, all donors', s) for s in ['female', 'male']]
    des.append(dict(Panel='5e', Outcome='Ordinal pseudotime (pseudotime)', Sex='Female',
                    Analysis='Same, all donors (comparison for the row above)',
                    Donors=f'{int(rr[0].n_case)} / {int(rr[0].n_control)}', Effect=ci(rr[0].effect, rr[0].ci_low, rr[0].ci_high),
                    p=rr[0].p, p_corr=min(1, 2 * rr[0].p), Correction='Bonferroni, 2 sexes'))
    fe = ct[(ct.figure == 'fig5e') & (ct.sex == 'female')]
    des.append(dict(Panel='5e', Outcome='Ordinal pseudotime (pseudotime)', Sex='Female', Analysis='Sign of the per-cluster estimates (9 clusters × 2 modalities)',
                    Donors='', Effect=f'{int((fe.effect > 0).sum())} of {len(fe)} positive (later in cases)', p=np.nan, p_corr=np.nan,
                    Correction='no test (clusters share donors)'))
    step = lambda s: 'root' if s == '0' else f'{s.split("_")[1]}, step {s.split("_")[0]}'
    hits = ct[ct.p < 0.05].sort_values(['figure', 'sex', 'p'])
    for _, r in hits.iterrows():
        sd = r.figure == 'fig5g' and r.modality == 'RNA'
        des.append(dict(Panel=r.figure.replace('fig', ''), Outcome='EGR1 eRegulon score' + (' (SD)' if sd else ' (ATAC, region-based)') if r.figure == 'fig5g' else 'Ordinal pseudotime (pseudotime)',
                        Sex=SEX[r.sex], Analysis=f'Single cluster {r.leiden} ({step(r.step)}), {r.modality} nuclei; donor level',
                        Donors=str(r.n_donors), Effect=num(r.effect) if abs(r.effect) >= 0.01 else f'{r.effect:+.4f}'.replace('-', '−'), p=r.p, p_corr=r.bh_within_panel,
                        Correction='Benjamini–Hochberg, 9 clusters'))
    return pd.DataFrame(rob), pd.DataFrame(des)


def draw(df, title, note, path):
    import textwrap
    cols = ['Panel', 'Outcome', 'Sex', 'Analysis', 'Donors', 'Effect', 'p', 'p_corr', 'Correction']
    head = ['Panel', 'Outcome (units)', 'Sex', 'Analysis', 'Donors\n(case / control)', 'Case − control\n(95% CI)', 'p\n(nominal)',
            'p\n(corrected)', 'Correction']
    width = np.array([0.045, 0.14, 0.075, 0.30, 0.085, 0.15, 0.065, 0.075, 0.13]); width = width / width.sum()
    wrapc = dict(Outcome=22, Sex=12, Analysis=52, Effect=30, Correction=20)
    cells = []
    for _, r in df.iterrows():
        row = []
        for c in cols:
            v = (fp(r[c]) or '—') if c in ('p', 'p_corr') else str(r[c] if pd.notna(r[c]) else '')
            row.append('\n'.join(textwrap.wrap(v, wrapc[c])) if c in wrapc and v else v)
        cells.append(row)
    lines = [2] + [max(x.count('\n') + 1 for x in row) for row in cells]
    unit = 0.24; fig_h = unit * (sum(lines) + 1.6 * len(lines)) + 1.2
    fig = plt.figure(figsize=(16, fig_h)); ax = fig.add_axes([0.01, 0.9 / fig_h, 0.98, 1 - 1.5 / fig_h]); ax.axis('off')
    tab = ax.table(cellText=cells, colLabels=head, colWidths=list(width), bbox=[0, 0, 1, 1], cellLoc='left', colLoc='left')
    tab.auto_set_font_size(False); tab.set_fontsize(9.5)
    tot = sum(l + 1.6 for l in lines)
    for (i, j), c in tab.get_celld().items():
        c.set_height((lines[i] + 1.6) / tot); c.set_edgecolor('#d9d7d0'); c.set_linewidth(0.6); c.PAD = 0.04
        c.get_text().set_linespacing(1.25)
        if i == 0:
            c.set_text_props(weight='bold'); c.set_facecolor('#efede6'); continue
        r = df.iloc[i - 1]
        if j in (6, 7):
            v = r['p'] if j == 6 else r['p_corr']
            if pd.notna(v) and v < 0.05:
                c.set_text_props(weight='bold')
        if str(r['Sex']).startswith('Both'):
            c.set_facecolor('#f4f1e8')
    fig.text(0.01, 1 - 0.25 / fig_h, title, fontsize=13, weight='bold', va='top')
    fig.text(0.01, 0.75 / fig_h, '\n'.join(textwrap.wrap(note, 210)), fontsize=8.8, color='#55534d', va='top')
    fig.savefig(path + '.png', dpi=200); fig.savefig(path + '.pdf'); plt.close(fig)
    df.drop(columns=['NC'], errors='ignore').to_csv(path + '.csv', index=False)
    print('saved', path + '.png')


def main():
    a = argparse.ArgumentParser(); a.add_argument('--dir', default=DIR); a = a.parse_args()
    rob, des = build(a.dir)
    draw(rob, 'Fig. 5d, 5e, 5g: robust analyses (pre-specified, all donors, adjusted for age, PMI and pH)',
         'Each sex is modelled separately. Mixed model: nucleus-level LMM with donor random effects (5e: RNA + ATAC nuclei, donor x modality '
         'random effect; 5g: RNA nuclei, EGR1 score z-scored). Donor averages: cluster-adjusted donor means averaged over the L23 and L46 '
         'branches. Meta-analysis: inverse-variance fixed effect of the per-sex estimates (late fusion; no pooled-sex model). '
         'Bold: p < 0.05.', os.path.join(a.dir, 'fig5_results_robust'))
    draw(des, 'Fig. 5d, 5e, 5g: fragile analyses (descriptive use only)',
         'Fragile because unadjusted for PMI and pH, restricted to a donor subset, a single branch or a single cluster, or uncorrected across '
         'branches / clusters. Per-cluster rows: all cluster x modality tests with nominal p < 0.05; corrected p = Benjamini-Hochberg within '
         'the panel (sex x modality). 5g ATAC rows use the region-based score (different scale). Bold: p < 0.05.',
         os.path.join(a.dir, 'fig5_results_descriptive'))


if __name__ == '__main__':
    main()
