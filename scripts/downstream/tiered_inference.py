"""
donor-level inference: three-tier inference for the female case-control shifts of Fig. 5e (ordinal pseudotime) and Fig. 5g (EGR1 eRegulon
cell score). The specification below was fixed before this script was first run . It comes after the option
analyses of dev_mdd_stats.py, so the pooled test is a secondary, post hoc global analysis.

Units are donors. Components c = branch (L23, L46: the Leiden clusters of the published paths, the root cluster in both) x
modality (RNA, ATAC nuclei; the two cohorts share donor ids).
Cluster adjustment: residual = value - mean of its (sex, modality, cluster) cell over nuclei; donor component = mean
residual of the donor's nuclei in the component (the G_pseudobulk value of dev_mdd_stats.py).
Composite S_d = equal-weight mean of the donor's available components, in raw units: ordinal pseudotime units for 5e,
the published score for 5g (RNA rows carry gene-based and ATAC rows region-based AUC, pooled as in the figure).

Tier 1 (descriptive): per cluster x modality case - control differences of nucleus means (as plotted) and of donor means;
  sign counts; per-component Hedges' g; nucleus- vs donor-weighted composite effect; leave-one-donor-out range; nuclei per
  donor; correlation of a donor's RNA and ATAC components.
Tier 2 (primary, per sex): Welch t-test of S_d, cases vs controls, two-sided, 95% CI; Hedges' g; P(S_case > S_control).
  Robustness: donor-label permutation (100,000 draws, statistic = difference in means; a donor's components stay together),
  stratified donor bootstrap CI, complete donors (all 4 components), >= 10 nuclei per component.
  Holm over the two sexes; sex x case interaction (donor level, Freedman-Lane permutation).
Tier 3 (rigorous, per sex): nucleus-level LMM  y ~ case + C(modality x cluster) + age + PMI + pH + (1 | donor)
  + (1 | donor:modality), all nuclei of both branches; Holm over the two sexes; sex x case interaction on all nuclei
  (sex-specific cluster baselines). Donor-level counterpart: OLS S_d ~ case + age + PMI + pH, Freedman-Lane permutation p.
  For 5g the two modalities are on different scales (ATAC rows ~40x less variable), so the joint LMM uses per-modality
  z-scores, and the RNA-only LMM is added.

  python tiered_inference.py  -> $OUTPATH/downstream/dev_mdd/stats/tiers/{tier1_*.csv, tier2.csv, tier3.csv, donors_*.csv, *.png}
"""
import os
import sys
import warnings

os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['MKL_THREADING_LAYER'] = 'GNU'
os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.stats import t as tdist, ttest_ind, mannwhitneyu, pearsonr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env
from dev_mdd_stats import target_obs, egr1_obs, fit_lmm, hedges_g, ci_row, EGR1_PATHS, SCOPES

N_PERM = 100_000
N_BOOT = 10_000
COMPONENTS = [('L23', 'RNA'), ('L23', 'ATAC'), ('L46', 'RNA'), ('L46', 'ATAC')]


def holm(p):
    from statsmodels.stats.multitest import multipletests
    return multipletests(np.asarray(p, float), method='holm')[1]


## ----------------------------------------------------------------------------------------------- donor components

def donor_components(o, paths, value):
    o = o.copy()
    o['res'] = o[value] - o.groupby(['Sex', 'modality', 'leiden'])[value].transform('mean')
    parts = []
    for br, path in paths.items():
        d = o[o.leiden.isin(path)]
        g = d.groupby(['donor', 'modality']).agg(res=('res', 'mean'), n=('res', 'size')).reset_index()
        parts.append(g.assign(branch=br))
    comp = pd.concat(parts)
    meta = o.groupby('donor').agg(sex=('Sex', 'first'), n_sex=('Sex', 'nunique'), case=('case', 'first'),
                                  age=('age', 'first'), pmi=('pmi', 'first'), ph=('ph', 'first'), n_nuclei=('res', 'size'))
    assert (meta['n_sex'] == 1).all(), 'donor with two sexes'
    wide = comp.pivot_table(index='donor', columns=['branch', 'modality'], values='res')
    nn = comp.pivot_table(index='donor', columns=['branch', 'modality'], values='n')
    wide = wide.reindex(columns=pd.MultiIndex.from_tuples(COMPONENTS)); nn = nn.reindex(columns=wide.columns)
    wide.columns = [f'{b}_{m}' for b, m in wide.columns]; nn.columns = [f'n_{c}' for c in wide.columns]
    dm = meta.drop(columns='n_sex').join(wide).join(nn)
    cols = [f'{b}_{m}' for b, m in COMPONENTS]
    dm['S'] = dm[cols].mean(1)
    dm['n_components'] = dm[cols].notna().sum(1)
    dm['S_min10'] = dm[cols].where(dm[[f'n_{c}' for c in cols]].values >= 10).mean(1)
    return dm, o, cols


## ----------------------------------------------------------------------------------------------- tests

def welch(x1, x0):
    x1, x0 = np.asarray(x1, float), np.asarray(x0, float)
    n1, n0 = len(x1), len(x0); v1, v0 = x1.var(ddof=1) / n1, x0.var(ddof=1) / n0
    se = np.sqrt(v1 + v0); df = (v1 + v0) ** 2 / (v1 ** 2 / (n1 - 1) + v0 ** 2 / (n0 - 1))
    eff = x1.mean() - x0.mean(); q = tdist.ppf(0.975, df)
    return dict(effect=eff, ci_low=eff - q * se, ci_high=eff + q * se, p=2 * tdist.sf(abs(eff / se), df), df=df)


def perm_diff(y, case, n=N_PERM, seed=0):
    rng = np.random.default_rng(seed); y = np.asarray(y, float); case = np.asarray(case, int)
    obs = y[case == 1].mean() - y[case == 0].mean()
    k = case.sum(); tot = y.sum()
    P = np.argsort(rng.random((n, len(y))), axis=1)[:, :k]
    s1 = y[P].sum(1); null = s1 / k - (tot - s1) / (len(y) - k)
    return float((1 + (np.abs(null) >= abs(obs) - 1e-12).sum()) / (n + 1))


def boot_ci(y, case, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed); y = np.asarray(y, float); case = np.asarray(case, int)
    y1, y0 = y[case == 1], y[case == 0]
    b = rng.choice(y1, (n, len(y1))).mean(1) - rng.choice(y0, (n, len(y0))).mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def freedman_lane(df, y, term, reduced, full, n=N_PERM // 10, seed=0):
    """OLS t of `term` with a Freedman-Lane permutation p (residuals of the reduced model permuted across donors)."""
    import patsy
    yv = df[y].values.astype(float)
    Xr = np.asarray(patsy.dmatrix(reduced, df)); Xf = patsy.dmatrices(f'{y} ~ {full}', df, return_type='dataframe')[1]
    j = list(Xf.columns).index(term); Xf = Xf.values
    def tstat(v):
        beta, *_ = np.linalg.lstsq(Xf, v, rcond=None); e = v - Xf @ beta
        s2 = e @ e / (len(v) - Xf.shape[1]); cov = s2 * np.linalg.inv(Xf.T @ Xf)
        return beta[j], beta[j] / np.sqrt(cov[j, j]), np.sqrt(cov[j, j])
    b_obs, t_obs, se = tstat(yv)
    br, *_ = np.linalg.lstsq(Xr, yv, rcond=None); fit = Xr @ br; e = yv - fit
    rng = np.random.default_rng(seed)
    tn = np.array([tstat(fit + rng.permutation(e))[1] for _ in range(n)])
    dfree = len(yv) - Xf.shape[1]; q = tdist.ppf(0.975, dfree)
    return dict(effect=float(b_obs), ci_low=float(b_obs - q * se), ci_high=float(b_obs + q * se),
                p=float(2 * tdist.sf(abs(t_obs), dfree)), p_perm=float((1 + (np.abs(tn) >= abs(t_obs)).sum()) / (n + 1)))


def tier2(dm, cols):
    rows = []
    for sex in ['female', 'male']:
        x = dm[dm.sex == sex]
        for name, col, sub in [('primary: composite, all donors', 'S', x),
                               ('composite, complete donors (4 components)', 'S', x[x.n_components == 4]),
                               ('composite, components with >= 10 nuclei', 'S_min10', x)]:
            z = sub.dropna(subset=[col])
            y1, y0 = z.loc[z.case == 1, col], z.loc[z.case == 0, col]
            if min(len(y1), len(y0)) < 3:
                continue
            w = welch(y1, y0); lo, hi = boot_ci(z[col], z['case'])
            rows.append(dict(sex=sex, analysis=name, n_case=len(y1), n_control=len(y0), **w, p_perm=perm_diff(z[col], z['case']),
                             boot_ci_low=lo, boot_ci_high=hi, hedges_g=hedges_g(y1.values, y0.values),
                             p_superiority=mannwhitneyu(y1, y0).statistic / (len(y1) * len(y0)),
                             mw_p=mannwhitneyu(y1, y0).pvalue))
        ## precision covariate (age) and full covariates, donor level
        z = x.dropna(subset=['S', 'age', 'pmi', 'ph'])
        for name, red, full in [('composite + age (donor OLS)', '1 + age', 'case + age'),
                                ('composite + age + PMI + pH (donor OLS)', '1 + age + pmi + ph', 'case + age + pmi + ph')]:
            rows.append(dict(sex=sex, analysis=name, n_case=int(z.case.sum()), n_control=int((z.case == 0).sum()),
                             **freedman_lane(z, 'S', 'case', red, full)))
        ## components (supplementary)
        for c in cols:
            z = x.dropna(subset=[c]); y1, y0 = z.loc[z.case == 1, c], z.loc[z.case == 0, c]
            if min(len(y1), len(y0)) < 3:
                continue
            rows.append(dict(sex=sex, analysis=f'component {c}', n_case=len(y1), n_control=len(y0), **welch(y1, y0),
                             hedges_g=hedges_g(y1.values, y0.values), p_perm=perm_diff(z[c], z['case'], n=20_000)))
    res = pd.DataFrame(rows)
    prim = res['analysis'].str.startswith('primary')
    res.loc[prim, 'p_holm_sexes'] = holm(res.loc[prim, 'p'])
    res.loc[prim, 'p_perm_holm_sexes'] = holm(res.loc[prim, 'p_perm'])
    comp = res['analysis'].str.startswith('component')
    from dev_mdd_stats import bh
    res.loc[comp, 'fdr_components'] = bh(res.loc[comp, 'p'])
    ## sex x case interaction, donor level
    z = dm.dropna(subset=['S']).assign(fem=lambda d: (d.sex == 'female').astype(int))
    r = freedman_lane(z, 'S', 'case:fem', '1 + case + fem', 'case * fem')
    res = pd.concat([res, pd.DataFrame([dict(sex='female - male', analysis='sex x case interaction (donor level)', **r)])])
    zc = z.dropna(subset=['age', 'pmi', 'ph'])
    r = freedman_lane(zc, 'S', 'case:fem', '1 + case + fem + age + pmi + ph', 'case * fem + age + pmi + ph')
    res = pd.concat([res, pd.DataFrame([dict(sex='female - male', analysis='sex x case interaction + age + PMI + pH (donor level)', **r)])])
    return res


def tier1(o, dm, cols, paths, value, pooled_label=None):
    """Cluster-level descriptives (as plotted) and donor diagnostics."""
    rows = []
    for sex in ['female', 'male']:
        for mod in ['RNA', 'ATAC'] + (['pooled'] if pooled_label else []):
            d = o[(o.Sex == sex) & ((o.modality == mod) if mod != 'pooled' else True)]
            for cl in sorted(set(sum(paths.values(), [])), key=str):
                x = d[d.leiden == cl]
                if x.case.nunique() < 2:
                    continue
                nuc = x.loc[x.case == 1, value].mean() - x.loc[x.case == 0, value].mean()
                dmc = x.groupby('donor').agg(v=(value, 'mean'), case=('case', 'first'))
                don = dmc.loc[dmc.case == 1, 'v'].mean() - dmc.loc[dmc.case == 0, 'v'].mean()
                rows.append(dict(sex=sex, modality=mod, leiden=cl, n_nuclei=len(x), n_donors=len(dmc),
                                 diff_nucleus_means=nuc, diff_donor_means=don))
    cl = pd.DataFrame(rows)
    sign = cl.groupby(['sex', 'modality']).agg(n=('leiden', 'size'),
                                                nucleus_pos=('diff_nucleus_means', lambda v: int((v > 0).sum())),
                                                donor_pos=('diff_donor_means', lambda v: int((v > 0).sum()))).reset_index()
    diag = []
    for sex in ['female', 'male']:
        x = dm[dm.sex == sex].dropna(subset=['S']); os_ = o[o.Sex == sex]
        ## nucleus-weighted composite: per component, case - control difference of nucleus means of residuals
        nw = []
        for br, mod in COMPONENTS:
            z = os_[os_.leiden.isin(paths[br]) & (os_.modality == mod)]
            nw.append(z.loc[z.case == 1, 'res'].mean() - z.loc[z.case == 0, 'res'].mean())
        loo = []
        for dn in x.index:
            z = x.drop(dn); w = welch(z.loc[z.case == 1, 'S'], z.loc[z.case == 0, 'S'])
            loo.append((dn, w['effect'], w['p']))
        loo = pd.DataFrame(loo, columns=['donor', 'effect', 'p']).set_index('donor')
        full = welch(x.loc[x.case == 1, 'S'], x.loc[x.case == 0, 'S'])['effect']
        infl = (loo['effect'] - full).abs().idxmax()
        nuc = x.groupby('case')['n_nuclei'].agg(['median', 'min', 'max', 'sum'])
        top_share = {c: float(x.loc[x.case == c, 'n_nuclei'].nlargest(3).sum() / x.loc[x.case == c, 'n_nuclei'].sum()) for c in (0, 1)}
        rna_atac = [pearsonr(*x[[f'{b}_RNA', f'{b}_ATAC']].dropna().values.T)[0] for b in ['L23', 'L46']]
        l23_l46 = [pearsonr(*x[[f'L23_{m}', f'L46_{m}']].dropna().values.T)[0] for m in ['RNA', 'ATAC']]
        age = welch(x.loc[x.case == 1, 'age'].dropna(), x.loc[x.case == 0, 'age'].dropna())
        diag.append(dict(sex=sex, n_case=int(x.case.sum()), n_control=int((x.case == 0).sum()),
                         effect_donor_weighted=full, effect_nucleus_weighted=float(np.mean(nw)),
                         loo_effect_min=loo['effect'].min(), loo_effect_max=loo['effect'].max(), loo_p_min=loo['p'].min(),
                         loo_p_max=loo['p'].max(), most_influential_donor=infl, most_influential_case=int(x.loc[infl, 'case']),
                         most_influential_n_nuclei=int(x.loc[infl, 'n_nuclei']),
                         nuclei_per_donor_median_case=nuc.loc[1, 'median'], nuclei_per_donor_median_control=nuc.loc[0, 'median'],
                         nuclei_per_donor_range=f"{int(x.n_nuclei.min())}-{int(x.n_nuclei.max())}",
                         top3_donor_share_case=top_share[1], top3_donor_share_control=top_share[0],
                         r_rna_atac_L23=rna_atac[0], r_rna_atac_L46=rna_atac[1], r_L23_L46_RNA=l23_l46[0], r_L23_L46_ATAC=l23_l46[1],
                         age_case_minus_control=age['effect'], age_p=age['p'],
                         age_mean_case=x.loc[x.case == 1, 'age'].mean(), age_mean_control=x.loc[x.case == 0, 'age'].mean()))
    return cl, sign, pd.DataFrame(diag)


def tier3(o, value, label, rna_only=False):
    rows = []
    d0 = o.dropna(subset=['age_z', 'pmi_z', 'ph_z']).copy()
    d0['ml'] = d0['modality'] + '_' + d0['leiden']
    specs = [('joint LMM + age + PMI + pH', d0, 'y ~ case + age_z + pmi_z + ph_z + C(ml)', {'mod': '0 + C(modality)'}),
             ('joint LMM (no covariates)', d0, 'y ~ case + C(ml)', {'mod': '0 + C(modality)'})]
    if rna_only:
        r = d0[d0.modality == 'RNA']
        specs += [('RNA-only LMM + age + PMI + pH', r, 'y ~ case + age_z + pmi_z + ph_z + C(leiden)', None)]
    for name, d, f, vc in specs:
        for sex in ['female', 'male']:
            x = d[d.Sex == sex].assign(y=lambda z: z[value])
            fit, icc = fit_lmm(f, x, vc=vc)
            rows.append(dict(outcome=label, model=name, sex=sex, n_nuclei=len(x), n_donors=x.donor.nunique(),
                             **ci_row(float(fit.params['case']), float(fit.bse['case'])), icc=icc, converged=bool(fit.converged)))
            print(label, name, sex, f"{fit.params['case']:.3g} p={fit.pvalues['case']:.3g}", flush=True)
    res = pd.DataFrame(rows)
    res['p_holm_sexes'] = res.groupby('model')['p'].transform(lambda p: holm(p))
    ## sex x case interaction on all nuclei
    x = d0.assign(y=d0[value], fem=(d0.Sex == 'female').astype(int), cell=d0['Sex'] + '_' + d0['ml'])
    fit, _ = fit_lmm('y ~ case + case:fem + age_z + pmi_z + ph_z + C(cell)', x, vc={'mod': '0 + C(modality)'})
    res = pd.concat([res, pd.DataFrame([dict(outcome=label, model='joint LMM + age + PMI + pH, sex x case interaction', sex='female - male',
                                             n_nuclei=len(x), n_donors=x.donor.nunique(),
                                             **ci_row(float(fit.params['case:fem']), float(fit.bse['case:fem'])))])])
    return res


## ----------------------------------------------------------------------------------------------- Tier 2, as the formula
## Delta = 1/4 sum_c Delta_c, the mean of the four component-wise donor-level case - control differences (each Delta_c over the
## donors that have component c). Added after the first run showed that 12 female donors have nuclei in one modality only in the
## Fig. 5 subset, which the per-donor composite S_d handles differently (it averages a donor's available components).
## Inference: case labels permuted across the donors of a sex (a donor's components move together), stratified donor bootstrap.
## Age-adjusted variant: Delta_c = OLS coefficient of case in  component ~ case + age;  same permutation of case labels
## (case and age are balanced in both sexes, so permuting the labels of the adjusted statistic is appropriate).

def _comp_avg(dm, cols, case, adjust):
    out = []
    for c in cols:
        ok = dm[c].notna().values
        y = dm[c].values[ok]; k = case[ok]
        if adjust:
            X = np.column_stack([np.ones(ok.sum()), k, dm['age'].values[ok]])
            out.append(np.linalg.lstsq(X, y, rcond=None)[0][1])
        else:
            out.append(y[k == 1].mean() - y[k == 0].mean())
    return float(np.mean(out)), out


def component_average(dm, cols, n=20_000, seed=0):
    rows = []
    for sex in ['female', 'male']:
        for adjust in [False, True]:
            x = dm[dm.sex == sex].dropna(subset=['age'] if adjust else [])
            x = x[x[cols].notna().any(axis=1)]
            case = x['case'].values.astype(int)
            est, per = _comp_avg(x, cols, case, adjust)
            rng = np.random.default_rng(seed)
            null = np.array([_comp_avg(x, cols, rng.permutation(case), adjust)[0] for _ in range(n)])
            i1, i0 = np.where(case == 1)[0], np.where(case == 0)[0]
            bs = []
            for _ in range(2000):
                idx = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
                bs.append(_comp_avg(x.iloc[idx], cols, case[idx], adjust)[0])
            rows.append(dict(sex=sex, analysis='mean of component differences' + (' + age' if adjust else ''),
                             n_case=int(case.sum()), n_control=int((case == 0).sum()), effect=est,
                             boot_ci_low=float(np.percentile(bs, 2.5)), boot_ci_high=float(np.percentile(bs, 97.5)),
                             boot_se=float(np.std(bs, ddof=1)), p_perm=float((1 + (np.abs(null) >= abs(est) - 1e-12).sum()) / (n + 1)),
                             p_perm_one_sided=float((1 + (np.sign(est) * null >= abs(est) - 1e-12).sum()) / (n + 1)),
                             **{f'delta_{c}': v for c, v in zip(cols, per)}))
    res = pd.DataFrame(rows)
    res['p_perm_holm_sexes'] = res.groupby('analysis')['p_perm'].transform(lambda p: holm(p))
    return res


## ----------------------------------------------------------------------------------------------- figure

def donor_figure(dm, cols, t2, ylabel, title, path):
    import matplotlib.pyplot as plt
    C = {0: '#2a78d6', 1: '#eb6834'}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={'width_ratios': [2, 4]})
    rng = np.random.default_rng(0)
    def strip(ax, groups, labels):
        for i, (y, case, n) in enumerate(groups):
            xs = i + rng.uniform(-0.12, 0.12, len(y))
            ax.scatter(xs, y, s=8 + 0.25 * np.asarray(n), color=C[case], alpha=0.75, edgecolor='#fcfcfb', linewidth=0.8, zorder=3)
            if len(y) > 1:
                m = np.mean(y); h = tdist.ppf(0.975, len(y) - 1) * np.std(y, ddof=1) / np.sqrt(len(y))
                ax.errorbar(i + 0.3, m, yerr=h, fmt='o', color='#0b0b0b', ms=4, lw=1.5, capsize=0, zorder=4)
        ax.axhline(0, color='#898781', lw=0.8, zorder=1)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=9)
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
    g = []
    for sex in ['female', 'male']:
        for case in (0, 1):
            z = dm[(dm.sex == sex) & (dm.case == case)].dropna(subset=['S'])
            g.append((z['S'].values, case, z['n_nuclei'].values))
    strip(axes[0], g, ['F ctrl', 'F MDD', 'M ctrl', 'M MDD'])
    p = t2[t2.analysis.str.startswith('primary')].set_index('sex')
    axes[0].set_title(f"composite (equal-weight mean of 4)\nF: Welch p={p.loc['female', 'p']:.3f}, perm p={p.loc['female', 'p_perm']:.3f}"
                      f"\nM: Welch p={p.loc['male', 'p']:.3f}", fontsize=9, loc='left')
    axes[0].set_ylabel(ylabel)
    g, labels = [], []
    f = dm[dm.sex == 'female']
    for c in cols:
        for case in (0, 1):
            z = f[f.case == case].dropna(subset=[c])
            g.append((z[c].values, case, z[f'n_{c}'].values))
            labels.append(c.replace('_', '\n') + ('\nMDD' if case else '\nctrl'))
    strip(axes[1], g, labels)
    axes[1].set_title('female donors, per component (cluster-adjusted donor mean)', fontsize=9, loc='left')
    from matplotlib.lines import Line2D
    axes[1].legend(handles=[Line2D([], [], marker='o', ls='', color=C[0], label='control donor'),
                            Line2D([], [], marker='o', ls='', color=C[1], label='MDD donor'),
                            Line2D([], [], marker='o', ls='', color='#0b0b0b', label='mean, 95% CI')],
                   fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(title + '  (point area ~ nuclei per donor)', fontsize=10, x=0.01, ha='left')
    fig.tight_layout(); fig.savefig(path, dpi=150, facecolor='#fcfcfb'); plt.close(fig)


## ----------------------------------------------------------------------------------------------- main

def run(name, o, paths, value, ylabel, title, out, lmm_value, rna_only=False, pooled=False):
    dm, o_res, cols = donor_components(o, paths, value)
    dm.to_csv(os.path.join(out, f'donors_{name}.csv'))
    cl, sign, diag = tier1(o_res, dm, cols, paths, value, pooled_label=pooled)
    cl.to_csv(os.path.join(out, f'tier1_clusters_{name}.csv'), index=False)
    sign.to_csv(os.path.join(out, f'tier1_signs_{name}.csv'), index=False)
    diag.to_csv(os.path.join(out, f'tier1_donors_{name}.csv'), index=False)
    t2 = tier2(dm, cols); t2.insert(0, 'outcome', name)
    donor_figure(dm, cols, t2, ylabel, title, os.path.join(out, f'donors_{name}.png'))
    t3 = tier3(o, lmm_value, name, rna_only=rna_only)
    return sign.assign(outcome=name), diag.assign(outcome=name), t2, t3


def main():
    _, outpath, _ = setup_env()
    out = os.path.join(outpath, 'downstream', 'dev_mdd', 'stats', 'tiers'); os.makedirs(out, exist_ok=True)
    pt_paths = {'L23': SCOPES['L23'], 'L46': SCOPES['L46']}
    o = target_obs(); o['modality'] = o['modality'].astype(str)
    o = o[o.leiden.isin(SCOPES['both'])]
    res = [run('fig5e_pseudotime', o, pt_paths, 'pt', 'cluster-adjusted ordinal pseudotime (donor mean)', 'Fig. 5e',
               out, 'pt')]
    e = egr1_obs()
    e = e[e.leiden.isin(sorted(set(sum(EGR1_PATHS.values(), []))))]
    res.append(run('fig5g_egr1', e, EGR1_PATHS, 'score', 'cluster-adjusted EGR1 score\n(donor mean, published units)', 'Fig. 5g',
                   out, 'score_z', rna_only=True, pooled=True))
    ## 5g sensitivity: composite on per-modality z-scores (equal information weight per modality) and RNA rows only
    dz, _, cz = donor_components(e, EGR1_PATHS, 'score_z')
    t2z = tier2(dz, cz); t2z.insert(0, 'outcome', 'fig5g_egr1_zscored')
    dr, _, cr = donor_components(e[e.modality == 'RNA'], EGR1_PATHS, 'score')
    t2r = tier2(dr, cr); t2r.insert(0, 'outcome', 'fig5g_egr1_rna_only')
    sign = pd.concat([r[0] for r in res]); diag = pd.concat([r[1] for r in res])
    t2 = pd.concat([r[2] for r in res] + [t2z, t2r]); t3 = pd.concat([r[3] for r in res])
    sign.to_csv(os.path.join(out, 'tier1_signs.csv'), index=False); diag.to_csv(os.path.join(out, 'tier1_donors.csv'), index=False)
    t2.to_csv(os.path.join(out, 'tier2.csv'), index=False); t3.to_csv(os.path.join(out, 'tier3.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    f = lambda x: f'{x:.3g}'
    print(sign.to_string()); print(diag.T.to_string())
    print(t2[['outcome', 'sex', 'analysis', 'n_case', 'n_control', 'effect', 'ci_low', 'ci_high', 'p', 'p_perm', 'hedges_g',
              'p_superiority', 'p_holm_sexes']].to_string(float_format=f))
    print(t3.to_string(float_format=f))


def main_component_average():
    """python tiered_inference.py --component_average  (reads donors_*.csv of a full run)"""
    _, outpath, _ = setup_env()
    out = os.path.join(outpath, 'downstream', 'dev_mdd', 'stats', 'tiers')
    cols = [f'{b}_{m}' for b, m in COMPONENTS]
    res = []
    for name in ['fig5e_pseudotime', 'fig5g_egr1']:
        dm = pd.read_csv(os.path.join(out, f'donors_{name}.csv'), index_col=0)
        res.append(component_average(dm, cols).assign(outcome=name))
        ## complete donors only (all four components)
        res.append(component_average(dm[dm.n_components == 4], cols).assign(outcome=name + ' (complete donors)'))
    res = pd.concat(res); res.to_csv(os.path.join(out, 'tier2_component_average.csv'), index=False)
    pd.set_option('display.width', 250)
    print(res.drop(columns=[c for c in res if c.startswith('delta_')]).to_string(float_format=lambda v: f'{v:.3g}'))


if __name__ == '__main__':
    main_component_average() if '--component_average' in sys.argv else main()
