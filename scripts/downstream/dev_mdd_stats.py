"""
donor-level inference / orthogonal validation: donor-aware statistics for the Fig. 5e case-control difference in ordinal pseudotime, and checks that do
not rely on the developmental reference.

Fig. 5e (published, scripts/developmental_post_hoc.py): for each Leiden cluster of a branch (L23, L46), the case - control
difference in mean ordinal pseudotime of MDD ExN nuclei, with standard errors computed from nuclei; branch effect =
inverse-variance weighted mean of the cluster differences (intercept-only WLS, fixed effect, HAC 1 lag), one-sided z-test.

Options, from the published analysis to a fully donor-level one. Each is run per sex x modality x scope (L23, L46, both
branches) and BH-corrected within the option:
  A_published     published estimator and test (one-sided, nucleus-level SE)
  B_two_sided     published estimator, two-sided
  C_donor_boot    published estimator; SE, CI and p from a donor bootstrap (donors resampled within condition)
  D_cluster_se    nucleus-level OLS  pt ~ case + C(leiden),  SE clustered by donor (t with G - 1 df)
  E_lmm           linear mixed model pt ~ case + C(leiden) + (1 | donor)
  F_lmm_cov       E + donor covariates (age, PMI, pH; standardised)
  G_pseudobulk    donor means of the cluster-centred pseudotime, OLS ~ case (equal donor weights)
  H_joint         RNA and ATAC together (the cohorts share donors): pt ~ case + C(modality x leiden) + (1 | donor)
                  + donor x modality variance component
Effect = case - control difference in ordinal pseudotime units (histogram-matched to age, ~years) with 95% CI;
Hedges' g on donor means; ICC and design effect of the nucleus-level analysis.
Cluster level (exploratory, Fig. 5e annotations): per cluster, LMM pt ~ case + (1 | donor); BH over all clusters.

orthogonal validation checks:
  age    donor-mean ordinal pseudotime vs chronological age (all donors; controls only)
  aging  adult aging gene signatures of Brain.GMT, scored per nucleus on all MDD ExN nuclei (exact sex), donor means:
         score ~ age (does the signature track age in this cohort), score ~ case + age + PMI + pH (per sex),
         and correlation with the donor-mean ordinal pseudotime of the Fig. 5 nuclei

  python dev_mdd_stats.py [--n_boot 2000] [--aging]
Outputs: $OUTPATH/downstream/dev_mdd/stats/{branch_tests.csv, cluster_tests.csv, donor_means.csv, age_check.csv, aging_tests.csv}
"""
import os
import sys
import argparse
import warnings

os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['MKL_THREADING_LAYER'] = 'GNU'
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.stats import norm, t as tdist, ttest_ind, spearmanr, pearsonr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env
from dev_mdd import load_reference, hac_test, PUBLISHED_PATHS

SCOPES = {'L23': PUBLISHED_PATHS['L23'], 'L46': PUBLISHED_PATHS['L46'],
          'both': sorted(set(PUBLISHED_PATHS['L23']) | set(PUBLISHED_PATHS['L46']), key=int)}
AGING_TERMS = ['LU_AGING_BRAIN_UP', 'LU_AGING_BRAIN_DN', 'JIANG_AGING_CEREBRAL_CORTEX_UP', 'JIANG_AGING_CEREBRAL_CORTEX_DN',
               'LEE_AGING_NEOCORTEX_UP', 'LEE_AGING_NEOCORTEX_DN']


def bh(p):
    from statsmodels.stats.multitest import multipletests
    p = np.asarray(p, float); out = np.full(p.shape, np.nan); ok = np.isfinite(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method='fdr_bh')[1]
    return out


def donor_covariates():
    """Age, PMI, pH per donor (RNA and ATAC cohorts use the same donor ids)."""
    import anndata
    _, _, datapath = setup_env()
    rows = []
    for m, subj, age, pmi, ph in [('rna', 'OriginalSub', 'Age', 'PMI', 'pH'), ('atac', 'BrainID', 'Age', 'PMI', 'pHValue')]:
        o = anndata.read_h5ad(os.path.join(datapath, 'mdd_data', f'{m}_6816_by_55284_aligned_source_PFC_Zhu.h5ad'), backed='r').obs
        d = o.groupby(subj, observed=True).agg(age=(age, 'first'), pmi=(pmi, 'first'), ph=(ph, 'first')).reset_index()
        d.columns = ['donor', 'age', 'pmi', 'ph']; d['donor'] = d['donor'].astype(str)
        rows.append(d)
    cov = pd.concat(rows).groupby('donor').first()
    for c in ['age', 'pmi', 'ph']:
        cov[c] = pd.to_numeric(cov[c], errors='coerce')
        cov[c + '_z'] = (cov[c] - cov[c].mean()) / cov[c].std()
    return cov


def target_obs():
    ref = load_reference()
    o = ref.obs[ref.obs['source_or_target'] == 'target'].copy()
    o = o[['modality', 'Sex', 'Condition', 'donor', 'leiden', 'ordinal_pseudotime']].rename(columns={'ordinal_pseudotime': 'pt'})
    o['leiden'] = o['leiden'].astype(str); o['donor'] = o['donor'].astype(str)
    o['case'] = (o['Condition'].astype(str).str.lower() == 'case').astype(int)
    cov = donor_covariates()
    return o.join(cov[['age', 'pmi', 'ph', 'age_z', 'pmi_z', 'ph_z']], on='donor')


## ----------------------------------------------------------------------------------------------- estimators

def published_estimate(d, path):
    """Inverse-variance weighted mean of cluster differences (the point estimate of the published test)."""
    g = d.groupby(['leiden', 'case'])['pt'].agg(['mean', 'std', 'size']).reset_index()
    g['se2'] = g['std'] ** 2 / g['size']
    w = g.pivot(index='leiden', columns='case').reindex(list(path))
    diff = (w['mean'][1] - w['mean'][0]); se2 = w['se2'][1] + w['se2'][0]
    ok = diff.notna() & se2.notna() & (se2 > 0)
    wt = 1 / se2[ok]
    return float((diff[ok] * wt).sum() / wt.sum())


def donor_bootstrap(d, path, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    donors = {c: d.loc[d.case == c, 'donor'].unique() for c in (0, 1)}
    by_donor = {k: v for k, v in d.groupby('donor')}
    est = []
    for _ in range(n_boot):
        parts = []
        for c in (0, 1):
            pick = rng.choice(donors[c], size=len(donors[c]), replace=True)
            parts += [by_donor[x] for x in pick]
        est.append(published_estimate(pd.concat(parts), path))
    return np.array(est)


def ci_row(beta, se, df=None):
    q = norm.ppf(0.975) if df is None else tdist.ppf(0.975, df)
    stat = beta / se
    p = 2 * (norm.sf(abs(stat)) if df is None else tdist.sf(abs(stat), df))
    return dict(effect=beta, se=se, ci_low=beta - q * se, ci_high=beta + q * se, p=p)


def fit_lmm(formula, d, groups='donor', vc=None):
    import statsmodels.formula.api as smf
    kw = dict(vc_formula=vc, re_formula='1') if vc else {}  # with a variance component, the donor intercept must be requested
    ## lbfgs (the statsmodels default) converges to a degenerate solution here (donor variance 0, case effect 0, SE ~1e6); bfgs, nm
    ## and cg agree with each other
    fit = smf.mixedlm(formula, d, groups=d[groups], **kw).fit(reml=True, method=['bfgs', 'nm'])
    var_d = float(fit.cov_re.iloc[0, 0]); var_e = float(fit.scale)
    return fit, var_d / (var_d + var_e)


def hedges_g(x1, x0):
    n1, n0 = len(x1), len(x0)
    sp = np.sqrt(((n1 - 1) * np.var(x1, ddof=1) + (n0 - 1) * np.var(x0, ddof=1)) / (n1 + n0 - 2))
    return (np.mean(x1) - np.mean(x0)) / sp * (1 - 3 / (4 * (n1 + n0) - 9))


def branch_tests(o, n_boot):
    import statsmodels.formula.api as smf
    rows, donor_tabs = [], []
    for sex in ['female', 'male']:
        for scope, path in SCOPES.items():
            for mod in ['RNA', 'ATAC']:
                d = o[(o.Sex == sex) & (o.modality == mod) & o.leiden.isin(path)].copy()
                base = dict(sex=sex, modality=mod, scope=scope, n_nuclei=len(d),
                            n_case_donors=d.loc[d.case == 1, 'donor'].nunique(), n_control_donors=d.loc[d.case == 0, 'donor'].nunique())
                ## A / B: published (branch scopes only, cluster order of the published path)
                if scope != 'both':
                    dd = d.assign(Condition=np.where(d.case == 1, 'case', 'control'), ordinal_pseudotime=d['pt'])
                    h = hac_test(dd, path)
                    rows.append({**base, 'option': 'A_published', 'effect': h['beta'], 'se': h['se'], 'ci_low': h['beta'] - 1.96 * h['se'],
                                 'ci_high': h['beta'] + 1.96 * h['se'], 'p': h['p_one_sided']})
                    rows.append({**base, 'option': 'B_two_sided', 'effect': h['beta'], 'se': h['se'], 'ci_low': h['beta'] - 1.96 * h['se'],
                                 'ci_high': h['beta'] + 1.96 * h['se'], 'p': h['p_two_sided']})
                    ## C: published estimator, donor bootstrap
                    est = published_estimate(d, path); bs = donor_bootstrap(d, path, n_boot)
                    p_boot = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
                    rows.append({**base, 'option': 'C_donor_boot', 'effect': est, 'se': float(bs.std(ddof=1)),
                                 'ci_low': float(np.percentile(bs, 2.5)), 'ci_high': float(np.percentile(bs, 97.5)), 'p': p_boot})
                ## D: nucleus-level OLS, donor-clustered SE
                codes = d['donor'].astype('category').cat.codes.values
                f = smf.ols('pt ~ case + C(leiden)', d).fit(cov_type='cluster', cov_kwds={'groups': codes}, use_t=True)
                G = len(np.unique(codes))
                rows.append({**base, 'option': 'D_cluster_se', **ci_row(float(f.params['case']), float(f.bse['case']), df=G - 1)})
                ## E / F: mixed models
                fit, icc = fit_lmm('pt ~ case + C(leiden)', d)
                m_bar = d.groupby('donor').size().mean()
                rows.append({**base, 'option': 'E_lmm', **ci_row(float(fit.params['case']), float(fit.bse['case'])),
                             'icc': icc, 'nuclei_per_donor': m_bar, 'design_effect': 1 + (m_bar - 1) * icc})
                dc = d.dropna(subset=['age_z', 'pmi_z', 'ph_z'])
                fit, _ = fit_lmm('pt ~ case + age_z + pmi_z + ph_z + C(leiden)', dc)
                rows.append({**base, 'option': 'F_lmm_cov', **ci_row(float(fit.params['case']), float(fit.bse['case'])),
                             'age_coef_per_sd': float(fit.params['age_z']), 'age_p': float(fit.pvalues['age_z'])})
                fit, _ = fit_lmm('pt ~ case + pmi_z + ph_z + C(leiden)', dc)
                rows.append({**base, 'option': 'F2_lmm_pmi_ph', **ci_row(float(fit.params['case']), float(fit.bse['case']))})
                ## G: donor pseudobulk of cluster-centred pseudotime
                d['ptc'] = d['pt'] - d.groupby('leiden')['pt'].transform('mean')
                dm = d.groupby('donor').agg(ptc=('ptc', 'mean'), pt=('pt', 'mean'), n=('pt', 'size'), case=('case', 'first'),
                                             age=('age', 'first'), pmi=('pmi', 'first'), ph=('ph', 'first'))
                f = smf.ols('ptc ~ case', dm).fit()
                x1, x0 = dm.loc[dm.case == 1, 'ptc'], dm.loc[dm.case == 0, 'ptc']
                rows.append({**base, 'option': 'G_pseudobulk', **ci_row(float(f.params['case']), float(f.bse['case']), df=f.df_resid),
                             'hedges_g': hedges_g(x1, x0), 'welch_p': float(ttest_ind(x1, x0, equal_var=False).pvalue)})
                dmc = dm.dropna(subset=['age', 'pmi', 'ph'])
                f = smf.ols('ptc ~ case + age + pmi + ph', dmc).fit()
                rows.append({**base, 'option': 'G2_pseudobulk_cov', **ci_row(float(f.params['case']), float(f.bse['case']), df=f.df_resid),
                             'age_coef_per_sd': float(f.params['age'] * dmc['age'].std()), 'age_p': float(f.pvalues['age'])})
                donor_tabs.append(dm.reset_index().assign(sex=sex, modality=mod, scope=scope))
            ## H: both modalities, shared donors
            d = o[(o.Sex == sex) & o.leiden.isin(path)].copy()
            d['modality'] = d['modality'].astype(str)
            d['ml'] = d['modality'] + '_' + d['leiden']
            fit, icc = fit_lmm('pt ~ case + C(ml)', d, vc={'mod': '0 + C(modality)'})
            rows.append(dict(sex=sex, modality='RNA+ATAC', scope=scope, n_nuclei=len(d), option='H_joint',
                             n_case_donors=d.loc[d.case == 1, 'donor'].nunique(), n_control_donors=d.loc[d.case == 0, 'donor'].nunique(),
                             **ci_row(float(fit.params['case']), float(fit.bse['case'])), icc=icc))
            dc = d.dropna(subset=['age_z', 'pmi_z', 'ph_z'])
            fit, icc = fit_lmm('pt ~ case + age_z + pmi_z + ph_z + C(ml)', dc, vc={'mod': '0 + C(modality)'})
            rows.append(dict(sex=sex, modality='RNA+ATAC', scope=scope, n_nuclei=len(dc), option='H2_joint_cov',
                             n_case_donors=dc.loc[dc.case == 1, 'donor'].nunique(), n_control_donors=dc.loc[dc.case == 0, 'donor'].nunique(),
                             **ci_row(float(fit.params['case']), float(fit.bse['case'])), icc=icc,
                             age_coef_per_sd=float(fit.params['age_z']), age_p=float(fit.pvalues['age_z'])))
            fit, icc = fit_lmm('pt ~ case + pmi_z + ph_z + C(ml)', dc, vc={'mod': '0 + C(modality)'})
            rows.append(dict(sex=sex, modality='RNA+ATAC', scope=scope, n_nuclei=len(dc), option='H3_joint_pmi_ph',
                             n_case_donors=dc.loc[dc.case == 1, 'donor'].nunique(), n_control_donors=dc.loc[dc.case == 0, 'donor'].nunique(),
                             **ci_row(float(fit.params['case']), float(fit.bse['case'])), icc=icc))
            print(f'{sex} {scope} done', flush=True)
    res = pd.DataFrame(rows)
    res['fdr_within_option'] = np.nan
    for opt, idx in res.groupby('option').groups.items():
        res.loc[idx, 'fdr_within_option'] = bh(res.loc[idx, 'p'])
    return res, pd.concat(donor_tabs)


def cluster_tests(o):
    rows = []
    for sex in ['female', 'male']:
        for mod in ['RNA', 'ATAC']:
            for cl in SCOPES['both']:
                d = o[(o.Sex == sex) & (o.modality == mod) & (o.leiden == cl)]
                if d['donor'].nunique() < 6 or d['case'].nunique() < 2:
                    continue
                nucleus_p = ttest_ind(d.loc[d.case == 1, 'pt'], d.loc[d.case == 0, 'pt'], equal_var=False).pvalue
                try:
                    fit, icc = fit_lmm('pt ~ case', d)
                    r = ci_row(float(fit.params['case']), float(fit.bse['case']))
                except Exception:
                    r, icc = dict(effect=np.nan, se=np.nan, ci_low=np.nan, ci_high=np.nan, p=np.nan), np.nan
                rows.append(dict(sex=sex, modality=mod, leiden=cl, n_nuclei=len(d), n_donors=d['donor'].nunique(),
                                 nucleus_welch_p=nucleus_p, **r, icc=icc,
                                 branch=','.join(b for b in ['L23', 'L46'] if cl in SCOPES[b])))
    res = pd.DataFrame(rows)
    res['fdr'] = bh(res['p']); res['nucleus_welch_fdr'] = bh(res['nucleus_welch_p'])
    return res


## ----------------------------------------------------------------------------------------------- orthogonal validation

def age_check(o):
    rows = []
    for sex in ['female', 'male', 'all']:
        for mod in ['RNA', 'ATAC']:
            d = o[(o.modality == mod) & (o.leiden.isin(SCOPES['both']))]
            if sex != 'all':
                d = d[d.Sex == sex]
            dm = d.groupby('donor').agg(pt=('pt', 'mean'), age=('age', 'first'), case=('case', 'first')).dropna()
            for who, x in [('all donors', dm), ('controls', dm[dm.case == 0])]:
                rho, p = spearmanr(x['pt'], x['age']); r, pr = pearsonr(x['pt'], x['age'])
                rows.append(dict(sex=sex, modality=mod, donors=who, n=len(x), spearman=rho, spearman_p=p, pearson=r, pearson_p=pr,
                                 slope_pt_per_year=float(np.polyfit(x['age'], x['pt'], 1)[0])))
    return pd.DataFrame(rows)


def aging_tests(o, min_nuclei=20):
    import statsmodels.formula.api as smf
    from scanpy.tl import score_genes
    from eclare.setup_utils import read_h5ad_without_raw
    from eclare.post_hoc_utils import get_brain_gmt
    _, _, datapath = setup_env()
    gmt, _ = get_brain_gmt()
    rna = read_h5ad_without_raw(os.path.join(datapath, 'mdd_data', 'rna_17563_by_100000.h5ad'))
    rna = rna[rna.obs['ClustersMapped'].astype(str) == 'ExN'].copy()
    print('ExN nuclei', rna.n_obs, 'X range', float(rna.X[:200].min()), float(rna.X[:200].max()), flush=True)
    cov = donor_covariates()
    pt_donor = o[(o.modality == 'RNA') & o.leiden.isin(SCOPES['both'])].groupby('donor')['pt'].mean()
    rows, tabs = [], []
    for term in AGING_TERMS:
        genes = [g for g in gmt[term] if g in rna.var_names]
        s = score_genes(rna, gene_list=genes, score_name='s', copy=True, random_state=0).obs['s'].values
        d = pd.DataFrame({'donor': rna.obs['OriginalSub'].astype(str).values, 'sex': rna.obs['Sex'].astype(str).str.lower().values,
                          'case': (rna.obs['Condition'].astype(str) == 'Case').astype(int).values, 'score': s})
        dm = d.groupby('donor').agg(score=('score', 'mean'), n=('score', 'size'), sex=('sex', 'first'), case=('case', 'first'))
        dm = dm[dm.n >= min_nuclei].join(cov[['age', 'pmi', 'ph', 'age_z', 'pmi_z', 'ph_z']]).join(pt_donor.rename('pt'))
        tabs.append(dm.reset_index().assign(term=term))
        for sex in ['female', 'male', 'all']:
            x = dm if sex == 'all' else dm[dm.sex == sex]
            ctrl = x[x.case == 0].dropna(subset=['age'])
            rho_age, p_age = spearmanr(ctrl['score'], ctrl['age'])
            xc = x.dropna(subset=['age_z', 'pmi_z', 'ph_z'])
            f = smf.ols('score ~ case + age_z + pmi_z + ph_z' + (' + C(sex)' if sex == 'all' else ''), xc).fit()
            f0 = smf.ols('score ~ case', x).fit()
            xp = x.dropna(subset=['pt'])
            rho_pt, p_pt = spearmanr(xp['score'], xp['pt']) if len(xp) > 5 else (np.nan, np.nan)
            rows.append(dict(term=term, sex=sex, n_genes=len(genes), n_donors=len(x), n_case=int(x.case.sum()),
                             rho_age_controls=rho_age, p_age_controls=p_age,
                             case_effect=float(f0.params['case']), case_p=float(f0.pvalues['case']),
                             case_effect_adj=float(f.params['case']), case_p_adj=float(f.pvalues['case']),
                             age_coef_adj=float(f.params['age_z']), age_p_adj=float(f.pvalues['age_z']),
                             rho_with_ordinal_pt=rho_pt, p_with_ordinal_pt=p_pt, n_donors_with_pt=len(xp)))
        print(term, 'done', flush=True)
    res = pd.DataFrame(rows)
    res['case_fdr_adj'] = bh(res['case_p_adj'])
    return res, pd.concat(tabs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--n_boot', type=int, default=2000)
    p.add_argument('--aging', action='store_true')
    a = p.parse_args()
    _, outpath, _ = setup_env()
    out = os.path.join(outpath, 'downstream', 'dev_mdd', 'stats')
    os.makedirs(out, exist_ok=True)
    o = target_obs()
    age = age_check(o); age.to_csv(os.path.join(out, 'age_check.csv'), index=False)
    print(age.to_string(float_format=lambda x: f'{x:.3g}'), flush=True)
    br, dm = branch_tests(o, a.n_boot)
    br.to_csv(os.path.join(out, 'branch_tests.csv'), index=False); dm.to_csv(os.path.join(out, 'donor_means.csv'), index=False)
    print(br[['option', 'sex', 'modality', 'scope', 'effect', 'ci_low', 'ci_high', 'p', 'fdr_within_option']].to_string(float_format=lambda x: f'{x:.3g}'), flush=True)
    cl = cluster_tests(o); cl.to_csv(os.path.join(out, 'cluster_tests.csv'), index=False)
    print(cl.to_string(float_format=lambda x: f'{x:.3g}'), flush=True)
    if a.aging:
        ag, tabs = aging_tests(o)
        ag.to_csv(os.path.join(out, 'aging_tests.csv'), index=False); tabs.to_csv(os.path.join(out, 'aging_donor_scores.csv'), index=False)
        print(ag.to_string(float_format=lambda x: f'{x:.3g}'), flush=True)


if __name__ == '__main__' and not {'--percondition', '--egr1'} & set(sys.argv):
    main()


## ----------------------------------------------------------------------------------------------- per-condition (no cluster adjustment)

def percondition_tests(o):
    """Donor-level tests without cluster fixed effects: the within-cluster shift and any shift of donors' nuclei towards later
    clusters (composition) both count. Estimands: donor mean, donor median, donor share of 'late' nuclei (above the median of the
    scope); OLS on donor values (+ age, + age/PMI/pH), precision-weighted OLS, LMM without cluster effects, joint RNA+ATAC."""
    import statsmodels.formula.api as smf
    rows = []
    def add(base, name, f, term='case'):
        ci = f.conf_int().loc[term]
        rows.append({**base, 'option': name, 'effect': float(f.params[term]), 'ci_low': float(ci[0]), 'ci_high': float(ci[1]), 'p': float(f.pvalues[term])})
    for sex in ['female', 'male']:
        for scope, path in SCOPES.items():
            dd = o[(o.Sex == sex) & o.leiden.isin(path)].copy(); dd['modality'] = dd['modality'].astype(str)
            thr = dd.groupby('modality')['pt'].transform('median')
            dd['late'] = (dd['pt'] > thr).astype(float)
            for mod in ['RNA', 'ATAC']:
                d = dd[dd.modality == mod]
                base = dict(sex=sex, modality=mod, scope=scope)
                dm = d.groupby('donor').agg(mean=('pt', 'mean'), median=('pt', 'median'), late=('late', 'mean'), n=('pt', 'size'),
                                             case=('case', 'first'), age=('age', 'first'), pmi=('pmi', 'first'), ph=('ph', 'first')).dropna()
                for y in ['mean', 'median', 'late']:
                    add(base, f'donor_{y}', smf.ols(f'{y} ~ case', dm).fit())
                    add(base, f'donor_{y}+age', smf.ols(f'{y} ~ case + age', dm).fit())
                    add(base, f'donor_{y}+age+pmi+ph', smf.ols(f'{y} ~ case + age + pmi + ph', dm).fit())
                icc = fit_lmm('pt ~ 1', d)[1]
                add(base, 'donor_mean+age, precision-weighted', smf.wls('mean ~ case + age', dm, weights=dm['n'] / (1 + (dm['n'] - 1) * icc)).fit())
                add(base, 'lmm_no_cluster', fit_lmm('pt ~ case', d)[0])
                add(base, 'lmm_no_cluster+age', fit_lmm('pt ~ case + age_z', d.dropna(subset=['age_z']))[0])
            base = dict(sex=sex, modality='RNA+ATAC', scope=scope)
            add(base, 'joint_lmm_no_cluster', fit_lmm('pt ~ case + C(modality)', dd, vc={'mod': '0 + C(modality)'})[0])
            add(base, 'joint_lmm_no_cluster+age', fit_lmm('pt ~ case + age_z + C(modality)', dd.dropna(subset=['age_z']), vc={'mod': '0 + C(modality)'})[0])
            jm = dd.groupby(['donor', 'modality']).agg(mean=('pt', 'mean'), case=('case', 'first'), age=('age', 'first')).reset_index()
            jm = jm.groupby('donor').agg(mean=('mean', 'mean'), case=('case', 'first'), age=('age', 'first')).dropna()  # average of the donor's RNA and ATAC means
            add(base, 'joint_donor_mean', smf.ols('mean ~ case', jm).fit())
            add(base, 'joint_donor_mean+age', smf.ols('mean ~ case + age', jm).fit())
    return pd.DataFrame(rows)


if __name__ == '__main__' and '--percondition' in sys.argv:
    _, outpath, _ = setup_env()
    res = percondition_tests(target_obs())
    res.to_csv(os.path.join(outpath, 'downstream', 'dev_mdd', 'stats', 'percondition_tests.csv'), index=False)


## ----------------------------------------------------------------------------------------------- Fig. 5g (EGR1 regulon scores)

EGR1_PATHS = {'L23': ['0', '1_L23', '2_L23', '3_L23', '4_L23', '5_L23'], 'L46': ['0', '1_L46', '2_L46', '3_L46', '4_L46', '5_L46']}


def egr1_obs(key='EGR1'):
    """Nuclei of the published Fig. 5g (dev_fig3_signatures.h5ad: SCENIC+ EGR1 eRegulon cell scores of MDD ExN nuclei; RNA nuclei
    get gene-based scores, ATAC nuclei region-based scores on another scale) with donors and covariates."""
    import anndata
    _, outpath, datapath = setup_env()
    o = anndata.read_h5ad(os.path.join(outpath, 'dev_post_hoc_results', 'dev_fig3_signatures.h5ad'), backed='r').obs.copy()
    don = []
    for m, subj in [('rna', 'OriginalSub'), ('atac', 'BrainID')]:
        a = anndata.read_h5ad(os.path.join(datapath, 'mdd_data', f'{m}_6816_by_55284_aligned_source_PFC_Zhu.h5ad'), backed='r').obs
        don.append(a[subj].astype(str))
    don = pd.concat(don); don = don[~don.index.duplicated()]
    o = o.assign(donor=don.reindex(o.index).values, score=o[key].astype(float), leiden=o['leiden'].astype(str),
                 modality=o['modality'].astype(str), Sex=o['Sex'].astype(str).str.lower())
    o['case'] = (o['Condition'].astype(str).str.lower() == 'case').astype(int)
    o = o.dropna(subset=['donor', 'score'])
    o['score_z'] = o.groupby('modality')['score'].transform(lambda x: (x - x.mean()) / x.std())  # common scale for the joint model
    cov = donor_covariates()
    return o.join(cov[['age', 'pmi', 'ph', 'age_z', 'pmi_z', 'ph_z']], on='donor')


def egr1_tests(o, n_boot=2000):
    """Effects in SD units of the score (per modality); options as for Fig. 5e."""
    import statsmodels.formula.api as smf
    rows = []
    for sex in ['female', 'male']:
        for br, path in EGR1_PATHS.items():
            dd = o[(o.Sex == sex) & o.leiden.isin(path)].copy()
            for mod in ['RNA', 'ATAC']:
                d = dd[dd.modality == mod].copy(); d['pt'] = d['score_z']
                base = dict(sex=sex, modality=mod, branch=br, n_nuclei=len(d), n_donors=d.donor.nunique())
                h = hac_test(d.assign(Condition=np.where(d.case == 1, 'case', 'control'), ordinal_pseudotime=d['pt']), path)
                rows.append({**base, 'option': 'A_published (nucleus SE, HAC, two-sided)', 'effect': h['beta'], 'se': h['se'],
                             'ci_low': h['beta'] - 1.96 * h['se'], 'ci_high': h['beta'] + 1.96 * h['se'], 'p': h['p_two_sided']})
                est = published_estimate(d, path); bs = donor_bootstrap(d, path, n_boot)
                rows.append({**base, 'option': 'C_published estimator, donor bootstrap', 'effect': est, 'se': float(bs.std(ddof=1)),
                             'ci_low': float(np.percentile(bs, 2.5)), 'ci_high': float(np.percentile(bs, 97.5)),
                             'p': min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))})
                for name, f in [('E_lmm + cluster', 'pt ~ case + C(leiden)'), ('F_lmm + cluster + age/PMI/pH', 'pt ~ case + age_z + pmi_z + ph_z + C(leiden)'),
                                ('lmm, no cluster', 'pt ~ case'), ('lmm, no cluster + age', 'pt ~ case + age_z')]:
                    fit, icc = fit_lmm(f, d.dropna(subset=['age_z', 'pmi_z', 'ph_z']))
                    rows.append({**base, 'option': name, **ci_row(float(fit.params['case']), float(fit.bse['case'])), 'icc': icc})
                dm = d.groupby('donor').agg(s=('pt', 'mean'), case=('case', 'first'), age=('age', 'first')).dropna()
                f = smf.ols('s ~ case + age', dm).fit()
                rows.append({**base, 'option': 'donor mean + age', **ci_row(float(f.params['case']), float(f.bse['case']), df=f.df_resid)})
            dd['pt'] = dd['score_z']; dd['ml'] = dd['modality'] + '_' + dd['leiden']; dd = dd.dropna(subset=['age_z'])
            for name, f in [('H_joint + cluster', 'pt ~ case + C(ml)'), ('joint, no cluster + age', 'pt ~ case + age_z + C(modality)')]:
                fit, icc = fit_lmm(f, dd, vc={'mod': '0 + C(modality)'})
                rows.append(dict(sex=sex, modality='RNA+ATAC', branch=br, n_nuclei=len(dd), n_donors=dd.donor.nunique(), option=name,
                                 **ci_row(float(fit.params['case']), float(fit.bse['case'])), icc=icc))
    res = pd.DataFrame(rows)
    res['fdr_within_option'] = res.groupby('option')['p'].transform(lambda p: bh(p))
    return res


if __name__ == '__main__' and '--egr1' in sys.argv:
    _, outpath, _ = setup_env()
    res = egr1_tests(egr1_obs())
    res.to_csv(os.path.join(outpath, 'downstream', 'dev_mdd', 'stats', 'egr1_tests.csv'), index=False)
