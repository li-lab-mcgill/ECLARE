"""
Fig. 5e / 5g: why are donor-level cluster marks scarce, and which donor-level alternatives are defensible? (2026-11-23)
All tests are donor-level (donor random intercept, or one value per donor); nucleus-level tests are not used. Options:
  a  per cluster: LMM y ~ case + age + PMI + pH (z), donor random intercept            (current panel marks; cluster_tests_fig5eg.csv)
  b  per cluster: LMM y ~ case, donor random intercept (no covariates)
  c  per cluster: donor means, Welch t and Mann-Whitney U (case vs control donors)
  d1 per branch x modality: LMM y ~ case + C(leiden) + age + PMI + pH, donor random intercept (one test per branch, cluster as a
     fixed effect so the case effect is the average within-cluster gap)
  d2 per branch x modality: trend of the gap along the branch: LMM y ~ C(leiden) + case + case:step + age + PMI + pH (step = cluster
     order 0..5, centred), donor random intercept; tests case:step
  e  power: donors per cluster (case / control) and the minimum detectable donor-mean difference (two-sided alpha 0.05, 80% power,
     Welch normal approximation) vs the observed difference
BH within each family of tests of one panel file (as the panel marks). Outputs:
  python fig5eg_significance.py -> $OUTPATH/downstream/dev_mdd/stats/panels/significance/{per_cluster.csv, per_branch.csv,
                                     options_counts.csv}
"""
import os
import sys
import warnings
warnings.filterwarnings('ignore')
os.environ['MKL_THREADING_LAYER'] = 'GNU'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from scipy import stats
from common import setup_env
from dev_mdd import PUBLISHED_PATHS
from dev_mdd_stats import target_obs, egr1_obs, EGR1_PATHS, fit_lmm, bh

COV = ' + age_z + pmi_z + ph_z'


def lmm_p(formula, d, term):
    try:
        fit, _ = fit_lmm(formula, d)
        return float(fit.params[term]), float(fit.bse[term]), float(fit.pvalues[term])
    except Exception as e:
        print('LMM failed', formula, e); return np.nan, np.nan, np.nan


def per_cluster(d, y, clusters):
    rows = []
    for cl in clusters:
        x = d[d.leiden == cl].dropna(subset=[y, 'age_z', 'pmi_z', 'ph_z'])
        if x['donor'].nunique() < 6 or x['case'].nunique() < 2:
            continue
        r = dict(leiden=cl, n_nuclei=len(x))
        r['eff_a'], _, r['p_a'] = lmm_p(f'{y} ~ case' + COV, x, 'case')
        r['eff_b'], _, r['p_b'] = lmm_p(f'{y} ~ case', x, 'case')
        dm = x.groupby('donor').agg(v=(y, 'mean'), case=('case', 'first'))
        g1, g0 = dm[dm.case == 1].v.values, dm[dm.case == 0].v.values
        r.update(n_case=len(g1), n_ctrl=len(g0), diff=g1.mean() - g0.mean())
        r['p_welch'] = stats.ttest_ind(g1, g0, equal_var=False).pvalue if min(len(g1), len(g0)) >= 2 else np.nan
        r['p_mwu'] = stats.mannwhitneyu(g1, g0, alternative='two-sided').pvalue if min(len(g1), len(g0)) >= 2 else np.nan
        se = np.sqrt(g1.var(ddof=1) / len(g1) + g0.var(ddof=1) / len(g0))
        r['mde'] = (stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) * se
        r['sd_donor'] = np.sqrt((g1.var(ddof=1) + g0.var(ddof=1)) / 2)
        rows.append(r)
    return pd.DataFrame(rows)


def per_branch(d, y, path):
    x = d[d.leiden.isin(path)].dropna(subset=[y, 'age_z', 'pmi_z', 'ph_z']).copy()
    x['step'] = x.leiden.map({c: i for i, c in enumerate(path)}).astype(float); x['step'] -= x['step'].mean()
    r = dict(n_nuclei=len(x), n_donors=x.donor.nunique())
    r['eff_d1'], r['se_d1'], r['p_d1'] = lmm_p(f'{y} ~ case + C(leiden)' + COV, x, 'case')
    r['eff_d2'], r['se_d2'], r['p_d2'] = lmm_p(f'{y} ~ C(leiden) + case + case:step' + COV, x, 'case:step')
    return r


def main():
    _, outpath, _ = setup_env()
    out = os.path.join(outpath, 'downstream', 'dev_mdd', 'stats', 'panels', 'significance'); os.makedirs(out, exist_ok=True)
    o = target_obs(); o['modality'] = o['modality'].astype(str)
    e = egr1_obs()
    jobs = [('fig5e', o, 'pt', PUBLISHED_PATHS, ['RNA', 'ATAC']), ('fig5g', e, 'score', EGR1_PATHS, ['RNA', 'ATAC'])]
    pc, pb = [], []
    for fig, d0, y, paths, mods in jobs:
        clusters = sorted(set(paths['L23']) | set(paths['L46']), key=lambda c: (len(c), c))
        for sex in ['female', 'male']:
            for mod in mods:
                d = d0[(d0.Sex == sex) & (d0.modality == mod)]
                t = per_cluster(d, y, clusters).assign(figure=fig, sex=sex, modality=mod); pc.append(t)
                for br in ['L23', 'L46']:
                    pb.append(dict(figure=fig, sex=sex, modality=mod, branch=br, **per_branch(d, y, paths[br])))
                print(fig, sex, mod, 'done', flush=True)
    pc = pd.concat(pc, ignore_index=True); pb = pd.DataFrame(pb)
    ## panel families as in the panel marks: 5e = RNA + ATAC of one sex; 5g = one modality of one sex
    fam = lambda df: np.where(df.figure == 'fig5e', df.figure + '_' + df.sex, df.figure + '_' + df.sex + '_' + df.modality)
    pc['family'] = fam(pc); pb['family'] = fam(pb)
    for k in ['a', 'b', 'welch', 'mwu']:
        pc[f'q_{k}'] = pc.groupby('family')[f'p_{k}'].transform(lambda s: bh(s.values))
    for k in ['d1', 'd2']:
        pb[f'q_{k}'] = pb.groupby('family')[f'p_{k}'].transform(lambda s: bh(s.values))
    pc['mde_over_diff'] = pc['mde'] / pc['diff'].abs()
    pc.to_csv(os.path.join(out, 'per_cluster.csv'), index=False); pb.to_csv(os.path.join(out, 'per_branch.csv'), index=False)
    rows = []
    for (figname, sex), g in pc.groupby(['figure', 'sex']):
        for mod in ['RNA', 'ATAC']:
            gg = g[g.modality == mod]; bb = pb[(pb.figure == figname) & (pb.sex == sex) & (pb.modality == mod)]
            r = dict(figure=figname, sex=sex, modality=mod, n_clusters=len(gg), donors_case=f'{gg.n_case.min()}-{gg.n_case.max()}',
                     donors_ctrl=f'{gg.n_ctrl.min()}-{gg.n_ctrl.max()}', median_mde_over_obs=round(float(gg.mde_over_diff.median()), 1),
                     same_sign_as_tier3=int((np.sign(gg['diff']) == np.sign(gg['diff'].sum())).sum()))
            for k, lab in [('a', 'a_lmm_cov'), ('b', 'b_lmm'), ('welch', 'c_welch'), ('mwu', 'c_mwu')]:
                r[lab] = f"{int((gg[f'p_{k}'] < 0.05).sum())}/{int((gg[f'q_{k}'] < 0.05).sum())}"
            for k, lab in [('d1', 'd1_branch'), ('d2', 'd2_trend')]:
                r[lab] = f"{int((bb[f'p_{k}'] < 0.05).sum())}/{int((bb[f'q_{k}'] < 0.05).sum())} of {len(bb)}"
            rows.append(r)
    cnt = pd.DataFrame(rows); cnt.to_csv(os.path.join(out, 'options_counts.csv'), index=False)
    pd.set_option('display.width', 250)
    print(cnt.to_string(index=False))
    print(pb.round(4).to_string(index=False))
    print('written', out)


if __name__ == '__main__':
    main()
