"""
Fig. 5e / 5g regenerated (user decisions 2026-11-16/20): same layout as the published panels (published Fig. 5 model, stored embedding
and Leiden clusters; branches L2/3 and L4-6 from the root cluster), with the nucleus-level significance marks removed. Revised 2026-11-22:
no title stamp (the donor-level Tier 3 result -- tiered_inference.tier3: linear mixed model with donor and donor x modality random
effects, age / PMI / pH covariates, both branches and modalities jointly, two-sided -- goes to the caption; printed here); per-cluster
donor-level tests drawn as nominal marks: per sex x modality x Leiden cluster, LMM y ~ case + age + PMI + pH (z-scored) with a donor
random intercept (dev_mdd_stats.fit_lmm); '*' = nominal p < 0.05 (two-sided), '**' = BH q < 0.05; BH over the clusters of one panel file (5e: RNA + ATAC of one sex; 5g: one
modality of one sex) reported in cluster_tests_fig5eg.csv. 5g: y-axis "EGR1 cell score", shared across the two branches (as published).
  5e   mean ordinal pseudotime per cluster along each branch, case vs control, RNA and ATAC rows (mean +- s.e.m. over nuclei; descriptive)
  5g   EGR1 eRegulon cell score, gene-based (RNA) scores only (region-based ATAC scores in the SI version), case vs control
Female donors = main panels; male donors = SI versions (same analysis); ATAC 5g scores = SI.
  python fig5eg_panels.py -> $OUTPATH/downstream/dev_mdd/stats/panels/{fig5e_female, fig5e_male, fig5g_female, fig5g_male,
                                                                         fig5g_atac_female, fig5g_atac_male}.{png,pdf}, cluster_tests_fig5eg.csv
"""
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
from dev_mdd import PUBLISHED_PATHS
from dev_mdd_stats import target_obs, egr1_obs, EGR1_PATHS, fit_lmm, bh

plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
COL = {'case': '#e7738a', 'control': '#5b8fd6'}
BRANCH = {'L23': 'L23', 'L46': 'L46'}


def per_cluster(d, value, path):
    rows = []
    for i, cl in enumerate(path):
        for cond, c in [('case', 1), ('control', 0)]:
            x = d[(d.leiden == cl) & (d.case == c)][value]
            if len(x) >= 3:
                rows.append(dict(step=i, cond=cond, mean=x.mean(), sem=x.std() / np.sqrt(len(x)), n=len(x)))
    return pd.DataFrame(rows)


def draw(ax, t, ls='-'):
    for cond in ['case', 'control']:
        z = t[t.cond == cond].sort_values('step')
        ax.plot(z.step, z['mean'], ls=ls, marker='o', ms=3, lw=1.2, color=COL[cond], label=cond)
        ax.fill_between(z.step, z['mean'] - z['sem'], z['mean'] + z['sem'], color=COL[cond], alpha=0.2, lw=0)


def cluster_tests(d, value, clusters):
    """Donor-level per-cluster test: LMM value ~ case + age + PMI + pH (z), donor random intercept."""
    rows = []
    for cl in clusters:
        x = d[d.leiden == cl].dropna(subset=[value, 'age_z', 'pmi_z', 'ph_z'])
        if x['donor'].nunique() < 6 or x['case'].nunique() < 2:
            continue
        try:
            fit, _ = fit_lmm(f'{value} ~ case + age_z + pmi_z + ph_z', x)
            rows.append(dict(leiden=cl, n_nuclei=len(x), n_donors=x['donor'].nunique(), effect=float(fit.params['case']),
                             se=float(fit.bse['case']), p=float(fit.pvalues['case'])))
        except Exception as e:
            print('LMM failed', cl, e)
    return pd.DataFrame(rows)


def mark(ax, t, path, ct, lenient=None):
    """Above each cluster: '*' donor-level per-cluster test nominal p < 0.05; '**' BH-adjusted q < 0.05 (within the panel file).
    lenient (--lenient, alternative files *_lenient): also '+' where the covariate-free donor-mean Welch test (fig5eg_significance.py,
    option c) has BH q < 0.05 within the panel file."""
    for i, cl in enumerate(path):
        z = t[t.step == i]; r = ct[ct.leiden == cl]
        if not len(z):
            continue
        txt = ''
        if len(r) and r.p.iloc[0] < 0.05:
            txt = '**' if r.bh_within_panel.iloc[0] < 0.05 else '*'
        if lenient is not None:
            l = lenient[lenient.leiden == cl]
            if len(l) and l.q_welch.iloc[0] < 0.05:
                txt += '+'
        if txt:
            ax.text(i, float((z['mean'] + z['sem']).max()), txt, ha='center', va='bottom', fontsize=10)


def all_cluster_tests(o, e, path_csv, retest=False):
    if os.path.exists(path_csv) and not retest:
        ct = pd.read_csv(path_csv, dtype={'leiden': str}); return ct
    rows = []
    for sex in ['female', 'male']:
        for mod in ['RNA', 'ATAC']:
            rows.append(cluster_tests(o[(o.Sex == sex) & (o.modality == mod)], 'pt', sorted(set(PUBLISHED_PATHS['L23']) | set(PUBLISHED_PATHS['L46']), key=int))
                        .assign(figure='fig5e', sex=sex, modality=mod))
            rows.append(cluster_tests(e[(e.Sex == sex) & (e.modality == mod)], 'score', sorted(set(EGR1_PATHS['L23']) | set(EGR1_PATHS['L46'])))
                        .assign(figure='fig5g', sex=sex, modality=mod))
    ct = pd.concat(rows)
    ct['panel'] = np.where(ct.figure == 'fig5e', ct.figure + '_' + ct.sex, ct.figure + '_' + ct.sex + '_' + ct.modality)
    ct['bh_within_panel'] = ct.groupby('panel')['p'].transform(lambda x: bh(x.values))  # 5e: RNA + ATAC clusters of one sex; 5g: per modality
    ct = ct[['figure', 'panel', 'sex', 'modality', 'leiden', 'n_nuclei', 'n_donors', 'effect', 'se', 'p', 'bh_within_panel']]
    ct.to_csv(path_csv, index=False)
    return ct


def tier3_label(t3, outcome, sex, model):
    r = t3[(t3.outcome == outcome) & (t3.sex == sex) & (t3.model == model)].iloc[0]
    return f"donor-level LMM: {r.effect:+.2f} [{r.ci_low:.2f}, {r.ci_high:.2f}], p = {r.p:.2g}"


def save(fig, path):
    for ext in ['png', 'pdf']:
        fig.savefig(f'{path}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('--retest', action='store_true')
    p.add_argument('--lenient', action='store_true', help='alternative panels *_lenient with + marks (donor-mean Welch, BH q < 0.05)')
    a = p.parse_args()
    _, outpath, _ = setup_env()
    out = os.path.join(outpath, 'downstream', 'dev_mdd', 'stats', 'panels'); os.makedirs(out, exist_ok=True)
    t3 = pd.read_csv(os.path.join(outpath, 'downstream', 'dev_mdd', 'stats', 'tiers', 'tier3.csv'))
    o = target_obs(); o['modality'] = o['modality'].astype(str)
    e = egr1_obs()
    ct = all_cluster_tests(o, e, os.path.join(out, 'cluster_tests_fig5eg.csv'), a.retest)
    sel = lambda f, s, m: ct[(ct.figure == f) & (ct.sex == s) & (ct.modality == m)]
    suf = '_lenient' if a.lenient else ''
    if a.lenient:
        lc = pd.read_csv(os.path.join(out, 'significance', 'per_cluster.csv'), dtype={'leiden': str})
        len_sel = lambda f, s, m: lc[(lc.figure == f) & (lc.sex == s) & (lc.modality == m)]
    else:
        len_sel = lambda f, s, m: None
    lab = lambda br, n: ['0'] + [f'{i}_{br}' for i in range(1, n)]
    for sex in ['female', 'male']:
        ## 5e: ordinal pseudotime, rows = modality, columns = branch (published Leiden ids, labelled as in the published panel)
        fig, axes = plt.subplots(2, 2, figsize=(4.6, 4.4), constrained_layout=True)
        for j, br in enumerate(['L23', 'L46']):
            path = PUBLISHED_PATHS[br]
            for i, mod in enumerate(['RNA', 'ATAC']):
                ax = axes[i, j]
                t = per_cluster(o[(o.Sex == sex) & (o.modality == mod)], 'pt', path); draw(ax, t, ls='-' if mod == 'RNA' else '--')
                mark(ax, t, path, sel('fig5e', sex, mod), len_sel('fig5e', sex, mod))
                ax.set_xticks(range(len(path))); ax.set_xticklabels(lab(br, len(path)), rotation=45, fontsize=6.5)
                ax.set_title(f'{br}\n{mod}' if i == 0 else mod, fontsize=8)
                if j == 0:
                    ax.set_ylabel('ordinal pseudotime')
                if i == 1:
                    ax.set_xlabel('leiden')
        axes[0, 1].legend(fontsize=6.5, frameon=False)
        print('fig5e', sex, tier3_label(t3, 'fig5e_pseudotime', sex, 'joint LMM + age + PMI + pH'))
        save(fig, os.path.join(out, f'fig5e_{sex}{suf}'))
        ## 5g: EGR1 cell score, RNA (gene-based) scores; ATAC (region-based) in a separate SI panel; y shared across branches
        for mod, name, model in [('RNA', f'fig5g_{sex}', 'RNA-only LMM + age + PMI + pH'), ('ATAC', f'fig5g_atac_{sex}', None)]:
            fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.3), sharey=True, constrained_layout=True)
            dd = e[(e.Sex == sex) & (e.modality == mod)]
            for j, br in enumerate(['L23', 'L46']):
                path = EGR1_PATHS[br]
                t = per_cluster(dd, 'score', path); draw(axes[j], t); mark(axes[j], t, path, sel('fig5g', sex, mod), len_sel('fig5g', sex, mod))
                axes[j].set_xticks(range(len(path))); axes[j].set_xticklabels(path, rotation=45, fontsize=6.5)
                axes[j].set_title(br, fontsize=8); axes[j].set_xlabel('leiden')
            axes[0].set_ylabel('EGR1 cell score')
            axes[1].legend(fontsize=6.5, frameon=False, loc='best')
            if model:
                print('fig5g', sex, tier3_label(t3, 'fig5g_egr1', sex, model) + ' (standardized score)')
            save(fig, os.path.join(out, name + suf))
    pd.set_option('display.width', 200)
    print(ct[ct.p < 0.05].round(4).to_string(index=False))
    print(ct.groupby('panel').agg(n=('p', 'size'), nominal=('p', lambda x: int((x < 0.05).sum())), bh=('bh_within_panel', lambda x: int((x < 0.05).sum()))).to_string())
    print('panels in', out)


if __name__ == '__main__':
    main()
