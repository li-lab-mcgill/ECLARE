"""
Supplementary table (2026-12-03): donor-level per-cluster case - control tests behind Fig. 5e and 5g on the publication clusters
(fig5_final/Lw01e8s0_off/joint9_r0.113/cluster_tests.csv, written by fig5_final.py with fig5eg_panels.cluster_tests): per sex x modality x
Leiden cluster, LMM  y ~ case + age + PMI + pH (z-scored)  with a donor random intercept (statsmodels MixedLM, Wald z); 95% CI = estimate
+- 1.96 SE; q = Benjamini-Hochberg within a panel file as stored (5e: RNA + ATAC clusters of one sex, 18 tests; 5g: the 9 clusters of one
modality and sex). Female and male donors are separate models. Clusters are named by their branch step, as in Fig. 5b/5e/5g.
Nothing is recomputed.

  python suptab_cluster_tests.py [--dir <variant>]  -> <dir>/suptab_cluster_tests.tex
"""
import os
import argparse
import numpy as np
import pandas as pd

DIR = os.path.join(os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs'), 'downstream', 'dev_mdd', 'branch',
                   'fig5_final', 'Lw01e8s0_off', 'joint9_r0.113')
STEP_ORDER = ['0', '1_L23', '2_L23', '3_L23', '4_L23', '1_L46', '2_L46', '3_L46', '4_L46']
BLOCKS = [('fig5e', 'RNA', 1, 2, 'Fig.~5e, ordinal pseudotime, RNA nuclei'),
          ('fig5e', 'ATAC', 1, 2, 'Fig.~5e, ordinal pseudotime, ATAC nuclei'),
          ('fig5g', 'RNA', 1, 3, 'Fig.~5g, gene-based \\textit{EGR1} score (RNA nuclei)'),
          ('fig5g', 'ATAC', 1000, 2, 'Fig.~5g, region-based \\textit{EGR1} score (ATAC nuclei; $\\times 10^{3}$)')]


def num(v, d, sign=False):
    s = f'{v:+.{d}f}' if sign else f'{v:.{d}f}'
    return '$' + s + '$'


def pfmt(p):
    if p < 0.001:
        return '$<0.001$'
    return f'{p:.3f}' if p < 0.1 else f'{p:.2f}'


def main():
    a = argparse.ArgumentParser(); a.add_argument('--dir', default=DIR); a = a.parse_args()
    ct = pd.read_csv(os.path.join(a.dir, 'cluster_tests.csv'), dtype={'leiden': str, 'step': str})
    lines = [
        '\\begin{table}[ht]',
        '\\centering',
        '\\footnotesize',
        '\\begin{tabular}{l rcc rcc}',
        '\\toprule',
        ' & \\multicolumn{3}{c}{Female donors} & \\multicolumn{3}{c}{Male donors} \\\\',
        '\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}',
        'Cluster & Estimate (95\\% CI) & $p$ & $q$ & Estimate (95\\% CI) & $p$ & $q$ \\\\',
        '\\midrule']
    for bi, (fig, mod, scale, d, head) in enumerate(BLOCKS):
        if bi:
            lines.append('\\addlinespace')
        lines.append(f'\\multicolumn{{7}}{{l}}{{\\textit{{{head}}}}} \\\\')
        for step in STEP_ORDER:
            cells = ['0 (root)' if step == '0' else step.replace('_', '\\_')]
            for sex in ['female', 'male']:
                r = ct[(ct.figure == fig) & (ct.modality == mod) & (ct.sex == sex) & (ct.step == step)]
                if not len(r):
                    cells += ['--', '--', '--']; continue
                r = r.iloc[0]
                e, lo, hi = scale * r.effect, scale * (r.effect - 1.96 * r.se), scale * (r.effect + 1.96 * r.se)
                cells += [f'{num(e, d, True)} ({num(lo, d)}, {num(hi, d)})', pfmt(r.p), pfmt(r.bh_within_panel)]
            lines.append(' & '.join(cells) + ' \\\\')
    lines += [
        '\\bottomrule',
        '\\end{tabular}',
        '\\caption{\\footnotesize Donor-level case--control tests per Leiden cluster for Fig.~5e and 5g. For each sex, modality and '
        'cluster, a linear mixed model $y \\sim \\text{case} + \\text{age} + \\text{PMI} + \\text{pH}$ with a donor random intercept was '
        'fitted to the nuclei of that cluster; estimates are case $-$ control differences (ordinal pseudotime units for 5e; published '
        '\\textit{EGR1} eRegulon cell-score units for 5g, region-based scores multiplied by $10^{3}$) with Wald 95\\% confidence intervals '
        'and two-sided $p$-values. $q$, Benjamini--Hochberg adjustment within a sex over the 18 RNA and ATAC clusters (5e) or over the nine '
        'clusters of one modality (5g). Clusters are labeled by their position along the branches, from the root (0) to 4\\_L23 and 4\\_L46 '
        '(Fig.~5b). Female and male donors were analyzed separately. The donor-level test across clusters is shown in Fig.~5d.}',
        '\\label{suptab:fig5_cluster_tests}',
        '\\end{table}']
    out = os.path.join(a.dir, 'suptab_cluster_tests.tex')
    open(out, 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines)); print('saved', out)


if __name__ == '__main__':
    main()
