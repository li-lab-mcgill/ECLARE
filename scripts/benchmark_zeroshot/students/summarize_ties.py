"""
Summary of rescore_ties.py: strict (published) vs tie-aware 1-FOSCTTM and latent collapse, per method / config.
  python summarize_ties.py -> $OUTPATH/student_regime/collapse/{ties_summary.md, ties_by_method.csv}
Tables: Fig. 2a zero-shot (06084010), native benchmark (08111004; paired targets), student-regime configs (paired targets, rep 0 unless
all reps), the collapse-fix configs vs the current new regime and the published regime. MDD rows: collapse only (unpaired).
"""
import os
import numpy as np
import pandas as pd

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
D = os.path.join(OUTPATH, 'student_regime', 'collapse')
COLS = ['n', 'foscttm_strict', 'foscttm_tieaware', 'delta', 'max_delta', 'med_active', 'frac_le3', 'frac_dup']


def agg(g):
    paired = g[g.foscttm_strict.notna()]
    return pd.Series(dict(n=len(g), foscttm_strict=paired.foscttm_strict.mean(), foscttm_tieaware=paired.foscttm_tieaware.mean(),
                          delta=(paired.foscttm_tieaware - paired.foscttm_strict).mean(),
                          max_delta=(paired.foscttm_tieaware - paired.foscttm_strict).min(),
                          med_active=np.nanmean((g.rna_med_active + g.atac_med_active) / 2),
                          frac_le3=np.nanmean((g.rna_frac_le3 + g.atac_frac_le3) / 2), frac_dup=np.nanmean((g.rna_frac_dup + g.atac_frac_dup) / 2)))


def main():
    t = pd.read_csv(os.path.join(D, 'ties_long.csv'))
    t = t[t.get('error').isna()] if 'error' in t else t
    t['variant'] = t.file.str.replace('latents_target_eval', '').str.replace('.npz', '').replace('', 'eval')
    t['key'] = t.method + np.where(t.variant != 'eval', ':' + t.variant, '')
    paired = t[t.target != 'MDD']
    md = ['# Tie-aware 1-FOSCTTM and latent collapse (stored evaluation latents)', '',
          'foscttm_strict = 1 - FOSCTTM as published (ties with the true partner count as matches); foscttm_tieaware = ties counted as '
          'half; delta = tie-aware - strict (mean), max_delta = most negative leaf; med_active = median active latent units (mean of RNA, '
          'ATAC); frac_le3 = nuclei with <= 3 active units; frac_dup = nuclei on a point shared with another nucleus (same modality). '
          'Means over leaves (target x source x replicate) on the paired targets.', '']
    out = []
    for bench, title in [('zeroshot', 'Fig. 2a zero-shot (06084010)'), ('native', 'Native benchmark (08111004)'),
                         ('student_regime', 'Student-regime configs')]:
        g = paired[paired.bench == bench].groupby('key').apply(agg)
        g = g.sort_values('delta')
        g.insert(0, 'bench', bench); out.append(g.reset_index())
        md += [f'## {title}', '', g.drop(columns='bench').reset_index().to_markdown(index=False, floatfmt='.3f'), '']
    mdd = t[t.target == 'MDD'].groupby('key').apply(agg)[['n', 'med_active', 'frac_le3', 'frac_dup']]
    md += ['## MDD (unpaired: collapse only)', '', mdd.reset_index().to_markdown(index=False, floatfmt='.3f'), '']
    pd.concat(out).to_csv(os.path.join(D, 'ties_by_method.csv'), index=False)
    open(os.path.join(D, 'ties_summary.md'), 'w').write('\n'.join(md))
    print('\n'.join(md[:40]))


if __name__ == '__main__':
    main()
