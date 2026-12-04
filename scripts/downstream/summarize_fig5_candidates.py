"""
One table per Fig. 5 candidate embedding (2026-11-14): health (collapse, dead units), similarity to the published Fig. 5b, and whether the
Fig. 5 statistics hold (fig5_new_regime.py --tag <tag> --latents ...).
  5e cluster level  published HAC test (one-sided), female / male, per branch x modality: number of the 4 female tests with p < 0.05, worst
                    female p, number of male tests with p < 0.05
  5e donor level    tier-2 primary composite (all donors), female effect, CI and p (published clusters: +1.5, p 0.36)
  5g donor level    EGR1 tier-2 primary composite, female effect and p; RNA-only rows
  5c                largest |case - control| neighbour-pseudotime difference over imputed labels; share imputed postnatal EN
  branches          clusters on the L2/3 and L4-6 paths, share of MDD nuclei on them
  python summarize_fig5_candidates.py [--tags collapse_stats ...] -> $OUTPATH/downstream/dev_mdd/collapse/fig5_candidates_summary.{md,csv}
"""
import os
import argparse
import numpy as np
import pandas as pd

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
DM = os.path.join(OUTPATH, 'downstream', 'dev_mdd')
C = os.path.join(DM, 'collapse')
PRIMARY = 'primary: composite, all donors'


def stats_rows(tag):
    d = os.path.join(DM, tag)
    if not os.path.exists(os.path.join(d, 'summary.csv')):
        return pd.DataFrame()
    s = pd.read_csv(os.path.join(d, 'summary.csv')); t = pd.read_csv(os.path.join(d, 'tier2.csv'))
    c = pd.read_csv(os.path.join(d, 'fig5c.csv')) if os.path.exists(os.path.join(d, 'fig5c.csv')) else pd.DataFrame(columns=['arm'])
    rows = []
    for arm, g in s.groupby('arm', sort=False):
        e = g[g.outcome == 'fig5e_pseudotime']
        f, m = e[e.sex == 'female'], e[e.sex == 'male']
        r = dict(arm=arm, tag=tag, e5_female_sig=f'{int((f.p_one_sided < 0.05).sum())}/{len(f)}', e5_female_worst_p=f.p_one_sided.max(),
                 e5_female_beta=f'{f.beta.min():.1f} to {f.beta.max():.1f}', e5_male_sig=f'{int((m.p_one_sided < 0.05).sum())}/{len(m)}')
        for outcome, key in [('fig5e_pseudotime', 'e5_donor'), ('fig5g_egr1', 'g5_donor'), ('fig5g_egr1_rna_only', 'g5_rna_donor')]:
            for sex in ['female', 'male']:
                x = t[(t.arm == arm) & (t.outcome == outcome) & (t.sex == sex) & (t.analysis == PRIMARY)]
                if len(x):
                    x = x.iloc[0]
                    r[f'{key}_{sex}'] = f'{x.effect:+.2f} [{x.ci_low:.2f}, {x.ci_high:.2f}] p {x.p:.3f}'
                    r[f'{key}_{sex}_p'] = x.p
        cc = c[c.arm == arm]
        if len(cc):
            r['c5_max_abs_diff'] = float((cc.case - cc.control).abs().max())
        bm = os.path.join(d, f'branch_map_{arm}.csv')
        if os.path.exists(bm):
            b = pd.read_csv(bm)
            r['n_L23'] = int((b.branch == 'L23').sum()); r['n_L46'] = int((b.branch == 'L46').sum())
            r['share_on_paths'] = float(b[b.branch.isin(['L23', 'L46', 'root'])].n.sum() / b.n.sum())
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tags', nargs='+', default=None, help='default: new_regime and every collapse_stats* folder')
    a = p.parse_args()
    if a.tags is None:
        a.tags = ['new_regime'] + sorted(t for t in os.listdir(DM) if t.startswith('collapse_stats'))
    st = pd.concat([stats_rows(t) for t in a.tags], ignore_index=True)
    st['arm'] = st.arm.replace({'N': 'N0'})
    cand = pd.read_csv(os.path.join(C, 'candidates.csv'))
    dead = pd.read_csv(os.path.join(C, 'dead_units.csv')) if os.path.exists(os.path.join(C, 'dead_units.csv')) else None
    if dead is not None:
        dj = dead.groupby('job').dead_any.max()
        cand['dead_max'] = cand.job.map(dj)
    keep = ['arm', 'job', 'mode', 'med_active', 'frac_dup', 'dead_max', 'n_pcs', 'pt_smooth_mdd', 'leiden_ari', 'label_agree', 'paga_rho', 'layout_rho', 'similarity',
            'mix_modality', 'mix_pfc_zhu', 'imputed_postnatal_EN']
    df = cand[[k for k in keep if k in cand]].merge(st, on='arm', how='left')
    df.to_csv(os.path.join(C, 'fig5_candidates_summary.csv'), index=False)
    cols1 = [k for k in keep if k in df]
    cols2 = ['arm', 'e5_female_sig', 'e5_female_worst_p', 'e5_female_beta', 'e5_male_sig', 'e5_donor_female', 'e5_donor_male', 'g5_donor_female',
             'g5_rna_donor_female', 'g5_donor_male', 'c5_max_abs_diff', 'n_L23', 'n_L46', 'share_on_paths']
    md = ['# Fig. 5 candidate embeddings', '',
          'Health: med_active = median active latent units (of 64), frac_dup = nuclei on a shared identical point, dead_max = largest share of '
          'nuclei (per dataset x modality) with an all-zero hidden layer in eval mode (their latent ignores their data). Similarity to the '
          'published Fig. 5 (stored embedding): Leiden ARI, imputed-label agreement (MDD), PAGA connectivity Spearman, UMAP centroid-layout '
          'Spearman; similarity = mean percentile of the four. Published model re-embedded with dropout (P_on) = re-run ceiling.', '',
          df[cols1].round(3).to_markdown(index=False), '',
          '## Fig. 5 statistics per embedding', '',
          '5e cluster level = published HAC test, female tests with one-sided p < 0.05 (of branch x modality); donor level = tier-2 primary '
          'composite (published clusters: female +1.54 [-1.79, 4.87] p 0.357); 5g = EGR1 score, tier-2 primary composite (published '
          'clusters: female p 0.025, RNA rows p 0.010).', '',
          df[[c for c in cols2 if c in df]].dropna(subset=['e5_female_sig']).round(3).to_markdown(index=False), '']
    open(os.path.join(C, 'fig5_candidates_summary.md'), 'w').write('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
