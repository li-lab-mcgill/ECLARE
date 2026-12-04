"""
Fig. 5e / 5g tier-3 estimate with both sexes pooled (canvas note fig5e-male-j9, 2026-12-02: "would the stats be stronger for male +
female aggregation?"). Same model family as tiered_inference.tier3 (donor random intercept, donor x modality variance component for the
joint model, age / PMI / pH), on all donors, with sex-specific cluster x modality intercepts (C(cell), cell = sex_modality_cluster) so the
case coefficient is the common case-control shift; the female-only and male-only fits and the sex x case interaction are in tier3.csv.
Clusters and paths are read from the Fig. 5 checkpoint (clusters.csv.gz, paths.csv of fig5_final.py), no graph rebuild.
  python fig5_pooled_sex.py [--dir .../fig5_final/Lw01e8s0_off/joint9_r0.113] -> <dir>/tier3_pooled_sex.csv
"""
import os, sys, argparse, warnings
warnings.filterwarnings('ignore')
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dev_mdd_stats import target_obs, egr1_obs
from tiered_inference import fit_lmm, ci_row

D = os.path.join(os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs'), 'downstream', 'dev_mdd', 'branch', 'fig5_final',
                 'Lw01e8s0_off', 'joint9_r0.113')


def main():
    p = argparse.ArgumentParser(); p.add_argument('--dir', default=D); a = p.parse_args()
    import anndata
    cl = pd.read_csv(os.path.join(a.dir, 'clusters.csv.gz'), index_col=0)['cluster'].astype(str)
    ## rows follow the reference order; PFC_Zhu and MDD share some nucleus names, so keep the MDD rows (fixed graph, same order)
    sot = anndata.read_h5ad(os.path.join(os.path.dirname(a.dir), 'graph.h5ad'), backed='r').obs['source_or_target'].astype(str).values
    assert len(sot) == len(cl)
    cl = cl[sot == 'target']; assert cl.index.is_unique
    paths = pd.read_csv(os.path.join(a.dir, 'paths.csv'))
    on = sorted(set(paths.loc[paths['step'].fillna('') != '', paths.columns[0]].astype(str)))
    rows = []
    for label, obs, value, rna_only in [('fig5e_pseudotime', target_obs(), 'pt', False), ('fig5g_egr1', egr1_obs(), 'score_z', True)]:
        o = obs.copy(); o['modality'] = o['modality'].astype(str); o['leiden'] = cl.reindex(o.index).values; o = o[o.leiden.isin(on)]
        d0 = o.dropna(subset=['age_z', 'pmi_z', 'ph_z']).copy()
        d0['cell'] = d0['Sex'].astype(str) + '_' + d0['modality'] + '_' + d0['leiden']
        specs = [('joint LMM + age + PMI + pH, sexes pooled', d0, {'mod': '0 + C(modality)'})]
        if rna_only:
            specs += [('RNA-only LMM + age + PMI + pH, sexes pooled', d0[d0.modality == 'RNA'], None)]
        for name, d, vc in specs:
            x = d.assign(y=d[value])
            fit, icc = fit_lmm('y ~ case + age_z + pmi_z + ph_z + C(cell)', x, vc=vc)
            rows.append(dict(outcome=label, model=name, sex='female + male', n_nuclei=len(x), n_donors=x.donor.nunique(),
                             **ci_row(float(fit.params['case']), float(fit.bse['case'])), icc=icc, converged=bool(fit.converged)))
            print(label, name, f"{fit.params['case']:.3g} p={fit.pvalues['case']:.3g}", flush=True)
    r = pd.DataFrame(rows); r.to_csv(os.path.join(a.dir, 'tier3_pooled_sex.csv'), index=False)
    pd.set_option('display.width', 220); print(r.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
