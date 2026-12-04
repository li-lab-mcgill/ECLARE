"""
Fig. 3d alternative (2026-12-02): nucleus-level linear mixed models of gene-set module scores, independent of the pairing and of
sc-compReg. For each sex x cell type, every RNA nucleus of the group (exact sex) is scored with scanpy score_genes on the complete
Brain.GMT term, and the case-control difference is estimated with a random intercept per donor, as the tier-3 model of Fig. 5e/g:
  covars   score ~ case + age + PMI + pH (z-scored) + (1 | donor)
  batch    score ~ case + C(batch) + (1 | donor)          (the DESeq2 design of the network analysis, ~ Batch + Condition)
Scores are standardized within the group (effect in SD units).
  python mdd_modules_lmm.py [--terms ...]  ->  $OUTPATH/downstream/mdd_modules/lmm_tests.csv
"""
import os
import sys
import argparse
import warnings

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_THREADING_LAYER', 'GNU')
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env
from mdd_data import KEYS, SEXES, CELLTYPES, GENES_BY_PEAKS
from mdd_modules import score
from dev_mdd_stats import donor_covariates

TERMS = ['ASTON_MAJOR_DEPRESSIVE_DISORDER_DN', 'Oligodendrocyte_Mature_Darmanis_PNAS_2015', 'FAN_EMBRYONIC_CTX_OLIG',
         'ZHONG_PFC_C4_PTGDS_POS_OPC', 'LEIN_OLIGODENDROCYTE_MARKERS', 'LU_AGING_BRAIN_UP']


def fit(d, formula):
    import statsmodels.formula.api as smf
    for method in (['bfgs', 'nm'], ['powell'], ['cg']):  # as dev_mdd_stats.py (Fig. 5 tier 3), with fallbacks
        m = smf.mixedlm(formula, d, groups=d['donor']).fit(reml=True, method=method)
        se = float(m.bse['case'])
        if np.isfinite(se) and se < 10:
            break
    return dict(effect=float(m.params['case']), se=se, z=float(m.tvalues['case']), p=float(m.pvalues['case']),
                converged=bool(m.converged), method=method[0], donor_var=float(m.cov_re.iloc[0, 0]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--terms', nargs='+', default=TERMS)
    p.add_argument('--min_nuclei', type=int, default=20)
    a = p.parse_args()
    _, outpath, datapath = setup_env()
    from eclare.setup_utils import read_h5ad_without_raw
    from eclare.post_hoc_utils import get_brain_gmt
    gmt, _ = get_brain_gmt()
    rna = read_h5ad_without_raw(os.path.join(datapath, 'mdd_data', f'rna_{GENES_BY_PEAKS}.h5ad'))
    cov = donor_covariates()
    obs = rna.obs
    rows = []
    for sex in SEXES:
        for ct in CELLTYPES:
            m = (obs[KEYS['rna_sex']].astype(str).str.lower() == sex) & obs[KEYS['rna_celltype']].astype(str).str.startswith(ct)
            sub = rna[m.values].copy()
            base = sub.obs[[KEYS['rna_subject'], KEYS['rna_condition'], KEYS['rna_batch']]].astype(str).copy()
            base.columns = ['donor', 'condition', 'batch']
            base['case'] = (base['condition'] == 'Case').astype(int)
            n = base.groupby('donor').size(); base = base[base.donor.isin(n.index[n >= a.min_nuclei])]
            base = base.join(cov[['age_z', 'pmi_z', 'ph_z']], on='donor')
            for term in a.terms:
                genes = [g for g in gmt[term] if g in sub.var_names]
                d = base.copy()
                s = pd.Series(score(sub, genes), index=sub.obs_names).reindex(d.index)
                d['score'] = (s - s.mean()) / s.std()
                r = dict(group=f'{sex}_{ct}', sex=sex, celltype=ct, term=term, n_genes=len(genes), n_nuclei=len(d),
                         n_case=int(d.groupby('donor').case.first().sum()), n_control=int((1 - d.groupby('donor').case.first()).sum()))
                for name, formula, dd in [('covars', 'score ~ case + age_z + pmi_z + ph_z', d.dropna(subset=['age_z', 'pmi_z', 'ph_z'])),
                                          ('batch', 'score ~ case + C(batch)' if d.batch.nunique() > 1 else 'score ~ case', d)]:
                    try:
                        rows.append({**r, 'model': name, 'n_donors': int(dd.donor.nunique()), **fit(dd, formula)})
                    except Exception as e:
                        rows.append({**r, 'model': name, 'error': str(e)[:120]})
            print(f'{sex}_{ct} done', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outpath, 'downstream', 'mdd_modules', 'lmm_tests.csv'), index=False)
    print(df.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
