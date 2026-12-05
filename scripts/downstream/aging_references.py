"""
orthogonal validation: orthogonal checks of the Fig. 5 interpretation (later developmental / older molecular state in female MDD cases) with
references that do not involve PFC_Zhu (the developmental teacher and the CORAL training data).

  velmeshev   developmental-to-adult clock from an independent atlas: ridge regression of log10(age in days since conception)
              on the excitatory-lineage nuclei of Velmeshev et al. 2023 (118 individuals, 2nd trimester to ~54 years),
              genes shared with MDD, z-scored within each dataset; individual-grouped CV in the atlas; applied to all MDD ExN
              nuclei; donor means.
  adult       adult transcriptomic aging clock trained on the MDD control donors only (ridge on ExN nuclei, target = donor
              age, donor-grouped 5-fold CV: controls get out-of-fold predictions, cases the mean of the 5 fold models); donor
              means; age gap = predicted - chronological age.
Tests per sex (donor level): predicted age ~ chronological age (does the clock work), clock ~ case + age (case shift),
correlation with the donor-mean CORAL ordinal pseudotime of the Fig. 5 nuclei.

  python aging_references.py  -> $OUTPATH/downstream/dev_mdd/stats/{aging_clocks_donors.csv, aging_clocks_tests.csv}
"""
import os
import sys
import warnings

os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'
os.environ['MKL_THREADING_LAYER'] = 'GNU'
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env
from dev_mdd_stats import target_obs, donor_covariates, SCOPES

N_HVG = 2000
ALPHAS = np.logspace(0, 5, 11)


def log(msg):
    import time
    print(f'{time.strftime("%H:%M:%S")} {msg}', flush=True)


def zscore_cols(X, mu=None, sd=None):
    X = np.asarray(X.todense() if sp.issparse(X) else X, dtype=np.float32)
    mu = X.mean(0) if mu is None else mu
    sd = X.std(0) + 1e-6 if sd is None else sd
    return (X - mu) / sd, mu, sd


def load_mdd_exn():
    from eclare.setup_utils import read_h5ad_without_raw
    _, _, datapath = setup_env()
    rna = read_h5ad_without_raw(os.path.join(datapath, 'mdd_data', 'rna_17563_by_100000.h5ad'))
    rna = rna[rna.obs['ClustersMapped'].astype(str) == 'ExN'].copy()
    rna.obs['donor'] = rna.obs['OriginalSub'].astype(str); rna.obs['sex'] = rna.obs['Sex'].astype(str).str.lower()
    rna.obs['case'] = (rna.obs['Condition'].astype(str) == 'Case').astype(int)
    return rna


def load_velmeshev(genes, n=60000, seed=0):
    import anndata, h5py
    _, _, datapath = setup_env()
    d = os.path.join(datapath, 'Cortex_Velmeshev')
    meta = pd.read_csv(os.path.join(d, 'ExNeu_meta.tsv'), sep='\t', usecols=['Cell_ID', 'Age_(days)', 'Individual'], low_memory=False)
    with h5py.File(os.path.join(d, 'rna.h5ad'), 'r') as h:
        obs_names = pd.Index(h['obs/_index'][:].astype(str))
        fn = h['var/feature_name']; names = np.asarray(fn['categories'][:].astype(str))[fn['codes'][:]]
    meta = meta[meta['Cell_ID'].isin(obs_names)]
    rng = np.random.default_rng(seed)
    ## balance individuals: at most n / 118 * 2 nuclei per individual
    cap = int(2 * n / meta['Individual'].nunique())
    meta = meta.groupby('Individual', group_keys=False).apply(lambda x: x.sample(min(len(x), cap), random_state=seed))
    meta = meta.sample(min(n, len(meta)), random_state=seed)
    idx = np.sort(obs_names.get_indexer(meta['Cell_ID']))
    a = anndata.read_h5ad(os.path.join(d, 'rna.h5ad'), backed='r')
    sym = pd.Index(names)
    keep = [g for g in genes if g in set(sym)]
    cols = sym.get_indexer(keep)
    X = a[idx].to_memory().X[:, cols]
    m = meta.set_index('Cell_ID').loc[obs_names[idx]]
    return X, pd.Index(keep), m


def ridge_cv(X, y, groups, n_splits=5):
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold
    oof = np.zeros(len(y)); models = []
    for tr, te in GroupKFold(n_splits).split(X, y, groups):
        m = RidgeCV(alphas=ALPHAS).fit(X[tr], y[tr]); oof[te] = m.predict(X[te]); models.append(m)
    return oof, models


def tests(dm, clock_col, pt):
    import statsmodels.formula.api as smf
    rows = []
    for sex in ['female', 'male', 'all']:
        x = dm if sex == 'all' else dm[dm.sex == sex]
        x = x.dropna(subset=[clock_col, 'age'])
        r_age = spearmanr(x[clock_col], x['age'])
        r_age_ctrl = spearmanr(x.loc[x.case == 0, clock_col], x.loc[x.case == 0, 'age'])
        form = f'{clock_col} ~ case + age' + (' + C(sex)' if sex == 'all' else '')
        f = smf.ols(form, x).fit(); ci = f.conf_int().loc['case']
        f2 = smf.ols(form + ' + pmi + ph', x.dropna(subset=['pmi', 'ph'])).fit()
        xp = x.join(pt, how='inner')
        rows.append(dict(clock=clock_col, sex=sex, n_donors=len(x), n_case=int(x.case.sum()),
                         rho_age_all=r_age[0], p_age_all=r_age[1], rho_age_controls=r_age_ctrl[0], p_age_controls=r_age_ctrl[1],
                         case_effect_age_adj=float(f.params['case']), ci_low=float(ci[0]), ci_high=float(ci[1]), case_p_age_adj=float(f.pvalues['case']),
                         case_p_age_pmi_ph_adj=float(f2.pvalues['case']),
                         rho_with_ordinal_pt_rna=spearmanr(xp[clock_col], xp['pt_RNA'], nan_policy='omit')[0] if 'pt_RNA' in xp else np.nan,
                         p_with_ordinal_pt_rna=spearmanr(xp[clock_col], xp['pt_RNA'], nan_policy='omit')[1] if 'pt_RNA' in xp else np.nan,
                         rho_with_ordinal_pt_atac=spearmanr(xp[clock_col], xp['pt_ATAC'], nan_policy='omit')[0] if 'pt_ATAC' in xp else np.nan,
                         p_with_ordinal_pt_atac=spearmanr(xp[clock_col], xp['pt_ATAC'], nan_policy='omit')[1] if 'pt_ATAC' in xp else np.nan))
    return rows


def main():
    _, outpath, _ = setup_env()
    out = os.path.join(outpath, 'downstream', 'dev_mdd', 'stats')
    mdd = load_mdd_exn(); log(f'MDD ExN nuclei {mdd.n_obs}, donors {mdd.obs.donor.nunique()}')
    ## genes: MDD HVGs among ExN (by variance), shared with the atlas later
    Xm = mdd.X.tocsr() if sp.issparse(mdd.X) else sp.csr_matrix(mdd.X)
    var = np.asarray(Xm.power(2).mean(0)).ravel() - np.asarray(Xm.mean(0)).ravel() ** 2
    cand = mdd.var_names[np.argsort(var)[::-1][:4 * N_HVG]]

    ## 1. adult clock on MDD controls (donor-grouped CV)
    hv = cand[:N_HVG]; gi = mdd.var_names.get_indexer(hv)
    Z, _, _ = zscore_cols(Xm[:, gi])
    o = mdd.obs
    ctrl = (o.case == 0).values
    y = o['Age'].astype(float).values
    oof, models = ridge_cv(Z[ctrl], y[ctrl], o.loc[ctrl, 'donor'].values)
    pred = np.zeros(len(y)); pred[ctrl] = oof
    pred[~ctrl] = np.mean([m.predict(Z[~ctrl]) for m in models], 0)
    log(f'adult clock: nucleus-level OOF r (controls) = {np.corrcoef(oof, y[ctrl])[0, 1]:.3f}; alphas {[m.alpha_ for m in models]}')
    o = o.assign(adult_clock=pred)
    del Z

    ## 2. Velmeshev clock
    Xv, genes_v, mv = load_velmeshev(list(cand))
    genes_v = genes_v[:N_HVG]; Xv = Xv[:, :N_HVG]
    log(f'Velmeshev nuclei {Xv.shape[0]}, individuals {mv.Individual.nunique()}, shared genes {len(genes_v)}')
    Zv, _, _ = zscore_cols(Xv)
    yv = np.log10(mv['Age_(days)'].astype(float).values)
    oofv, mods = ridge_cv(Zv, yv, mv['Individual'].astype(str).values)
    ind = pd.DataFrame({'y': yv, 'p': oofv, 'ind': mv['Individual'].astype(str).values}).groupby('ind').mean()
    log(f'Velmeshev clock: nucleus OOF r = {np.corrcoef(oofv, yv)[0, 1]:.3f}; individual-level r = {np.corrcoef(ind.y, ind.p)[0, 1]:.3f}')
    from sklearn.linear_model import RidgeCV
    full = RidgeCV(alphas=ALPHAS).fit(Zv, yv)
    Zm, _, _ = zscore_cols(Xm[:, mdd.var_names.get_indexer(genes_v)])
    o['velmeshev_clock_log10days'] = full.predict(Zm)
    o['velmeshev_clock_years'] = (10 ** o['velmeshev_clock_log10days'] - 270) / 365.25
    del Zm, Zv

    ## donor level
    cov = donor_covariates()
    dm = o.groupby('donor').agg(sex=('sex', 'first'), case=('case', 'first'), n=('case', 'size'), adult_clock=('adult_clock', 'mean'),
                                 velmeshev_clock=('velmeshev_clock_log10days', 'mean'), velmeshev_years=('velmeshev_clock_years', 'mean'))
    dm = dm[dm.n >= 20].join(cov[['age', 'pmi', 'ph']])
    dm['adult_age_gap'] = dm['adult_clock'] - dm['age']
    t = target_obs(); t = t[t.leiden.isin(SCOPES['both'])]
    pt = t.groupby(['donor', 'modality'])['pt'].mean().unstack(); pt.columns = [f'pt_{c}' for c in pt.columns]
    dm.join(pt).to_csv(os.path.join(out, 'aging_clocks_donors.csv'))
    rows = []
    for c in ['adult_clock', 'velmeshev_clock']:
        rows += tests(dm, c, pt)
    res = pd.DataFrame(rows); res.to_csv(os.path.join(out, 'aging_clocks_tests.csv'), index=False)
    pd.set_option('display.width', 250)
    print(res.round(3).to_string())


if __name__ == '__main__':
    main()
