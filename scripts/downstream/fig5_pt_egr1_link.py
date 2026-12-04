"""
Does a donor's developmental state (Fig. 5e ordinal pseudotime) track its EGR1 eRegulon activity (Fig. 5g), and is the link a
sequencing-depth / quality artefact? (2026-12-03, candidate replacement for Fig. 5d.)
Both quantities are measured on the same MDD RNA nuclei (CORAL on RNA features; SCENIC+ gene-based AUC), so a shared technical driver
(UMI depth, detected genes, mitochondrial fraction, chemistry v2/v3, sequencing batch) could produce a correlation. Checks:
  1. nucleus level: Spearman of pseudotime and EGR1 score with each QC variable (RNA nuclei on the branch paths)
  2. donor level: donor means (cluster-adjusted, as tiered_inference) of RNA pseudotime vs RNA EGR1, raw and adjusted for age, case,
     sex, then additionally for donor-mean QC (log UMI, log genes, %mt) and chemistry
  3. within donor (nucleus level): LMM EGR1 ~ pt + cluster + QC + (1 | donor) - the link inside donors, net of depth
  4. cross-modality: ATAC-nuclei pseudotime (other nuclei, other assay) vs RNA EGR1 at donor level
  python fig5_pt_egr1_link.py [--dir <fig5_final variant>]  -> <dir>/pt_egr1_link/{nucleus_qc.csv, donor_models.csv, donors.csv, lmm.csv}
"""
import os, sys, argparse, warnings
os.environ.setdefault('MKL_THREADING_LAYER', 'GNU'); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, anndata, statsmodels.formula.api as smf
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dev_mdd import load_reference
from dev_mdd_stats import target_obs, egr1_obs
from fig5_final_tiers import variant_paths

OUT = os.path.join(os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs'), 'downstream', 'dev_mdd', 'branch',
                   'fig5_final', 'Lw01e8s0_off', 'joint9_r0.113')
DATA = os.environ.get('DATAPATH', '/home/mcb/users/dmannk/scMultiCLIP/data')


def centred(d, col):
    """Cluster-centred value (value - cluster mean), as the donor components of tiered_inference."""
    return d[col] - d.groupby('leiden')[col].transform('mean')


def main():
    a = argparse.ArgumentParser(); a.add_argument('--dir', default=OUT); a = a.parse_args()
    out = os.path.join(a.dir, 'pt_egr1_link'); os.makedirs(out, exist_ok=True)
    ref = load_reference(); tgt = (ref.obs.source_or_target == 'target').values
    cl = pd.read_csv(os.path.join(a.dir, 'clusters.csv.gz'), index_col=0, dtype={'cluster': str})
    cl_of = pd.Series(cl['cluster'].values[tgt], index=ref.obs_names[tgt])
    paths = variant_paths(a.dir); on = sorted(set(sum(paths.values(), [])))
    o = target_obs(); o['modality'] = o['modality'].astype(str); o['leiden'] = cl_of.reindex(o.index).values; o = o[o.leiden.isin(on)]
    e = egr1_obs(); e = e[e.modality == 'RNA']
    qc = anndata.read_h5ad(os.path.join(DATA, 'mdd_data', 'rna_6816_by_55284_aligned_source_PFC_Zhu.h5ad'), backed='r').obs
    qc = qc[['nCount_RNA', 'nFeature_RNA', 'percent.mt', 'Chemistry', 'Batch']]
    qc = qc[~qc.index.duplicated()]
    r = o[o.modality == 'RNA'].join(e[['score']], how='inner').join(qc, how='inner')
    r['log_umi'] = np.log10(r.nCount_RNA.astype(float)); r['log_genes'] = np.log10(r.nFeature_RNA.astype(float))
    r['mt'] = r['percent.mt'].astype(float); r['sex'] = r.Sex.astype(str).str.lower()
    print('RNA nuclei with pseudotime, EGR1 score and QC:', len(r), 'donors', r.donor.nunique(), flush=True)

    ## 1. nucleus level
    rows = []
    for v in ['log_umi', 'log_genes', 'mt']:
        for y in ['pt', 'score']:
            s = spearmanr(r[v], r[y]); rows.append(dict(level='nucleus', x=v, y=y, rho=s.correlation, p=s.pvalue, n=len(r)))
            s = spearmanr(centred(r, v), centred(r, y)); rows.append(dict(level='nucleus, cluster-centred', x=v, y=y, rho=s.correlation, p=s.pvalue, n=len(r)))
    s = spearmanr(centred(r, 'pt'), centred(r, 'score')); rows.append(dict(level='nucleus, cluster-centred', x='pt', y='score', rho=s.correlation, p=s.pvalue, n=len(r)))
    nq = pd.DataFrame(rows); nq.to_csv(os.path.join(out, 'nucleus_qc.csv'), index=False)

    ## 2. donor level (cluster-centred donor means of the same RNA nuclei)
    for c in ['pt', 'score', 'log_umi', 'log_genes', 'mt']:
        r[c + '_c'] = centred(r, c)
    d = r.groupby('donor').agg(pt=('pt_c', 'mean'), egr1=('score_c', 'mean'), log_umi=('log_umi_c', 'mean'), log_genes=('log_genes_c', 'mean'),
                               mt=('mt_c', 'mean'), n=('pt', 'size'), sex=('sex', 'first'), case=('case', 'first'), age=('age', 'first'),
                               chem=('Chemistry', lambda x: x.astype(str).mode().iloc[0]), batch=('Batch', lambda x: x.astype(str).mode().iloc[0]))
    at = o[o.modality == 'ATAC'].copy(); at['pt_c'] = centred(at, 'pt')
    d = d.join(at.groupby('donor')['pt_c'].mean().rename('pt_atac'))
    d = d[d.n >= 10]
    d.to_csv(os.path.join(out, 'donors.csv'))
    print(d.groupby(['sex', 'chem']).size())
    rows = []
    def fit(name, f, dd, key='pt'):
        m = smf.ols(f, dd).fit(); rows.append(dict(model=name, formula=f, n=len(dd), beta=m.params[key], ci_low=m.conf_int().loc[key, 0],
                                                   ci_high=m.conf_int().loc[key, 1], p=m.pvalues[key]))
    for sx, dd in [('female', d[d.sex == 'female']), ('male', d[d.sex == 'male']), ('both', d)]:
        s = spearmanr(dd.pt, dd.egr1); rows.append(dict(model=f'{sx}: Spearman', formula='egr1 ~ pt', n=len(dd), beta=s.correlation, p=s.pvalue))
        for v in ['log_umi', 'log_genes', 'mt']:
            for y in ['pt', 'egr1']:
                s = spearmanr(dd[v], dd[y]); rows.append(dict(model=f'{sx}: Spearman QC', formula=f'{y} ~ {v}', n=len(dd), beta=s.correlation, p=s.pvalue))
        sexterm = ' + C(sex)' if sx == 'both' else ''
        fit(f'{sx}: + age, case', f'egr1 ~ pt + age + case{sexterm}', dd)
        fit(f'{sx}: + age, case, QC', f'egr1 ~ pt + age + case + log_umi + log_genes + mt{sexterm}', dd)
        fit(f'{sx}: + age, case, QC, chemistry', f'egr1 ~ pt + age + case + log_umi + log_genes + mt + C(chem){sexterm}', dd)
        da = dd.dropna(subset=['pt_atac'])
        s = spearmanr(da.pt_atac, da.egr1); rows.append(dict(model=f'{sx}: Spearman, ATAC pseudotime', formula='egr1 ~ pt_atac', n=len(da), beta=s.correlation, p=s.pvalue))
        fit(f'{sx}: ATAC pseudotime + age, case, QC', f'egr1 ~ pt_atac + age + case + log_umi + log_genes + mt{sexterm}', da, key='pt_atac')
    dm = pd.DataFrame(rows); dm.to_csv(os.path.join(out, 'donor_models.csv'), index=False)

    ## 3. within donor, nucleus level
    rows = []
    z = r.copy()
    for c in ['pt', 'score', 'log_umi', 'log_genes', 'mt']:
        z[c] = (z[c] - z[c].mean()) / z[c].std()
    for sx, zz in [('female', z[z.sex == 'female']), ('male', z[z.sex == 'male']), ('both', z)]:
        for name, f in [('pt + cluster', 'score ~ pt + C(leiden)'), ('pt + cluster + QC', 'score ~ pt + C(leiden) + log_umi + log_genes + mt')]:
            m = smf.mixedlm(f, zz, groups=zz['donor']).fit(reml=True)
            rows.append(dict(sex=sx, model=name, n=len(zz), beta_sd=m.params['pt'], ci_low=m.conf_int().loc['pt', 0], ci_high=m.conf_int().loc['pt', 1], p=m.pvalues['pt']))
    lm = pd.DataFrame(rows); lm.to_csv(os.path.join(out, 'lmm.csv'), index=False)
    pd.set_option('display.width', 220); f = lambda x: f'{x:.3g}'
    print(nq.to_string(float_format=f)); print(dm.to_string(float_format=f)); print(lm.to_string(float_format=f)); print('outputs in', out)


if __name__ == '__main__':
    main()
