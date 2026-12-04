"""
Alternative MAGMA analyses of the Fig. 3 consensus sc-compReg targets (2026-12-03; user question: does any alternative H-MAGMA analysis
support the results?). The full grid below was fixed before running and is reported in full (hmagma_alt_summary.csv), not selectively.

  GWAS gene-level statistics ('gwas'):
    hmagma  data/MDD_H_MAGMA/mdd_h_magma.genes.raw   PGC/UKB MDD (Howard et al. 2019, N 500k) with the adult-brain Hi-C annotation (current SI)
    adams   data/FUMA_public_jobs/FUMA_public_job604461/magma.genes.raw   trans-ancestry MDD (Adams et al. 2025, N ~1.03M), FUMA
            positional annotation (the analysis drafted in the commented-out Methods paragraph, main.tex L745-755)
  analyses:
    sets   genome-wide competitive gene-set analysis (as the current SI) of
             tgt_<group>   consensus targets of each sex x cell type (current SI sets)
             ov_<group>    MDD-DN genes among them (the 3b overlap genes; groups with >= 5 genes)
             pooled3c      MDD-DN genes pooled over the groups with MDD-DN enrichment in 3b (the Fig. 3c input)
             mdddn         the complete MDD-DN gene set (reference)
    within per group, gene-property analysis restricted to the genes sc-compReg tested in that group (background = tested genes):
             target        1 = consensus target, 0 = tested but not retained
             lrz           LR statistic as a Z-score (Hawkins-Wixley, lambda 0.2887, median-centred; as the drafted Methods), mean
                           over the 15 runs
  MAGMA covariates for gene size / density / MAC are applied by default in both analyses. p-values one-sided (positive association);
  BH within (gwas x analysis x family).

  python mdd_hmagma_alt.py --stage prep | run [--par 12] | collect
  -> $OUTPATH/downstream/mdd_hmagma/consh4c/alt/
"""
import os
import sys
import argparse
import subprocess
import warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from common import setup_env

ARM = 'consh4c'
MDD_DN = 'ASTON_MAJOR_DEPRESSIVE_DISORDER_DN'


def paths(outpath, datapath):
    return {'hmagma': os.path.join(datapath, 'MDD_H_MAGMA', 'mdd_h_magma.genes.raw'),
            'adams': os.path.join(datapath, 'FUMA_public_jobs', 'FUMA_public_job604461', 'magma.genes.raw')}


def hw_z(lr):
    lam = 0.2887
    z = (np.clip(lr, 0, None) ** lam - 1) / lam
    return z - np.median(z)


def prep(outpath, datapath, d):
    from mdd_enrichment import arm_groups, CONSENSUS_SETS
    from fig3bcd_runs_eval import run_root
    from mdd_great_hmagma import gencode_symbol_map
    from eclare.post_hoc_utils import get_brain_gmt
    gmt, _ = get_brain_gmt(); mdd = set(gmt[MDD_DN])
    sym = gencode_symbol_map(datapath)
    ens = lambda genes: sorted({e for g in genes for e in sym.get(g, ())})
    runs, _ = CONSENSUS_SETS[ARM]
    b = pd.read_csv(os.path.join(outpath, 'downstream', 'mdd_enrichment', f'fig3b_expressed_bg_{ARM}.csv'))
    elig = {f'{r.sex}_{r.celltype}' for r in b.itertuples() if r.padj < 0.05}
    sets, pooled, rows = [], set(), []
    for g, kept, tested in arm_groups(outpath, ARM):
        sets.append(('tgt_' + g, ens(kept)))
        ov = sorted(set(kept) & mdd)
        if len(ov) >= 5:
            sets.append(('ov_' + g, ens(ov)))
        if g in elig:
            pooled |= set(ov)
        ## within-tested covariates: LR Z-score averaged over the runs (genes tested in a run), target indicator
        zs = []
        for r in runs:
            lr = pd.read_pickle(os.path.join(run_root(outpath, r, g), 'groups', g, 'results.pkl'))['LR'].astype(float)
            zs.append(pd.Series(hw_z(lr.values), index=lr.index))
        z = pd.concat(zs, axis=1).mean(axis=1)
        cov = pd.DataFrame({'symbol': z.index, 'lrz': z.values, 'target': z.index.isin(list(kept)).astype(int)})
        cov = cov.assign(gene=cov.symbol.map(lambda s: sorted(sym.get(s, ())))).explode('gene').dropna(subset=['gene'])
        cov = cov.drop_duplicates('gene')
        cov[['gene', 'target', 'lrz']].to_csv(os.path.join(d, f'covar_{g}.txt'), sep='\t', index=False)
        rows.append(dict(group=g, n_tested=len(z), n_covar_genes=len(cov), n_targets=int(cov.target.sum()), n_overlap=len(ov)))
    sets.append(('pooled3c', ens(pooled))); sets.append(('mdddn', ens(mdd)))
    open(os.path.join(d, 'sets.txt'), 'w').write('\n'.join(f'{n} ' + ' '.join(gs) for n, gs in sets) + '\n')
    pd.DataFrame(rows).to_csv(os.path.join(d, 'inputs.csv'), index=False)
    print(pd.DataFrame(rows).to_string(index=False)); print('pooled3c genes', len(pooled), 'eligible', sorted(elig))


def jobs(outpath, datapath, d, eclare_root):
    from glob import glob
    mag = glob(os.path.join(eclare_root, 'magma_v1.10*'))[0] + '/magma'
    out = []
    for gw, raw in paths(outpath, datapath).items():
        out.append(f'{mag} --gene-results {raw} --set-annot {d}/sets.txt --out {d}/{gw}_sets')
        for f in sorted(os.listdir(d)):
            if f.startswith('covar_'):
                g = f[len('covar_'):-4]
                out.append(f'{mag} --gene-results {raw} --gene-covar {d}/{f} --out {d}/{gw}_within_{g}')
    return out


def run(outpath, datapath, d, eclare_root, par):
    from concurrent.futures import ThreadPoolExecutor
    cmds = [c for c in jobs(outpath, datapath, d, eclare_root) if not os.path.exists(c.split('--out ')[1] + '.gsa.out')]
    print(len(cmds), 'MAGMA runs', flush=True)
    def one(c):
        r = subprocess.run(c, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print('done' if r.returncode == 0 else f'FAILED ({r.returncode})', c.split('--out ')[1], flush=True)
    with ThreadPoolExecutor(par) as ex:
        list(ex.map(one, cmds))


def read_gsa(path):
    with open(path) as f:
        skip = next(i for i, l in enumerate(f) if l.startswith('VARIABLE'))
    return pd.read_csv(path, sep=r'\s+', skiprows=skip)


def collect(d):
    from statsmodels.stats.multitest import multipletests
    rows = []
    for gw in ['hmagma', 'adams']:
        t = read_gsa(f'{d}/{gw}_sets.gsa.out')
        for r in t.itertuples():
            fam = r.VARIABLE.split('_')[0] if '_' in r.VARIABLE else r.VARIABLE
            rows.append(dict(gwas=gw, analysis='sets', family=fam, test=r.VARIABLE, group=r.VARIABLE.split('_', 1)[1] if '_' in r.VARIABLE else '',
                             n_genes=r.NGENES, beta=r.BETA, se=r.SE, p=r.P))
        for f in sorted(os.listdir(d)):
            if f.startswith(f'{gw}_within_') and f.endswith('.gsa.out'):
                g = f[len(f'{gw}_within_'):-len('.gsa.out')]
                t = read_gsa(os.path.join(d, f))
                for r in t.itertuples():
                    p2 = r.P   # gene-property covariates: two-sided by default -> one-sided (positive)
                    p1 = p2 / 2 if r.BETA > 0 else 1 - p2 / 2
                    rows.append(dict(gwas=gw, analysis='within', family=r.VARIABLE, test=f'{r.VARIABLE}_{g}', group=g, n_genes=r.NGENES,
                                     beta=r.BETA, se=r.SE, p=p1))
    df = pd.DataFrame(rows)
    df['q'] = np.nan
    for _, idx in df.groupby(['gwas', 'analysis', 'family']).groups.items():
        df.loc[idx, 'q'] = multipletests(df.loc[idx, 'p'], method='fdr_bh')[1]
    df.to_csv(os.path.join(d, 'hmagma_alt_summary.csv'), index=False)
    pd.set_option('display.width', 200)
    print(df.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['prep', 'run', 'collect'], required=True)
    ap.add_argument('--par', type=int, default=12)
    a = ap.parse_args()
    eclare_root, outpath, datapath = setup_env()
    d = os.path.join(outpath, 'downstream', 'mdd_hmagma', ARM, 'alt'); os.makedirs(d, exist_ok=True)
    if a.stage == 'prep':
        prep(outpath, datapath, d)
    elif a.stage == 'run':
        run(outpath, datapath, d, eclare_root, a.par)
    else:
        collect(d)


if __name__ == '__main__':
    main()
