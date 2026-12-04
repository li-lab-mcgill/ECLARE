"""
Fig. 3b-3d evidence across sc-compReg runs (2026-12-02, user request): how reproducible are the MDD-DN (and other gene-set) results of
Fig. 3b (enrichment per sex x cell type), 3c (two-step enrichment of the pooled MDD-DN genes) and 3d (module scores of complete gene
sets, SEACells as units) across independent runs of the pairing / SEACell / sc-compReg pipeline.

Run sets (mdd_grn.py arms, all 14 groups):
  h4      the five Fig. 3 students (P0lB seeds 0-4; four human brain teachers, dropout off) x three SEACell seeds (run_consensus_h4.sh)
  h4x     the same students, male groups with exact sex matching (run_consensus_h4x.sh; the analysis settings of the manuscript match
          'male' as a substring, so its male groups pool all donors)
  random  random pairing within group (C0, C1), negative control: sc-compReg's gene prioritization is largely RNA-driven
  old8    the earlier eight-run consensus (published student and package students)
  fixed   pairs of runs with the original vs corrected settings (exact sex, Spearman peak-gene correlation): P2/P2x, N6/N6x, C0/C0x
Outputs ($OUTPATH/downstream/mdd_enrichment/runs_eval/): enrich_long.csv (run x group x term), fig3c_long.csv (run x term),
  modules_long.csv (run x group x term), summary tables (*_summary.csv) and summary.md.
  python fig3bcd_runs_eval.py [--sets h4 random old8 fixed] [--skip_modules]
"""
import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2'); os.environ.setdefault('OMP_NUM_THREADS', '2'); os.environ.setdefault('MKL_THREADING_LAYER', 'GNU')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from common import setup_env
from mdd_enrichment import arm_groups, relabelled_deseq2, enrichr, MDD_DN, N_GROUPS, ECLARE_RUNS, H4_RUNS, COMPOSITE
from mdd_data import SEXES, CELLTYPES, CONDITIONS

TERMS = [MDD_DN, 'FAN_EMBRYONIC_CTX_OLIG', 'ZHONG_PFC_C4_PTGDS_POS_OPC', 'LEIN_OLIGODENDROCYTE_MARKERS',
         'Oligodendrocyte_Mature_Darmanis_PNAS_2015', 'DESCARTES_MAIN_FETAL_OLIGODENDROCYTES', 'DESCARTES_FETAL_CEREBRUM_OLIGODENDROCYTES',
         'LU_AGING_BRAIN_UP', 'COLIN_PILOCYTIC_ASTROCYTOMA_VS_GLIOBLASTOMA_UP', 'BLALOCK_ALZHEIMERS_DISEASE_UP',
         'Gandal_2018_Schizophrenia_Upregulated_Cortex', 'Gandal_2018_BipolarDisorder_Upregulated_Cortex', 'CHEBOTAEV_GR_TARGETS_UP']
MODULE_TERMS = TERMS[:8]
## composite runs (mdd_enrichment.COMPOSITE): '<run>@x' exact-sex male groups; '@s' Spearman peak-gene correlation; '@c' both (corrected)
SETS = {'h4': H4_RUNS, 'h4x': [f'{r}@x' for r in H4_RUNS], 'h4s': [f'{r}@s' for r in H4_RUNS], 'h4c': [f'{r}@c' for r in H4_RUNS],
        'random': ['C0', 'C1'], 'old8': ECLARE_RUNS, 'fixed': ['P2', 'P2x', 'N6', 'N6x', 'C0', 'C0x']}
FOCUS = ['female_ExN', 'male_ExN', 'female_Oli', 'male_Oli', 'female_InN', 'male_InN']


def resolve(run, group):
    """Arm folder holding <group> for a (possibly composite) run."""
    if '@' in run:
        r, v = run.rsplit('@', 1)
        fem, male = (x.format(r=r) for x in COMPOSITE[v])
        return fem if group.startswith('female') else male
    return run


def run_groups(outpath, run):
    yield from arm_groups(outpath, run)


def run_root(outpath, run, group):
    return os.path.join(outpath, 'downstream', 'mdd_grn', resolve(run, group))


def available(outpath, run):
    if run == 'P0':
        return True
    return all(os.path.exists(os.path.join(run_root(outpath, run, f'{s}_{c}'), 'groups', f'{s}_{c}', 'results.pkl'))
               for s in SEXES for c in CELLTYPES)


def enrich_runs(runs, outpath, gmt, de):
    rows, c_rows = [], []
    mdd = set(gmt[MDD_DN])
    for run in runs:
        elig, pooled, universe = [], set(), set()
        for g, kept, _ in run_groups(outpath, run):
            bg = de[g].index[de[g]['padj'].notna()]
            r = enrichr(kept, gmt, background=bg).set_index('Term')
            for t in TERMS:
                pa = float(r.loc[t, 'Adjusted P-value']) if t in r.index else np.nan
                ov = int(str(r.loc[t, 'Overlap']).split('/')[0]) if t in r.index else 0
                rows.append(dict(run=run, group=g, term=t, n_kept=len(kept), overlap=ov, padj=pa))
            if MDD_DN in r.index and float(r.loc[MDD_DN, 'Adjusted P-value']) < 0.05:
                elig.append(g); pooled |= (set(kept) & mdd); universe |= set(bg)
        if pooled:
            r = enrichr(sorted(pooled), gmt, background=sorted(universe)).sort_values('Adjusted P-value').reset_index(drop=True)
            r['rank'] = np.arange(1, len(r) + 1)
            for t in TERMS:
                m = r[r.Term == t]
                c_rows.append(dict(run=run, term=t, rank=int(m['rank'].iloc[0]) if len(m) else np.nan,
                                   fdr=float(m['Adjusted P-value'].iloc[0]) if len(m) else np.nan, n_pooled=len(pooled), groups=';'.join(elig)))
        print(f'enrich {run}: eligible {elig}', flush=True)
    return pd.DataFrame(rows), pd.DataFrame(c_rows)


def module_runs(runs, outpath, gmt):
    import anndata
    from scipy.stats import ttest_ind
    from mdd_modules import score
    rows = []
    for run in runs:
        for s in SEXES:
            for c in CELLTYPES:
                g = f'{s}_{c}'
                root = run_root(outpath, run, g)
                try:
                    X = {k: anndata.read_h5ad(os.path.join(root, 'units', f'{g}_{k}', 'seacells_rna.h5ad')) for k in CONDITIONS}
                except FileNotFoundError:
                    continue
                for t in MODULE_TERMS:
                    genes = [x for x in gmt[t] if x in X['Case'].var_names]
                    s1, s2 = score(X['Case'], genes), score(X['Control'], genes)
                    tt, p = ttest_ind(s1, s2, equal_var=False)
                    rows.append(dict(run=run, group=g, term=t, n_genes=len(genes), n_case=len(s1), n_control=len(s2), t=tt, p=p))
        print(f'modules {run}', flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', nargs='+', default=['h4', 'random', 'old8', 'fixed'])
    ap.add_argument('--skip_modules', action='store_true')
    ap.add_argument('--modules_sets', nargs='+', default=['h4', 'h4x', 'random'])
    ap.add_argument('--tag', default='', help='output file suffix')
    a = ap.parse_args()
    _, outpath, _ = setup_env()
    from eclare.post_hoc_utils import get_brain_gmt
    gmt, _ = get_brain_gmt()
    de = relabelled_deseq2(outpath)
    out = os.path.join(outpath, 'downstream', 'mdd_enrichment', 'runs_eval'); os.makedirs(out, exist_ok=True)
    runs = []
    for s in a.sets:
        for r in SETS[s]:
            if r not in runs and available(outpath, r):
                runs.append(r)
            elif r not in runs:
                print(f'skip {r} (not complete)', flush=True)
    e, c = enrich_runs(runs, outpath, gmt, de)
    setof = {r: s for s in reversed(a.sets) for r in SETS[s]}
    e['set'] = e.run.map(setof); c['set'] = c.run.map(setof)
    e['bonferroni'] = (e.padj * N_GROUPS).clip(upper=1)
    e.to_csv(os.path.join(out, 'enrich_long.csv'.replace('.csv', a.tag + '.csv')), index=False); c.to_csv(os.path.join(out, 'fig3c_long.csv'.replace('.csv', a.tag + '.csv')), index=False)
    if not a.skip_modules:
        mruns = [r for s in a.modules_sets for r in SETS.get(s, []) if available(outpath, r)]
        m = module_runs(mruns, outpath, gmt); m['set'] = m.run.map({r: s for s in a.modules_sets for r in SETS[s]})
        m.to_csv(os.path.join(out, 'modules_long.csv'.replace('.csv', a.tag + '.csv')), index=False)
    print('written', out)


if __name__ == '__main__':
    main()
