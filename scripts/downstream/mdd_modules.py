"""
Fig. 3d (and SI module-score panels): case-control tests of pathway module scores, re-run for any arm of mdd_grn.py,
plus a donor-level version that does not depend on the pairing.

Published computation (scripts/enrichment_analyses.py, '#%% module scores for enriched pathways'):
  for each sex x cell type in which a Brain.GMT term is Enrichr-significant (adjusted p < 0.05) among the sc-compReg
  target genes, score the term's overlap genes (scanpy score_genes) on the SEACell RNA pseudobulks of each condition,
  and compare cases with controls by a weighted Welch t-test with statsmodels DescrStatsW, weights = nuclei per SEACell.
  DescrStatsW treats these weights as frequency weights, so each test has the degrees of freedom of the ~2 x 10,000
  nuclei rather than of the ~2 x 100 SEACells or of the donors.

This script reports, per arm, group and term:
  published   the published test (weighted, frequency weights) on the arm's SEACells and the arm's own overlap genes
  seacell     the same scores, Welch t-test with SEACells as units (no weights)
and, independent of the arm (--donor):
  donor       per-nucleus score_genes on all nuclei of the group (exact sex), averaged per donor;
              OLS score ~ Condition + Batch over donors. Gene sets: the published overlap genes, and the full term.

  python mdd_modules.py --arms P0 P1s0 P1s1 P2 N6 R6 C0 C1     # P0 = published outputs
  python mdd_modules.py --donor
  python mdd_modules.py --arms H4B0pub P0 --consensus P0 P1s0 P1s1 P2 N4 N6 R6 H4B0pub   # consensus leading edge
  python mdd_modules.py --arms H4B0pub --full_term   # adds genes = full (whole term, all 14 groups)
Outputs: $OUTPATH/downstream/mdd_modules/{seacell_tests.csv, donor_tests.csv}
"""
import os
import sys
import pickle
import argparse
import warnings

os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['MKL_THREADING_LAYER'] = 'GNU'
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env
from mdd_data import KEYS, SEXES, CELLTYPES, CONDITIONS

PUBLISHED_DIR = 'enrichment_analyses_16103846_41'
TERMS = ['ASTON_MAJOR_DEPRESSIVE_DISORDER_DN', 'Oligodendrocyte_Mature_Darmanis_PNAS_2015',  # Fig. 3d
         'FAN_EMBRYONIC_CTX_OLIG', 'LEIN_OLIGODENDROCYTE_MARKERS', 'ZHONG_PFC_C4_PTGDS_POS_OPC', 'LU_AGING_BRAIN_UP',  # SI
         'BLALOCK_ALZHEIMERS_DISEASE_UP', 'Gandal_2018_Schizophrenia_Upregulated_Cortex']


def _tree():
    from eclare.post_hoc_utils import tree
    import __main__
    __main__.tree = tree  # pickles of the published run refer to an interactive-session tree()


def score(adata, genes, name='s'):
    from scanpy.tl import score_genes
    return score_genes(adata, gene_list=list(genes), score_name=name, copy=True).obs[name].values


def seacell_tests(case, ctrl, genes):
    """Published weighted test and an unweighted SEACell-level Welch test of one gene set."""
    from statsmodels.stats.weightstats import DescrStatsW
    from scipy.stats import ttest_ind
    s1, s2 = score(case, genes), score(ctrl, genes)
    d1 = DescrStatsW(s1, weights=case.obs['proportion_of_cells'].values)
    d2 = DescrStatsW(s2, weights=ctrl.obs['proportion_of_cells'].values)
    t_w, p_w, df_w = d1.get_compare(d2).ttest_ind(usevar='unequal', alternative='two-sided')
    t_u, p_u = ttest_ind(s1, s2, equal_var=False)
    return dict(t_published=t_w, p_published=p_w, df_published=df_w, t_seacell=t_u, p_seacell=p_u, n_seacell=len(s1) + len(s2))


def arm_inputs(outpath, arm):
    """(enrichr table, {condition: SEACell RNA AnnData}) per group of one arm."""
    import anndata
    if arm == 'P0':
        _tree()
        pub = os.path.join(outpath, PUBLISHED_DIR)
        enrs = pickle.load(open(os.path.join(pub, 'enrs_dict.pkl'), 'rb'))
        X = pickle.load(open(os.path.join(pub, 'X_rna_dict.pkl'), 'rb'))
        for sex in SEXES:
            for ct in CELLTYPES:
                if ct in enrs[sex] and 'All LR' in enrs[sex][ct]:
                    yield sex, ct, enrs[sex][ct]['All LR'], {c: X[sex][ct][c] for c in CONDITIONS}
        return
    root = os.path.join(outpath, 'downstream', 'mdd_grn', arm)
    for sex in SEXES:
        for ct in CELLTYPES:
            path = os.path.join(root, 'groups', f'{sex}_{ct}', 'results.pkl')
            if not os.path.exists(path):
                continue
            enr = pd.read_pickle(path)['enrichr']
            enr = enr[enr['Adjusted P-value'] < 0.05]  # as do_enrichr(filter_var='Adjusted P-value')
            X = {c: anndata.read_h5ad(os.path.join(root, 'units', f'{sex}_{ct}_{c}', 'seacells_rna.h5ad')) for c in CONDITIONS}
            yield sex, ct, enr, X


def run_arms(arms, outpath, out, full_term=False):
    rows = []
    _tree()
    pub_enrs = pickle.load(open(os.path.join(outpath, PUBLISHED_DIR, 'enrs_dict.pkl'), 'rb'))
    if full_term:
        from eclare.post_hoc_utils import get_brain_gmt
        gmt, _ = get_brain_gmt()
    for arm in arms:
        for sex, ct, enr, X in arm_inputs(outpath, arm):
            pub = pub_enrs[sex][ct]['All LR'] if ct in pub_enrs[sex] else None
            for term in TERMS:
                own = enr[enr['Term'] == term]
                pub_t = pub[pub['Term'] == term] if pub is not None else []
                base = dict(arm=arm, group=f'{sex}_{ct}', sex=sex, celltype=ct, term=term, enriched=len(own) > 0)
                if len(own):  # published procedure: the arm's own overlap genes, only where the term is enriched
                    rows.append({**base, 'genes': 'own', 'n_genes': len(own['Genes'].iloc[0].split(';')),
                                 **seacell_tests(X['Case'], X['Control'], own['Genes'].iloc[0].split(';'))})
                if len(pub_t) and arm != 'P0':  # the published gene set, scored on this arm's SEACells
                    rows.append({**base, 'genes': 'published', 'n_genes': len(pub_t['Genes'].iloc[0].split(';')),
                                 **seacell_tests(X['Case'], X['Control'], pub_t['Genes'].iloc[0].split(';'))})
                if full_term:  # the full Brain.GMT term, every group (not contingent on any enrichment run; 2026-12-02)
                    genes = [g for g in gmt[term] if g in X['Case'].var_names]
                    rows.append({**base, 'genes': 'full', 'n_genes': len(genes), **seacell_tests(X['Case'], X['Control'], genes)})
        print(f'{arm} done', flush=True)
    df = pd.DataFrame(rows)
    path = os.path.join(out, 'seacell_tests.csv')
    if os.path.exists(path):  # append / replace arms
        old = pd.read_csv(path)
        df = pd.concat([old[~old['arm'].isin(arms)], df], ignore_index=True)
    df.to_csv(path, index=False)
    return df


def consensus_sets(outpath, out, runs, min_frac=0.5):
    """Consensus leading edge (user decision 2026-12-02): per group and term, the term genes among the sc-compReg target genes of at
    least min_frac of the ECLARE runs, kept for groups in which the term is Enrichr-enriched in at least min_frac of the runs."""
    import json
    from collections import Counter
    from mdd_enrichment import arm_groups
    from eclare.post_hoc_utils import get_brain_gmt
    gmt, _ = get_brain_gmt()
    kept = {a: {g: k for g, k, _ in arm_groups(outpath, a)} for a in runs}
    st = pd.read_csv(os.path.join(out, 'seacell_tests.csv'))
    enr = st[(st.genes == 'own') & st.arm.isin(runs)].groupby(['group', 'term']).arm.nunique()
    sets = {}
    for term in TERMS:
        for g in sorted(set().union(*[set(v) for v in kept.values()])):
            n_enr = int(enr.get((g, term), 0))
            cnt = Counter(x for a in runs if g in kept[a] for x in kept[a][g] & set(gmt[term]))
            genes = sorted(x for x, c in cnt.items() if c >= min_frac * len(runs))
            sets.setdefault(term, {})[g] = dict(genes=genes, n_runs_enriched=n_enr, shown=n_enr >= min_frac * len(runs) and len(genes) >= 3)
    json.dump(dict(runs=runs, min_frac=min_frac, sets=sets), open(os.path.join(out, 'consensus_leading_edge.json'), 'w'), indent=1)
    return sets


def run_consensus(arms, outpath, out, runs):
    """Score the consensus leading-edge sets on the SEACells of each arm (genes = consensus), groups where shown."""
    sets = consensus_sets(outpath, out, runs)
    rows = []
    for arm in arms:
        for sex, ct, _, X in arm_inputs(outpath, arm):
            g = f'{sex}_{ct}'
            for term in TERMS:
                c = sets[term].get(g)
                if not c or not c['shown']:
                    continue
                genes = [x for x in c['genes'] if x in X['Case'].var_names]
                rows.append(dict(arm=arm, group=g, sex=sex, celltype=ct, term=term, enriched=True, genes='consensus', n_genes=len(genes),
                                 **seacell_tests(X['Case'], X['Control'], genes)))
        print(f'{arm} consensus done', flush=True)
    df = pd.DataFrame(rows)
    path = os.path.join(out, 'seacell_tests.csv')
    old = pd.read_csv(path)
    old = old[~((old.genes == 'consensus') & old.arm.isin(arms))]
    pd.concat([old, df], ignore_index=True).to_csv(path, index=False)
    return df


def run_donor(outpath, out, min_nuclei=20):
    """Donor-level module tests on all nuclei of each group (exact sex matching), independent of the pairing."""
    import statsmodels.formula.api as smf
    from scipy.stats import ttest_ind
    from eclare.setup_utils import read_h5ad_without_raw
    from eclare.post_hoc_utils import get_brain_gmt
    from mdd_data import GENES_BY_PEAKS
    _, _, datapath = setup_env()
    _tree()
    rna = read_h5ad_without_raw(os.path.join(datapath, 'mdd_data', f'rna_{GENES_BY_PEAKS}.h5ad'))
    obs = rna.obs
    pub_enrs = pickle.load(open(os.path.join(outpath, PUBLISHED_DIR, 'enrs_dict.pkl'), 'rb'))
    gmt, _ = get_brain_gmt()
    rows, donors = [], []
    for sex in SEXES:
        for ct in CELLTYPES:
            m = (obs[KEYS['rna_sex']].astype(str).str.lower() == sex) & obs[KEYS['rna_celltype']].astype(str).str.startswith(ct)
            sub = rna[m.values].copy()
            pub = pub_enrs[sex][ct]['All LR'] if ct in pub_enrs[sex] else None
            for term in TERMS:
                sets = {'full_term': gmt[term]}
                if pub is not None and (pub['Term'] == term).any():
                    sets['published'] = pub.loc[pub['Term'] == term, 'Genes'].iloc[0].split(';')
                for gs, genes in sets.items():
                    genes = [g for g in genes if g in sub.var_names]
                    if len(genes) < 3:
                        continue
                    d = sub.obs[[KEYS['rna_subject'], KEYS['rna_condition'], KEYS['rna_batch']]].astype(str).copy()
                    d.columns = ['donor', 'condition', 'batch']
                    d['score'] = score(sub, genes)
                    g = d.groupby('donor').agg(score=('score', 'mean'), n=('score', 'size'), condition=('condition', 'first'), batch=('batch', 'first'))
                    g = g[g['n'] >= min_nuclei]
                    g['case'] = (g['condition'] == 'Case').astype(int)
                    formula = 'score ~ case + C(batch)' if g['batch'].nunique() > 1 else 'score ~ case'
                    fit = smf.ols(formula, data=g).fit()
                    tw, pw = ttest_ind(g.loc[g.case == 1, 'score'], g.loc[g.case == 0, 'score'], equal_var=False)
                    rows.append(dict(group=f'{sex}_{ct}', sex=sex, celltype=ct, term=term, genes=gs, n_genes=len(genes),
                                     n_case=int(g.case.sum()), n_control=int((1 - g.case).sum()),
                                     diff=float(g.loc[g.case == 1, 'score'].mean() - g.loc[g.case == 0, 'score'].mean()),
                                     t_ols=float(fit.tvalues['case']), p_ols=float(fit.pvalues['case']), t_welch=float(tw), p_welch=float(pw)))
                    donors.append(g.assign(group=f'{sex}_{ct}', term=term, genes=gs))
            print(f'{sex}_{ct} done', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'donor_tests.csv'), index=False)
    pd.concat(donors).to_csv(os.path.join(out, 'donor_scores.csv'))
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arms', nargs='*', default=[])
    p.add_argument('--donor', action='store_true')
    p.add_argument('--consensus', nargs='*', default=None,
                   help='ECLARE runs defining the consensus leading edge (>= half of them); scores it on --arms (genes = consensus)')
    p.add_argument('--full_term', action='store_true', help='also test the full Brain.GMT term on every group (genes = full)')
    a = p.parse_args()
    _, outpath, _ = setup_env()
    out = os.path.join(outpath, 'downstream', 'mdd_modules')
    os.makedirs(out, exist_ok=True)
    if a.consensus:
        run_consensus(a.arms, outpath, out, a.consensus)
    elif a.arms:
        run_arms(a.arms, outpath, out, full_term=a.full_term)
    if a.donor:
        run_donor(outpath, out)


if __name__ == '__main__':
    main()
