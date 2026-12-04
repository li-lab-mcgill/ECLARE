"""
Fig. 3b (MDD-DN enrichment per sex x cell type) and Fig. 3c (two-step enrichment of the pooled MDD-DN overlap genes),
re-run for any arm of mdd_grn.py, with two checks the published analysis did not make.

Published computation (scripts/enrichment_analyses.py):
  3b  Enrichr (gseapy, Brain.GMT cortical gene sets, default background = all genes of the gene sets) on the sc-compReg
      target genes of each group; dots at adjusted p < 0.05, solid when also Bonferroni-significant over the 14 groups.
  3c  the MDD-DN overlap genes of every group where MDD-DN is enriched are pooled and submitted to Enrichr again;
      MDD-DN itself is removed from the plot. Oligodendrocyte and OPC marker sets came out on top.

Checks:
  background  3b with the genes tested in that group as background (the tested target genes are themselves enriched
              for MDD-DN, so the default background inflates the enrichment)
  inherited   3c compared with the same Enrichr on random subsets of MDD-DN of the same size: if MDD-DN is itself rich in
              oligodendrocyte genes, any subset of it returns oligodendrocyte terms

  python mdd_enrichment.py --arms P0 P1s0 P1s1 P2 N6 R6 C0 C1
Outputs: $OUTPATH/downstream/mdd_enrichment/{fig3b.csv, fig3c_terms.csv, fig3c_summary.csv}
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
from mdd_data import SEXES, CELLTYPES

PUBLISHED_DIR = 'enrichment_analyses_16103846_41'
MDD_DN = 'ASTON_MAJOR_DEPRESSIVE_DISORDER_DN'
N_GROUPS = 14


def is_olig(term):
    t = term.upper()
    return ('OLIG' in t) or ('OPC' in t) or ('MYELIN' in t)


def enrichr(genes, gmt, background=None):
    import gseapy as gp
    kw = {} if background is None else {'background': list(background)}
    return gp.enrichr(list(genes), gene_sets=gmt, outdir=None, **kw).res2d


## consensus of sc-compReg runs (user decision 2026-12-02): the target genes retained in at least CONSENSUS_MIN of the ECLARE runs
ECLARE_RUNS = ['P0', 'P1s0', 'P1s1', 'P2', 'N4', 'N6', 'R6', 'H4B0pub']
CONSENSUS_MIN = 4
## 2026-12-02 (EDIT_GUIDE A6 check): consensus over the dropout-off ECLARE runs only (P0, P1s0, P1s1, R6 used dropout-on pairings)
OFF_RUNS = ['P2', 'N4', 'N6', 'H4B0pub']
CONSENSUS_SETS = {'consensus': (ECLARE_RUNS, CONSENSUS_MIN),   # the adopted consensus (default)
                  'consoff2': (OFF_RUNS, 2), 'consoff3': (OFF_RUNS, 3), 'consoff4': (OFF_RUNS, 4)}
## 2026-12-02 (user): consistent teacher set = the five Fig. 3 students (P0lB seeds 0-4; four human brain teachers, dropout off) x three
## SEACell seeds (run_consensus_h4.sh); consensus = retained in at least half of the 15 runs (>= 8); other thresholds for sensitivity
H4_RUNS = [f'H4B{s}pub' for s in range(5)] + [f'H4B{s}pub_r{k}' for k in (1, 2) for s in range(5)]
CONSENSUS_SETS.update({f'consh4_{k}': (H4_RUNS, k) for k in (5, 6, 7, 8, 9, 10, 11, 12)})
CONSENSUS_SETS['consh4'] = (H4_RUNS, 8)
## composite runs '<run>@<v>' = female groups from one arm, male groups from another (2026-12-02): the manuscript settings match 'male' as a
## substring of the sex label (male groups pool all donors) and compute the peak-gene correlation as a Pearson correlation of argsorts.
##   @x  female <run> (argsort), male <run>x (exact sex, argsort)                 -> isolates the sex selection of the male groups
##   @s  female <run>s, male <run>s (Spearman, male groups still pooled)         -> isolates the peak-gene correlation
##   @c  female <run>s, male <run>xs (exact sex and Spearman: corrected settings)
COMPOSITE = {'x': ('{r}', '{r}x'), 's': ('{r}s', '{r}s'), 'c': ('{r}s', '{r}xs')}
for v in COMPOSITE:
    CONSENSUS_SETS.update({f'consh4{v}': ([f'{r}@{v}' for r in H4_RUNS], 8)})
    CONSENSUS_SETS.update({f'consh4{v}_{k}': ([f'{r}@{v}' for r in H4_RUNS], k) for k in (5, 6, 7, 9, 10, 11, 12)})


def consensus_groups(outpath, runs=ECLARE_RUNS, min_runs=CONSENSUS_MIN):
    """Yields (group, consensus retained target genes, union of tested target genes) over the given sc-compReg runs."""
    from collections import Counter
    per = {}
    for a in runs:
        for g, kept, tested in arm_groups(outpath, a):
            per.setdefault(g, []).append((kept, tested))
    for g, lst in per.items():
        cnt = Counter(x for kept, _ in lst for x in kept)
        yield g, {x for x, c in cnt.items() if c >= min_runs}, set().union(*[t for _, t in lst])


def arm_groups(outpath, arm):
    """Yields (group, retained target genes, tested target genes). arm = 'consensus': consensus over ECLARE_RUNS (>= CONSENSUS_MIN)."""
    if arm in CONSENSUS_SETS:
        runs, k = CONSENSUS_SETS[arm]
        yield from consensus_groups(outpath, runs, k)
        return
    if '@' in arm:
        run, v = arm.rsplit('@', 1)
        fem, male = (x.format(r=run) for x in COMPOSITE[v])
        yield from ((g, k, t) for g, k, t in arm_groups(outpath, fem) if g.startswith('female'))
        yield from ((g, k, t) for g, k, t in arm_groups(outpath, male) if g.startswith('male'))
        return
    if arm == 'P0':
        from eclare.post_hoc_utils import tree
        import __main__
        __main__.tree = tree
        pub = os.path.join(outpath, PUBLISHED_DIR)
        filt = pickle.load(open(os.path.join(pub, 'mean_grn_df_filtered_dict.pkl'), 'rb'))
        tested = pickle.load(open(os.path.join(pub, 'overlapping_target_genes_dict.pkl'), 'rb'))
        for sex in SEXES:
            for ct in CELLTYPES:
                if ct in filt[sex]:
                    t = tested[sex][ct]
                    t = t.get('Case', t) if isinstance(t, dict) else t
                    yield f'{sex}_{ct}', set(filt[sex][ct]['TG']), set(np.asarray(t).tolist())
        return
    root = os.path.join(outpath, 'downstream', 'mdd_grn', arm, 'groups')
    for sex in SEXES:
        for ct in CELLTYPES:
            path = os.path.join(root, f'{sex}_{ct}', 'results.pkl')
            if os.path.exists(path):
                r = pd.read_pickle(path)
                yield f'{sex}_{ct}', set(r['lr_filtered'].index), set(r['LR'].index)


def relabelled_deseq2(outpath):
    """Published donor-level pyDESeq2 results with correct gene names.

    get_pseudo_replicates_counts keeps the raw-count genes that are in the processed data, in raw order, then overwrites
    .var with the processed var (another order); the result rows are therefore labelled with the wrong names. The true
    name of row i is the i-th raw gene that is present in the processed data."""
    import h5py
    from eclare.post_hoc_utils import tree
    import __main__
    __main__.tree = tree
    _, _, datapath = setup_env()
    with h5py.File(os.path.join(datapath, 'mdd_data', 'mdd_rna_scaled.h5ad'), 'r') as f:
        raw = pd.Index(f['raw/var/_index'][:].astype(str))
    with h5py.File(os.path.join(datapath, 'mdd_data', 'rna_17563_by_100000.h5ad'), 'r') as f:
        proc = pd.Index(f['var/_index'][:].astype(str))
    true = raw[raw.isin(proc)]
    res = pickle.load(open(os.path.join(outpath, PUBLISHED_DIR, 'pydeseq2_results_dict.pkl'), 'rb'))
    out = {}
    for sex in SEXES:
        for ct in CELLTYPES:
            if ct in res[sex]:
                d = res[sex][ct].copy()
                assert len(d) == len(true), (sex, ct, len(d), len(true))
                d.index = true
                out[f'{sex}_{ct}'] = d
    return out


def deg_check(outpath, out, gmt):
    """MDD-DN and oligodendrocyte terms among donor-level DE genes (padj < 0.05), background = genes tested by DESeq2."""
    rows = []
    for group, d in relabelled_deseq2(outpath).items():
        tested = d.index[d['padj'].notna()]
        for direction, sel in [('all', d['padj'] < 0.05), ('down', (d['padj'] < 0.05) & (d['log2FoldChange'] < 0)), ('up', (d['padj'] < 0.05) & (d['log2FoldChange'] > 0))]:
            deg = d.index[sel.fillna(False)]
            row = dict(group=group, direction=direction, n_deg=len(deg), n_tested=len(tested))
            if len(deg) >= 5:
                r = enrichr(deg, gmt, background=tested).sort_values('Adjusted P-value')
                m = r[r['Term'] == MDD_DN]
                o = r[r['Term'].map(is_olig)]
                row.update(mdd_dn_overlap=m['Overlap'].iloc[0] if len(m) else '', mdd_dn_padj=float(m['Adjusted P-value'].iloc[0]) if len(m) else np.nan,
                           best_olig_term=o['Term'].iloc[0] if len(o) else '', best_olig_padj=float(o['Adjusted P-value'].iloc[0]) if len(o) else np.nan,
                           top_terms='; '.join(r.head(3)['Term']))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'deg_check.csv'), index=False)
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arms', nargs='*', default=[])
    p.add_argument('--n_null', type=int, default=200)
    p.add_argument('--deg', action='store_true', help='MDD-DN among relabelled donor-level DE genes (pairing-independent)')
    a = p.parse_args()
    _, outpath, _ = setup_env()
    out = os.path.join(outpath, 'downstream', 'mdd_enrichment')
    os.makedirs(out, exist_ok=True)
    from eclare.post_hoc_utils import get_brain_gmt
    gmt, _ = get_brain_gmt()
    if a.deg:
        print(deg_check(outpath, out, gmt).to_string())
    if not a.arms:
        return
    mdd = sorted(gmt[MDD_DN])
    rng = np.random.default_rng(0)

    b_rows, c_rows, c_sum = [], [], []
    null_cache = {}
    for arm in a.arms:
        pooled = set()
        for group, kept, tested in arm_groups(outpath, arm):
            r = enrichr(kept, gmt); m = r[r['Term'] == MDD_DN]
            rt = enrichr(kept, gmt, background=tested); mt = rt[rt['Term'] == MDD_DN]
            padj = float(m['Adjusted P-value'].iloc[0]) if len(m) else np.nan
            padj_t = float(mt['Adjusted P-value'].iloc[0]) if len(mt) else np.nan
            b_rows.append(dict(arm=arm, group=group, n_kept=len(kept), n_tested=len(tested),
                               overlap=m['Overlap'].iloc[0] if len(m) else '', padj=padj, sig=padj < 0.05, bonferroni=padj * N_GROUPS < 0.05,
                               padj_tested_bg=padj_t, sig_tested_bg=padj_t < 0.05, bonferroni_tested_bg=padj_t * N_GROUPS < 0.05))
            if padj < 0.05:  # published pooling rule
                pooled |= set(m['Genes'].iloc[0].split(';'))
        ## 3c: Enrichr of the pooled MDD-DN overlap genes, and the same for random MDD-DN subsets of the same size
        r = enrichr(pooled, gmt); r = r[r['Term'] != MDD_DN].sort_values('Adjusted P-value').reset_index(drop=True)
        r['rank'] = np.arange(1, len(r) + 1); r['olig'] = r['Term'].map(is_olig)
        for rank, term, ov, padj_, olig in r.head(15)[['rank', 'Term', 'Overlap', 'Adjusted P-value', 'olig']].itertuples(index=False, name=None):
            c_rows.append(dict(arm=arm, rank=rank, term=term, overlap=ov, padj=padj_, olig=olig))
        n = len(pooled)
        if n not in null_cache:
            vals = []
            for _ in range(a.n_null):
                s = rng.choice(mdd, size=n, replace=False)
                rn = enrichr(s, gmt); rn = rn[rn['Term'] != MDD_DN].sort_values('Adjusted P-value')
                vals.append((rn.head(10)['Term'].map(is_olig).sum(), -np.log10(rn[rn['Term'].map(is_olig)]['Adjusted P-value'].min())))
            null_cache[n] = np.array(vals)
        nv = null_cache[n]
        olig10 = int(r.head(10)['olig'].sum()); best = -np.log10(r[r['olig']]['Adjusted P-value'].min())
        c_sum.append(dict(arm=arm, n_pooled=n, olig_in_top10=olig10, best_olig_mlog10padj=round(best, 2),
                          null_median_olig_in_top10=float(np.median(nv[:, 0])), null_median_best_olig=round(float(np.median(nv[:, 1])), 2),
                          pct_null_best_olig_below=round(float((nv[:, 1] < best).mean()), 3)))
        print(c_sum[-1], flush=True)

    full = enrichr(mdd, gmt); full = full[full['Term'] != MDD_DN].sort_values('Adjusted P-value').head(15)
    for i, (term, ov, padj_) in enumerate(full[['Term', 'Overlap', 'Adjusted P-value']].itertuples(index=False, name=None), 1):
        c_rows.append(dict(arm='MDD-DN (full gene set)', rank=i, term=term, overlap=ov, padj=padj_, olig=is_olig(term)))
    pd.DataFrame(b_rows).to_csv(os.path.join(out, 'fig3b.csv'), index=False)
    pd.DataFrame(c_rows).to_csv(os.path.join(out, 'fig3c_terms.csv'), index=False)
    pd.DataFrame(c_sum).to_csv(os.path.join(out, 'fig3c_summary.csv'), index=False)


if __name__ == '__main__':
    main()
