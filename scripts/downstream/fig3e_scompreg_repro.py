"""
Reproducibility of sc-compReg across ECLARE students vs random pairings, for the adopted Fig. 3 students under the corrected settings
(2026-12-03; replaces, for the reviewer response, fig3e_scompreg_salvage.py part 1-2, which used the superseded package students N4l0-4
and scompreg_recompute.py statistics).

Runs (mdd_grn.py / mdd_grn_rescore.py arms; groups/<group>/results.pkl: gene-level LR of all tested target genes, retained targets
lr_filtered, selected (pruned) TF-enhancer-TG triplets grn_pruned):
  ECLARE  the five Fig. 3 students (P0lB seeds 0-4) x three SEACell constructions = 15 runs; corrected settings = Spearman peak-gene
          correlation (female groups: H4B<s>pub[_r<k>]s) and exact sex matching (male groups: H4B<s>pub[_r<k>]xs)
  random  random pairing within group, Spearman (run_rescore_random.sh): C0s-C4s for female ExN (the random arms of Fig. 3e), C0s / C1s
          for the other female groups; C0x (exact sex + Spearman, the same pairing as C0 with SEACells re-run) for every group
Comparisons per group (means over run pairs): gene-level LR Spearman over the shared tested genes, Jaccard of retained targets and of
selected TF-TG edges, for
  ECLARE, different students | ECLARE, same student, different SEACell construction | random, different pairings |
  random, same pairing, different SEACell construction (C0s vs C0x) | ECLARE vs random
Edge recurrence: TF-TG edges (and targets) selected in >= m of the five students (for each SEACell construction; mean over the three) vs in
>= m of the five random pairings (female ExN), and in >= m of all 15 ECLARE runs.
  python fig3e_scompreg_repro.py [--groups female_ExN ...] -> $OUTPATH/downstream/mdd_grn/fig3e_scompreg/{reproducibility_H4B.csv,
      reproducibility_H4B_pairs.csv, recurrence_H4B.csv}
"""
import os
import sys
import itertools
import argparse
import warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from common import setup_env
from mdd_data import SEXES, CELLTYPES

STUDENTS, SEEDS = range(5), range(3)


def eclare_run(s, k, group):
    return f'H4B{s}pub' + ('' if k == 0 else f'_r{k}') + ('s' if group.startswith('female') else 'xs')


def load(root, run, group):
    f = os.path.join(root, run, 'groups', group, 'results.pkl')
    if not os.path.exists(f):
        return None
    r = pd.read_pickle(f)
    lr = r['LR'].replace([np.inf, -np.inf], np.nan).dropna()
    edges = set(map(tuple, r['grn_pruned'][['TF', 'TG']].drop_duplicates().values))
    return dict(lr=lr, tg=set(r['lr_filtered'].index), edges=edges)


def jac(a, b):
    return len(a & b) / max(1, len(a | b))


def pair_row(group, comp, x, y, D):
    s = pd.concat([D[x]['lr'], D[y]['lr']], axis=1, join='inner')
    return dict(group=group, comparison=comp, run_a=x, run_b=y, n_genes=len(s), rho_gene_LR=spearmanr(s.iloc[:, 0], s.iloc[:, 1])[0],
                jaccard_TG=jac(D[x]['tg'], D[y]['tg']), jaccard_TF_TG=jac(D[x]['edges'], D[y]['edges']))


def recurrence(sets, m):
    c = pd.Series([e for s in sets for e in s]).value_counts()
    return int((c >= m).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--groups', nargs='+', default=[f'{s}_{c}' for s in SEXES for c in CELLTYPES])
    a = ap.parse_args()
    _, outpath, _ = setup_env()
    root = os.path.join(outpath, 'downstream', 'mdd_grn'); out = os.path.join(root, 'fig3e_scompreg'); os.makedirs(out, exist_ok=True)
    pairs, rec = [], []
    for g in a.groups:
        E = {(s, k): eclare_run(s, k, g) for s in STUDENTS for k in SEEDS}
        rnd = [f'C{i}s' for i in range(5)] if g.startswith('female') else []
        D = {r: load(root, r, g) for r in list(E.values()) + rnd + ['C0x']}
        D = {r: v for r, v in D.items() if v is not None}
        E = {sk: r for sk, r in E.items() if r in D}
        rnd = [r for r in rnd if r in D]
        if len(E) < 2:
            print(f'{g}: ECLARE runs missing, skipped', flush=True); continue
        for (sk1, x), (sk2, y) in itertools.combinations(E.items(), 2):
            if sk1[0] != sk2[0]:
                pairs.append(pair_row(g, 'ECLARE, different students', x, y, D) | dict(same_seacell_seed=sk1[1] == sk2[1]))
            else:
                pairs.append(pair_row(g, 'ECLARE, same student, different SEACell construction', x, y, D))
        for x, y in itertools.combinations(rnd, 2):
            pairs.append(pair_row(g, 'random, different pairings', x, y, D))
        if 'C0s' in D and 'C0x' in D:
            pairs.append(pair_row(g, 'random, same pairing, different SEACell construction', 'C0s', 'C0x', D))
        for x in E.values():
            for y in (rnd if rnd else ['C0x']):
                if y in D:
                    pairs.append(pair_row(g, 'ECLARE vs random', x, y, D))
        ## edge / target recurrence
        n_sel = lambda runs, key: np.mean([len(D[r][key]) for r in runs])
        for m in range(1, 6):
            for key, lab in [('edges', 'TF_TG'), ('tg', 'TG')]:
                per = [recurrence([D[E[(s, k)]][key] for s in STUDENTS if (s, k) in E], m) for k in SEEDS
                       if sum((s, k) in E for s in STUDENTS) == 5]
                rec.append(dict(group=g, level=lab, m=m, of=5, arms='ECLARE (5 students, per SEACell construction; mean)',
                                n_recurrent=np.mean(per) if per else np.nan, per_construction=';'.join(map(str, per)),
                                mean_selected=n_sel(list(E.values()), key)))
                if len(rnd) == 5:
                    rec.append(dict(group=g, level=lab, m=m, of=5, arms='random (5 pairings)', n_recurrent=recurrence([D[r][key] for r in rnd], m),
                                    per_construction='', mean_selected=n_sel(rnd, key)))
        if len(E) == 15:
            for m in [1, 2, 3, 5, 8, 10, 12, 15]:
                for key, lab in [('edges', 'TF_TG'), ('tg', 'TG')]:
                    rec.append(dict(group=g, level=lab, m=m, of=15, arms='ECLARE (15 runs)', n_recurrent=recurrence([D[r][key] for r in E.values()], m),
                                    per_construction='', mean_selected=n_sel(list(E.values()), key)))
        print(f'{g}: {len(E)} ECLARE runs, random {rnd + (["C0x"] if "C0x" in D else [])}', flush=True)
    P = pd.DataFrame(pairs)
    P.to_csv(os.path.join(out, 'reproducibility_H4B_pairs.csv'), index=False)
    S = P.groupby(['group', 'comparison'], sort=False).agg(n_pairs=('rho_gene_LR', 'size'), rho_gene_LR=('rho_gene_LR', 'mean'),
                                                          rho_gene_LR_min=('rho_gene_LR', 'min'), rho_gene_LR_max=('rho_gene_LR', 'max'),
                                                          jaccard_TG=('jaccard_TG', 'mean'), jaccard_TF_TG=('jaccard_TF_TG', 'mean'),
                                                          n_genes=('n_genes', 'mean')).reset_index()
    ## same-SEACell-seed subset of the different-student pairs
    sub = P[P.same_seacell_seed.eq(True)]
    if len(sub):
        S2 = sub.groupby('group', sort=False).agg(n_pairs=('rho_gene_LR', 'size'), rho_gene_LR=('rho_gene_LR', 'mean'),
                                                  rho_gene_LR_min=('rho_gene_LR', 'min'), rho_gene_LR_max=('rho_gene_LR', 'max'),
                                                  jaccard_TG=('jaccard_TG', 'mean'), jaccard_TF_TG=('jaccard_TF_TG', 'mean'),
                                                  n_genes=('n_genes', 'mean')).reset_index()
        S2['comparison'] = 'ECLARE, different students, same SEACell seed'
        S = pd.concat([S, S2[S.columns]]).sort_values(['group'], kind='stable').reset_index(drop=True)
    S.to_csv(os.path.join(out, 'reproducibility_H4B.csv'), index=False)
    R = pd.DataFrame(rec); R.to_csv(os.path.join(out, 'recurrence_H4B.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
    print(S.round(3).to_string(index=False))
    print(R[R.group == 'female_ExN'].round(1).to_string(index=False))
    print('written', out)


if __name__ == '__main__':
    main()
