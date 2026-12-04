"""
Harness vs package MDD students on nuclei held out by every model (user question 2026-11-25). Each family was trained on most of the
other's held-out nuclei, so the common set is: the benchmark evaluation nuclei of rep 0 (excluded from every harness student, 40k-pool and
full-pool) that are also in the validation split of every package student eclare_mdd_ds4los0-4. Every model is scored on that same set
with the harness evaluator (iLISI, NMI, ARI, ASW; MDD cell-type labels of the harness raw cache).
  package   eclare_mdd_ds4los<s>   (package teachers / weights / preprocessing; ~80% of MDD nuclei)
  harness   P0l/MDD/<s>            (benchmark model family; 40k-nucleus pool)
            P0lA/MDD/<s>           (same recipe, all non-evaluation nuclei)
  python harness_vs_package_mdd.py -> $OUTPATH/downstream/harness_students/harness_vs_package_mdd.csv
"""
import os
import sys
import pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'benchmark_zeroshot'))
import numpy as np
import pandas as pd
import anndata
from common import setup_env, load_student, embed
from mdd_data import GENES_BY_PEAKS
import io_utils
from evaluate_latents import score

_, OUTPATH, DATAPATH = setup_env()
HS = os.path.join(OUTPATH, 'downstream', 'harness_students')
_, evals, _ = io_utils.native_splits('MDD', 0)
common = {m: set(map(str, evals[m])) for m in ['rna', 'atac']}
for s in range(5):
    v = pickle.load(open(os.path.join(OUTPATH, f'eclare_mdd_ds4los{s}', 'MDD', '0', 'valid_cell_ids.pkl'), 'rb'))
    common['rna'] &= set(map(str, v['valid_cell_ids_rna'])); common['atac'] &= set(map(str, v['valid_cell_ids_atac']))
print({m: len(c) for m, c in common.items()}, flush=True)
lab, data = {}, {}
for m in ['rna', 'atac']:
    a = anndata.read_h5ad(io_utils.raw_path('MDD', m), backed='r'); lab[m] = a.obs['cell_type'].astype(str); a.file.close()
    ad = anndata.read_h5ad(os.path.join(DATAPATH, 'mdd_data', f'{m}_{GENES_BY_PEAKS}.h5ad'), backed='r')
    data[m] = ad[ad.obs_names.isin(sorted(common[m]))].to_memory(); ad.file.close()
rb, ab = np.asarray(data['rna'].obs_names, str), np.asarray(data['atac'].obs_names, str)
rows = []
models = [('package', f'eclare_mdd_ds4los{s}:0', s) for s in range(5)] + \
         [(f'harness {t}', f'harness:{os.path.join(HS, t, "MDD", str(s))}', s) for t in ['P0l', 'P0lA'] for s in range(5)]
for fam, spec, s in models:
    model, _ = load_student(spec)
    zr, za = embed(model, data['rna'], data['atac'], dropout=False)
    m = score(zr.numpy(), za.numpy(), lab['rna'].reindex(rb).values, lab['atac'].reindex(ab).values)
    rows.append(dict(family=fam, seed=s, ilisi=m.ilisis, nmi=m.nmi, ari=m.ari, asw=m.clisis, n_rna=len(rb), n_atac=len(ab)))
    print(rows[-1], flush=True)
df = pd.DataFrame(rows); df.to_csv(os.path.join(HS, 'harness_vs_package_mdd.csv'), index=False)
print(df.groupby('family')[['ilisi', 'nmi', 'ari', 'asw']].agg(['mean', 'std']).round(3).to_string())
