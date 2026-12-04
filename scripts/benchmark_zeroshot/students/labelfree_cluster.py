"""Label-free clusterability of saved student embeddings (no cell-type labels, no retraining).

For each leaf, the RNA and ATAC latents of the evaluation nuclei are stacked (joint embedding); a cosine kNN graph (k = 15) is clustered with
Leiden at resolutions 0.5, 1 and 2, and the cosine silhouette of those unsupervised clusters is computed on a 5,000-nucleus subsample.
Covers every leaf behind `variant_selection_table.py` (lambda x gamma grid of both families, lambda at gamma 10, teacher rules, bandwidths,
temperature, and the two-teacher leaves without Midbrain used in panel c).
Output (resumable): $OUTPATH/student_regime/selection/variant_selection_table/labelfree_cluster_leaves.csv  [dir, target, source, rep, res, sil, ncl]
"""
import glob
import os
import sys
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from multiprocessing import Pool
from sklearn.metrics import silhouette_score

OUT = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
SR = os.path.join(OUT, 'student_regime')
DEST = os.path.join(SR, 'selection', 'variant_selection_table')
os.makedirs(DEST, exist_ok=True)
CSV = os.path.join(DEST, 'labelfree_cluster_leaves.csv')
CORT = ['DLPFC_Anderson', 'DLPFC_Ma', 'PFC_Zhu']
ALL4 = CORT + ['Midbrain_Adams']
RES = [0.5, 1.0, 2.0]
B = 'eclare_p0+mmd10+mid+otfused+fraw+wloso'


def dirs():
    d = []
    for fam in ['p0', 'clean']:
        for w in [0, 1, 3, 10, 30, 100]:
            base = f'eclare_{fam}+mmd{w}+mid+otfused+fraw+wloso'
            d += [base, base + '+lam0']
    d += [B + '+lam0.25', B + '+lam0.5', B + '+lam1', 'eclare_p0+mmd10+mid', 'eclare_p0+mmd10+mid+otfused+fraw',
          'eclare_p0+mmd10+mid+otfused+fraw+wavg', 'eclare_p0+mmd10+wide+otfused+fraw+wloso', B + '+T0.5', B + '+T2',
          'eclare_clean+mmd10+mid+otfused+fraw']
    d += ['eclare2_p0+mmd10+mid+otfused+fraw+wloso', 'eclare2_p0+mmd10+mid+otfused+fraw',
          'eclare2_clean+mmd10+mid+otfused+fraw+wloso', 'eclare2_clean+mmd10+mid+otfused+fraw']
    return list(dict.fromkeys(d))


def jobs():
    done = set()
    if os.path.exists(CSV):
        x = pd.read_csv(CSV)
        done = set(zip(x['dir'], x['target'], x['source'], x['rep']))
    out = []
    for d in dirs():
        two = d.startswith('eclare2_')
        for t in (CORT if two else ALL4):
            for f in sorted(glob.glob(os.path.join(SR, d, t, '*', '*', 'latents_target_eval.npz'))):
                src, rep = f.split(os.sep)[-3:-1]
                if two and 'Midbrain_Adams' in src.split('+'):
                    continue
                if int(rep) > 2 or (d, t, src, int(rep)) in done:
                    continue
                out.append((d, t, src, int(rep), f))
    return out


def probe(job):
    d, t, src, rep, f = job
    z = np.load(f, allow_pickle=True)
    X = np.vstack([z['rna'], z['atac']]).astype(np.float32)
    a = ad.AnnData(X)
    sc.pp.neighbors(a, n_neighbors=15, use_rep='X', metric='cosine', random_state=0)
    rows = []
    for r in RES:
        try:
            sc.tl.leiden(a, resolution=r, random_state=0, flavor='igraph', n_iterations=2, directed=False, key_added='lei')
        except Exception:
            sc.tl.leiden(a, resolution=r, random_state=0, key_added='lei')
        lab = a.obs['lei'].astype(int).values
        ncl = len(set(lab))
        sil = silhouette_score(X, lab, metric='cosine', sample_size=5000, random_state=0) if ncl > 1 else np.nan
        rows.append(dict(dir=d, target=t, source=src, rep=rep, res=r, sil=sil, ncl=ncl))
    return rows


if __name__ == '__main__':
    J = jobs()
    print(f'{len(J)} leaves to process', flush=True)
    new = not os.path.exists(CSV)
    n = 0
    with Pool(int(os.environ.get('NPROC', 6))) as p, open(CSV, 'a') as fh:
        if new:
            fh.write('dir,target,source,rep,res,sil,ncl\n')
        for rows in p.imap_unordered(probe, J, chunksize=1):
            for r in rows:
                fh.write(f"{r['dir']},{r['target']},{r['source']},{r['rep']},{r['res']},{r['sil']},{r['ncl']}\n")
            fh.flush()
            n += 1
            if n % 25 == 0:
                print(f'{n}/{len(J)}', flush=True)
    print('done', flush=True)
