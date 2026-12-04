"""
Donor (batch) mixing of the evaluation embeddings (user request 2026-11-11; Theme H: R1.m1 kBET with donor / batch labels, R2.6 batch
effects). The Fig. 2 kBET used the source-target configuration as its batch label; here the batch label is the donor, and mixing is
measured within each modality and within each cell type (donor differences in cell-type composition would otherwise count as batch
effects), on the same evaluation nuclei for every method.
Per modality (RNA rows, ATAC rows), per cell type with >= 50 nuclei from >= 2 donors (k = 30 nearest neighbours, cosine):
  donor_ilisi   kNN inverse Simpson index of donor labels, rescaled to 0 (donor-pure neighbourhoods) - 1 (the cell type's donor
                composition), n-weighted mean (numpy; scib-metrics' JAX version is too slow on CPU)
  donor_kbet    kBET acceptance rate with donor labels (chi-square per neighbourhood, Buttner et al. 2019), n-weighted mean
Reference rows "raw": the target's own RNA PCA (50 components of 2000 HVGs) and ATAC LSI (components 2-51), fitted on the evaluation
nuclei, i.e. the donor structure of unintegrated data. No method was given donor labels.
  python donor_mixing.py --targets DLPFC_Anderson Midbrain_Adams DLPFC_Ma PFC_Zhu MDD --reps 0 1 2 [--extra_configs CFG ...]
Output: $OUTPATH/student_regime/donor_mixing/donor_mixing_long.csv (+ summary.md)
"""
import os
import sys
import glob
from argparse import ArgumentParser

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from io_utils import native_splits, raw_path, OUTPATH, DATASETS, SourceFittedPCA, SourceFittedLSI

import numpy as np
import pandas as pd
import anndata as ad
from sklearn.neighbors import NearestNeighbors
from scipy.stats import chi2

ID = '08111004'
SR = os.path.join(OUTPATH, 'student_regime')
NEW = 'p0+mmd10+mid'
BASELINES = [('GLUE', 'glue', 'none'), ('multiVI', 'multivi', 'ref'), ('Cobolt', 'cobolt', 'ref'), ('Seurat bridge', 'seurat_bridge', 'ref'),
             ('scJoint', 'scjoint', 'none'), ('scDART', 'scdart', 'none'), ('scCross', 'sccross', 'none')]


def method_leaves(T, r, extra):
    out = []
    if T == 'MDD':
        srcs = DATASETS
        for s in srcs:
            out += [('CLIP teacher', s, os.path.join(OUTPATH, f'clip_teacher_nat{ID}', T, s, str(r)), 'latents_target_eval.npz'),
                    ('KD-CLIP published model', s, os.path.join(OUTPATH, f'pub_kdclip_nat{ID}', T, s, str(r)), 'latents_target_eval.npz')]
        out += [('ECLARE published model', 'all', os.path.join(OUTPATH, f'pub_eclare_nat{ID}', T, 'all', str(r)), 'latents_target_eval.npz'),
                ('ECLARE published model, dropout off', 'all', os.path.join(OUTPATH, f'pub_eclare_nodropout_nat{ID}', T, 'all', str(r)), 'latents_target_eval.npz')]
    else:
        srcs = [d for d in DATASETS if d != T]
        for s in srcs:
            out += [('CLIP teacher', s, os.path.join(OUTPATH, f'clip_teacher_nat{ID}', T, s, str(r)), 'latents_target_eval.npz'),
                    ('KD-CLIP published regime', s, os.path.join(OUTPATH, f'kdclip_nat{ID}', T, s, str(r)), 'latents_target_eval.npz')]
        out += [('ECLARE published regime', 'all', os.path.join(OUTPATH, f'eclare_nat{ID}', T, 'all', str(r)), 'latents_target_eval.npz'),
                ('ECLARE published regime, dropout off', 'all', os.path.join(OUTPATH, f'eclare_nat{ID}', T, 'all', str(r)), 'latents_target_eval_nodropout.npz')]
    for s in srcs:
        out.append(('KD-CLIP new regime', s, os.path.join(SR, f'kdclip_{NEW}', T, s, str(r)), 'latents_target_eval.npz'))
    out.append(('ECLARE new regime', 'all', os.path.join(SR, f'eclare_{NEW}', T, 'all', str(r)), 'latents_target_eval.npz'))
    out.append(('ECLARE new regime, consensus OT', 'all', os.path.join(SR, f'eclare_{NEW}+otfused+fraw', T, 'all', str(r)), 'latents_target_eval.npz'))
    for cfg in extra:
        out.append((f'ECLARE {cfg}', 'all', os.path.join(SR, f'eclare_{cfg}', T, 'all', str(r)), 'latents_target_eval.npz'))
    for name, d, sub in BASELINES:
        out.append((name, sub, os.path.join(OUTPATH, f'{d}_nat{ID}', T, sub, str(r)), 'latents_target_eval.npz'))
    return out


def mixing(X, donors, cts, k=30, min_n=50):
    """n-weighted means over cell types (within modality) of
      donor_ilisi  kNN inverse Simpson index of donor labels (k = 30, cosine), rescaled so that 0 = donor-pure neighbourhoods and
                   1 = the donor composition of the cell type (1 / sum f^2 for donor frequencies f)
      donor_kbet   kBET acceptance rate (Buttner et al. 2019): chi-square test of each neighbourhood's donor counts against the cell
                   type's donor frequencies (df = n_donors - 1), share of nuclei with p >= 0.05"""
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    res, n_tot = {'donor_ilisi': 0., 'donor_kbet': 0.}, 0
    for c in pd.unique(cts):
        m = cts == c
        n = int(m.sum())
        u, b = np.unique(donors[m], return_inverse=True)
        nd = len(u)
        if n < min_n or nd < 2:
            continue
        kk = min(k, n - 1)
        idx = NearestNeighbors(n_neighbors=kk + 1).fit(X[m]).kneighbors(X[m], return_distance=False)[:, 1:]
        counts = np.zeros((n, nd))
        np.add.at(counts, (np.repeat(np.arange(n), kk), b[idx].ravel()), 1)
        f = np.bincount(b, minlength=nd) / n
        simpson = 1 / ((counts / kk) ** 2).sum(1)
        il = (simpson.mean() - 1) / max(1 / (f ** 2).sum() - 1, 1e-12)
        expct = kk * f
        stat = ((counts - expct) ** 2 / expct).sum(1)
        kb = float((chi2.sf(stat, df=nd - 1) >= 0.05).mean())
        res['donor_ilisi'] += n * il; res['donor_kbet'] += n * kb; n_tot += n
    return {k_: v / max(n_tot, 1) for k_, v in res.items()} | {'n_used': int(n_tot)}


def main():
    p = ArgumentParser()
    p.add_argument('--targets', nargs='+', default=DATASETS + ['MDD'])
    p.add_argument('--reps', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--extra_configs', nargs='+', default=[])
    p.add_argument('--outdir', default=os.path.join(SR, 'donor_mixing'))
    p.add_argument('--append', action='store_true', help='keep the rows of an existing donor_mixing_long.csv; compute only the missing '
                   '(target, replicate, method, source)')
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    long_csv = os.path.join(a.outdir, 'donor_mixing_long.csv')
    old = pd.read_csv(long_csv) if a.append and os.path.exists(long_csv) else pd.DataFrame()
    have = set(map(tuple, old[['target', 'rep', 'method', 'source']].astype(str).values)) if len(old) else set()
    rows = old.to_dict('records') if len(old) else []
    for T in a.targets:
        for r in a.reps:
            need_raw = (T, str(r), 'raw (PCA / LSI)', '-') not in have
            todo = [(n_, s_, l_, f_) for n_, s_, l_, f_ in method_leaves(T, r, a.extra_configs)
                    if (T, str(r), n_, s_) not in have and os.path.exists(os.path.join(l_, f_))]
            if not need_raw and not todo:
                continue
            _, ev, meta = native_splits(T, r)
            ## raw (unintegrated) references
            if need_raw:
                bc = {m: pd.Index(ev[m]) for m in ['rna', 'atac']}
                full = {m: ad.read_h5ad(raw_path(T, m)) for m in ['rna', 'atac']}
                X = {'rna': SourceFittedPCA(n_components=50).fit(full['rna'][bc['rna']].X).transform(full['rna'][bc['rna']].X),
                     'atac': SourceFittedLSI(n_components=51).fit(full['atac'][bc['atac']].X).transform(full['atac'][bc['atac']].X)[:, 1:]}
                del full
                for m in ['rna', 'atac']:
                    d = meta[m].loc[bc[m], 'donor'].astype(str).values; c = meta[m].loc[bc[m], 'cell_type'].astype(str).values
                    rows.append({'target': T, 'rep': r, 'method': 'raw (PCA / LSI)', 'source': '-', 'modality': m, **mixing(X[m], d, c)})
            for name, src, leaf, f in todo:
                path = os.path.join(leaf, f)
                z = np.load(path, allow_pickle=True)
                bcs = {'rna': z['barcodes'].astype(str), 'atac': (z['atac_barcodes'] if 'atac_barcodes' in z.files else z['barcodes']).astype(str)}
                for m in ['rna', 'atac']:
                    d = meta[m].loc[bcs[m], 'donor'].astype(str).values; c = meta[m].loc[bcs[m], 'cell_type'].astype(str).values
                    rows.append({'target': T, 'rep': r, 'method': name, 'source': src, 'modality': m, **mixing(np.asarray(z[m], dtype=np.float32), d, c)})
            print(f'{T} rep {r}: {len(rows)} rows', flush=True)
            pd.DataFrame(rows).to_csv(long_csv, index=False)
    df = pd.DataFrame(rows)
    ## per method: mean over sources and replicates within target, then over the paired targets (and MDD separately)
    per_t = df.groupby(['method', 'target', 'modality'])[['donor_ilisi', 'donor_kbet']].mean().reset_index()
    lines = ['# Donor mixing within cell type (Theme H)', '', 'Scaled donor iLISI / kBET acceptance (donor labels), within modality and '
             'cell type, n-weighted; mean over sources and replicates per target. Higher = donors more mixed. "raw" = unintegrated PCA / LSI.', '']
    for grp, sel in [('Paired targets (mean of 4)', per_t.target != 'MDD'), ('MDD', per_t.target == 'MDD')]:
        s = per_t[sel].groupby(['method', 'modality'])[['donor_ilisi', 'donor_kbet']].mean().unstack('modality')
        if len(s):
            s.columns = [f'{a}_{b}' for a, b in s.columns]
            lines += [f'## {grp}', '', s.round(3).to_markdown(), '']
    open(os.path.join(a.outdir, 'summary.md'), 'w').write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
