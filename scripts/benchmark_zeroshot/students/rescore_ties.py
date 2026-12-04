"""
Latent collapse and tie-aware pairing on every stored evaluation latent file (2026-11-13).

Why: students with a final ReLU + L2 normalisation trained without dropout collapse to sparse, often one-hot latents, so many nuclei share
identical points. eclare.eval_utils.foscttm_moscot counts only strictly closer nuclei (c < d_true), so a tie with the true partner counts
as a match: identical points inflate 1-FOSCTTM. Tie-aware FOSCTTM counts each tie (other than the true partner) as half closer, the usual
convention for ranks with ties.

For each latents_target_eval*.npz under $OUTPATH (Fig. 2a zero-shot *_zs06084010, native benchmark *_nat08111004, student_regime):
  foscttm_strict     1 - FOSCTTM as published (paired targets only; raw latents, as align_metrics)
  foscttm_tieaware   1 - FOSCTTM with ties counted as half
  per modality:      median active units (|z| > 1e-6), fraction with <= 3 active, fraction all-zero, fraction of rows identical to another
                     row (rounded to 1e-4), number of identical groups, largest group
Resumable (cache keyed by path and mtime).
  python rescore_ties.py [--workers 6] -> $OUTPATH/student_regime/collapse/ties_long.csv
"""
import os
import sys
import glob
import argparse
from multiprocessing import Pool

for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[k] = '2'
os.environ['MKL_THREADING_LAYER'] = 'GNU'
import numpy as np
import pandas as pd

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
OUT = os.path.join(OUTPATH, 'student_regime', 'collapse', 'ties_long.csv')


def collapse_stats(z, prefix):
    act = (np.abs(z) > 1e-6).sum(1)
    _, inv, cnt = np.unique(np.round(z, 4), axis=0, return_inverse=True, return_counts=True)
    inv = np.asarray(inv).ravel()
    return {f'{prefix}_med_active': float(np.median(act)), f'{prefix}_frac_le3': float((act <= 3).mean()),
            f'{prefix}_frac_zero': float((act == 0).mean()), f'{prefix}_frac_dup': float((cnt[inv] > 1).mean()),
            f'{prefix}_n_dup_groups': int((cnt > 1).sum()), f'{prefix}_largest': int(cnt.max()), f'{prefix}_dim': int(z.shape[1])}


def foscttm(x, y, chunk=1000):
    """returns (1 - FOSCTTM strict, 1 - FOSCTTM tie-aware); x[i] pairs y[i]; Euclidean distances as foscttm_moscot"""
    x = x.astype(np.float64); y = y.astype(np.float64)
    n = len(x)
    xx = (x ** 2).sum(1); yy = (y ** 2).sum(1)
    d = np.sqrt(np.maximum(xx + yy - 2 * (x * y).sum(1), 0))
    s_x = np.zeros(n); t_x = np.zeros(n); s_y = np.zeros(n); t_y = np.zeros(n)
    for i in range(0, n, chunk):  # rows: x_i vs all y
        c = np.sqrt(np.maximum(xx[i:i + chunk, None] + yy[None, :] - 2 * x[i:i + chunk] @ y.T, 0))
        di = d[i:i + chunk, None]; tol = 1e-9 + 1e-6 * di
        s_x[i:i + chunk] = (c < di - tol).sum(1); t_x[i:i + chunk] = (np.abs(c - di) <= tol).sum(1) - 1
    for i in range(0, n, chunk):  # columns: y_j vs all x
        c = np.sqrt(np.maximum(yy[i:i + chunk, None] + xx[None, :] - 2 * y[i:i + chunk] @ x.T, 0))
        di = d[i:i + chunk, None]; tol = 1e-9 + 1e-6 * di
        s_y[i:i + chunk] = (c < di - tol).sum(1); t_y[i:i + chunk] = (np.abs(c - di) <= tol).sum(1) - 1
    strict = ((s_x + s_y) / 2 / n).mean()
    tie = ((s_x + 0.5 * t_x + s_y + 0.5 * t_y) / 2 / n).mean()
    return 1 - strict, 1 - tie


def one(path):
    try:
        z = np.load(path, allow_pickle=False)
        rel = os.path.relpath(path, OUTPATH).split(os.sep)
        row = dict(path=os.path.relpath(path, OUTPATH), mtime=os.path.getmtime(path), file=rel[-1])
        if rel[0] == 'student_regime':
            row.update(bench='student_regime', method=rel[1], target=rel[2], source=rel[3], rep=rel[4])
        else:
            row.update(bench='zeroshot' if rel[0].endswith('zs06084010') else 'native', method=rel[0], target=rel[1], source=rel[2], rep=rel[3])
        r, a = z['rna'], z['atac']
        row.update(collapse_stats(r, 'rna')); row.update(collapse_stats(a, 'atac'))
        paired = 'atac_barcodes' not in z.files and r.shape == a.shape
        if paired:
            row['foscttm_strict'], row['foscttm_tieaware'] = foscttm(r, a)
        return row
    except Exception as e:
        return dict(path=os.path.relpath(path, OUTPATH), error=repr(e))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--patterns', nargs='+', default=['*_zs06084010/*/*/*/latents_target_eval*.npz', '*_nat08111004/*/*/*/latents_target_eval*.npz',
                                                       'student_regime/*/*/*/*/latents_target_eval*.npz'])
    a = p.parse_args()
    files = sorted(set(sum([glob.glob(os.path.join(OUTPATH, pt)) for pt in a.patterns], [])))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    old = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=['path', 'mtime'])
    seen = {(p_, m) for p_, m in zip(old.path, old.mtime)}
    todo = [f for f in files if (os.path.relpath(f, OUTPATH), os.path.getmtime(f)) not in seen]
    print(f'{len(files)} files, {len(todo)} to score', flush=True)
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(one, todo, chunksize=4)):
            rows.append(r)
            if (i + 1) % 200 == 0 or i + 1 == len(todo):
                new = pd.concat([old[~old.path.isin([x['path'] for x in rows])], pd.DataFrame(rows)], ignore_index=True)
                new.to_csv(OUT, index=False); print(f'{i + 1}/{len(todo)}', flush=True)


if __name__ == '__main__':
    main()
