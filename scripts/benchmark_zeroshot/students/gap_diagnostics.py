"""
Modality-gap diagnostics of native-protocol latents (eclare_env, CPU). For one leaf <method_dir>/<target>/<source>/<rep>:
  geometry of the L2-normalized latents (as scored: align_metrics normalizes before iLISI / kNN):
    gap         ||mean(RNA) - mean(ATAC)||  (modality gap, Liang et al. 2022)
    cos_matched mean cosine of the true RNA-ATAC pairs (paired targets only)
    cos_cross   mean cosine of random RNA-ATAC pairs; cos_rna / cos_atac: random within-modality pairs
    mix30       mean fraction of each nucleus' 30 nearest neighbours (cosine) that belong to the other modality (0.5 = fully mixed)
  'centered' rescoring: each modality's latents minus that modality's mean (eval nuclei), renormalized, scored with the evaluator's
  score() -> iLISI, NMI, ARI, ASW, FOSCTTM. If iLISI recovers while pairing/NMI hold, the low mixing is a rigid modality offset.
  --center_ref train: subtract instead the modality means of latents stored in <leaf>/latents_center_ref.npz (inductive variant).
Writes <outroot>/<method>/<target>/<source>/<rep>.json
  python gap_diagnostics.py --leaf DIR --method NAME --outroot DIR [--no_rescore]
"""
import os
import sys
import json
from argparse import ArgumentParser
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate_latents import check_native, score
from io_utils import INPUTS_DIR

import numpy as np
from sklearn.neighbors import NearestNeighbors


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def geometry(rna, atac, paired, rng):
    r, a = unit(rna), unit(atac)
    out = {'gap': float(np.linalg.norm(r.mean(0) - a.mean(0))),
           'norm_mean_rna': float(np.linalg.norm(r.mean(0))), 'norm_mean_atac': float(np.linalg.norm(a.mean(0)))}
    n = min(len(r), len(a))
    i, j = rng.integers(0, len(r), 20000), rng.integers(0, len(a), 20000)
    out['cos_cross'] = float(np.mean(np.sum(r[i] * a[j], 1)))
    i2, j2 = rng.integers(0, len(r), 20000), rng.integers(0, len(r), 20000)
    out['cos_rna'] = float(np.mean(np.sum(r[i2] * r[j2], 1)))
    i3, j3 = rng.integers(0, len(a), 20000), rng.integers(0, len(a), 20000)
    out['cos_atac'] = float(np.mean(np.sum(a[i3] * a[j3], 1)))
    if paired:
        out['cos_matched'] = float(np.mean(np.sum(r[:n] * a[:n], 1)))
    X = np.vstack([r, a]); mod = np.r_[np.zeros(len(r)), np.ones(len(a))]
    nn = NearestNeighbors(n_neighbors=31, metric='cosine').fit(X)
    idx = nn.kneighbors(X, return_distance=False)[:, 1:]
    out['mix30'] = float(np.mean(mod[idx] != mod[:, None]))
    return out


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('--leaf', required=True); p.add_argument('--method', required=True); p.add_argument('--outroot', required=True)
    p.add_argument('--inputs_dir', default=INPUTS_DIR); p.add_argument('--no_rescore', action='store_true')
    args = p.parse_args()
    parts = os.path.normpath(args.leaf).split(os.sep)
    target, source, rep = parts[-3], parts[-2], int(parts[-1])
    rna, atac, ct_rna, ct_atac = check_native(os.path.join(args.leaf, 'latents_target_eval.npz'), target, rep, args.inputs_dir)
    paired = ct_atac is None
    rng = np.random.default_rng(0)
    res = {'method': args.method, 'target': target, 'source': source, 'rep': rep, 'raw': geometry(rna, atac, paired, rng)}
    rc, ac = rna - rna.mean(0), atac - atac.mean(0)
    res['centered'] = geometry(rc, ac, paired, rng)
    if not args.no_rescore:
        m = score(unit(rc), unit(ac), ct_rna, ct_atac)
        res['centered'].update({k: float(m[k]) for k in ['ilisis', 'nmi', 'ari', 'clisis', 'foscttm_score']})
    out = os.path.join(args.outroot, args.method, target, source, f'{rep}.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, 'w'), indent=1)
    c = res['centered']
    print(f"{args.method} {target} {source} {rep}: gap {res['raw']['gap']:.3f} mix30 {res['raw']['mix30']:.3f} -> centered mix30 {c['mix30']:.3f}"
          + (f" iLISI {c['ilisis']:.3f} NMI {c['nmi']:.3f} 1-FOSCTTM {1 - c['foscttm_score']:.3f}" if 'ilisis' in c else ''), flush=True)
