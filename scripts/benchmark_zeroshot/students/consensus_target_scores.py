"""
Benchmark metrics of the teachers' consensus itself (user request 2026-11-25: panel c of rr_loso_weights_clean scored on iLISI).
The weighted concatenation z = [sqrt(w_1) z_1, ..., sqrt(w_K) z_K] of the teachers' L2-normalised embeddings has unit norm and cosine
similarities sum_t w_t cos_t, i.e. exactly the consensus similarity matrix of consensus OT (raw average), for RNA-ATAC and within-modality
pairs alike; scoring it with the shared evaluator gives the iLISI / NMI / ARI / 1-FOSCTTM of the alignment target per weighting.
Estimators: each teacher alone, uniform weights, LOSO weights, oracle weights (paired targets only; fitted on the target pairing).
  python consensus_target_scores.py [--workers 10] -> $OUTPATH/student_regime/rule_reappraisal/consensus_target_scores.csv
"""
import os
import sys
import json
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import pandas as pd

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
TEACH = os.path.join(OUTPATH, 'clip_teacher_nat08111004')
WD = os.path.join(OUTPATH, 'student_regime', 'ensemble_diag')
DATASETS = ['DLPFC_Anderson', 'Midbrain_Adams', 'DLPFC_Ma', 'PFC_Zhu']


def job(T, r, name, weights):
    from evaluate_latents import check_native, score
    Zr, Za = [], []
    ref = None
    for s, w in weights.items():
        z = np.load(os.path.join(TEACH, T, s, str(r), 'latents_target_eval.npz'), allow_pickle=True)
        bc = (tuple(z['barcodes']), tuple(z['atac_barcodes']) if 'atac_barcodes' in z.files else None)
        assert ref is None or bc == ref, 'teacher latents in different nucleus order'; ref = bc
        nr = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        Zr.append(np.sqrt(w) * nr(z['rna'])); Za.append(np.sqrt(w) * nr(z['atac']))
    s0 = next(iter(weights))
    _, _, ct_r, ct_a = check_native(os.path.join(TEACH, T, s0, str(r), 'latents_target_eval.npz'), T, r, os.path.join(OUTPATH, 'zeroshot_inputs'))
    m = score(np.hstack(Zr), np.hstack(Za), ct_r, ct_a)
    return dict(target=T, rep=r, estimator=name, weights=json.dumps({k: round(v, 4) for k, v in weights.items()}),
                pair=1 - m.foscttm_score if T != 'MDD' else np.nan, ilisi=m.ilisis, nmi=m.nmi, ari=m.ari, asw=m.clisis)


def main():
    p = ArgumentParser(); p.add_argument('--workers', type=int, default=10); a = p.parse_args()
    jobs = []
    for T in DATASETS + ['MDD']:
        teachers = [s for s in DATASETS if s != T]
        for r in range(3):
            wj = json.load(open(os.path.join(WD, f'weights_{T}_{r}.json')))
            for s in teachers:
                jobs.append((T, r, f'teacher:{s}', {s: 1.0}))
            jobs.append((T, r, 'uniform', {s: 1 / len(teachers) for s in teachers}))
            for est in ['loso', 'oracle']:
                if est in wj:
                    w = {s: float(wj[est][s]) for s in teachers}; tot = sum(w.values())
                    jobs.append((T, r, est, {s: v / tot for s, v in w.items()}))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(job, *zip(*jobs)))
    df = pd.DataFrame(rows); out = os.path.join(OUTPATH, 'student_regime', 'rule_reappraisal', 'consensus_target_scores.csv')
    df.to_csv(out, index=False); print(out)
    df['kind'] = df.estimator.where(~df.estimator.str.startswith('teacher:'), 'teacher')
    print(df.groupby(['target', 'kind'])[['pair', 'ilisi', 'nmi', 'ari']].mean().round(3).to_string())


if __name__ == '__main__':
    main()
