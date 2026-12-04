"""
Teacher weights by averaging the per-dataset oracle stacks (user recipe 2026-11-28).
For each paired dataset V, ensemble_diagnostics.py fitted non-negative stacking coefficients of the teachers not trained on V that best
recover V's true RNA-ATAC partners ('oracle' entry of weights_<V>_<rep>.json, normalised to sum 1). A target's teacher weights are the
mean of each teacher's oracle weights over the oracles of the allowed datasets, renormalised to sum 1:
  MDD                all four paired oracles
  paired target T    oracles of the datasets other than T (T's own pairing never enters its weights)
Written as weights_<target>_<rep>.json with keys 'avg_oracle' and 'loso' (same values, so student_native.py --teacher_weights loso
--weights_dir <this dir> uses them) to $OUTPATH/student_regime/ensemble_diag_avgoracle/.
  python avg_oracle_weights.py
"""
import os
import json
import numpy as np

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
D = ['DLPFC_Anderson', 'Midbrain_Adams', 'DLPFC_Ma', 'PFC_Zhu']
WD = os.path.join(OUTPATH, 'student_regime', 'ensemble_diag')
OUT = os.path.join(OUTPATH, 'student_regime', 'ensemble_diag_avgoracle')


def avg_oracle(rep, teachers, datasets):
    W = {V: json.load(open(os.path.join(WD, f'weights_{V}_{rep}.json')))['oracle'] for V in datasets}
    m = {t: float(np.mean([W[V][t] for V in datasets if t in W[V]])) for t in teachers}
    tot = sum(m.values())
    return {t: v / tot for t, v in m.items()}, {t: sum(t in W[V] for V in datasets) for t in teachers}


def main():
    os.makedirs(OUT, exist_ok=True)
    for rep in [0, 1, 2]:
        for T in D + ['MDD']:
            teachers = D if T == 'MDD' else [d for d in D if d != T]
            datasets = D if T == 'MDD' else [d for d in D if d != T]
            w, n = avg_oracle(rep, teachers, datasets)
            json.dump({'avg_oracle': w, 'loso': w, 'n_oracles': n}, open(os.path.join(OUT, f'weights_{T}_{rep}.json'), 'w'), indent=1)
            print(rep, T, {k: round(v, 3) for k, v in w.items()}, n)


if __name__ == '__main__':
    main()
