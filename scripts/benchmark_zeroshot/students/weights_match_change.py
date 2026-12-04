"""
How much do the LOSO weights change the alignment target? (user request 2026-11-25) On the target's evaluation nuclei, random 800 x 800
RNA x ATAC batches (10 per target x rep; RNA and ATAC drawn independently, as in training), one OT matching on the consensus of raw teacher
cosines with uniform vs LOSO weights (as the student rule): share of RNA nuclei whose matched ATAC nucleus differs. Reference scales: two
single teachers' matchings (mean over teacher pairs), and uniform vs one teacher removed.
  -> $OUTPATH/student_regime/rule_reappraisal/weights_match_change.csv
"""
import os
import json
import itertools
import numpy as np
import pandas as pd
import torch
from ot import solve as ot_solve

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
TEACH = os.path.join(OUTPATH, 'clip_teacher_nat08111004'); WD = os.path.join(OUTPATH, 'student_regime', 'ensemble_diag')
D = ['DLPFC_Anderson', 'Midbrain_Adams', 'DLPFC_Ma', 'PFC_Zhu']


def match(C):
    plan = ot_solve(C.max() - C).plan
    return plan.argmax(0).numpy()  # matched ATAC row for each RNA column


rows = []
for T in D + ['MDD']:
    teachers = [s for s in D if s != T]
    for r in range(3):
        w = json.load(open(os.path.join(WD, f'weights_{T}_{r}.json')))['loso']
        Z = {}
        for s in teachers:
            z = np.load(os.path.join(TEACH, T, s, str(r), 'latents_target_eval.npz'), allow_pickle=True)
            n = lambda x: torch.nn.functional.normalize(torch.from_numpy(np.asarray(x, np.float32)), dim=1)
            Z[s] = (n(z['rna']), n(z['atac']))
        rng = np.random.default_rng(r)
        for b in range(10):
            ir, ia = rng.choice(5000, 800, replace=False), rng.choice(5000, 800, replace=False)
            C = {s: Z[s][1][ia] @ Z[s][0][ir].T for s in teachers}
            m_uni = match(sum(C.values()) / len(C))
            m_loso = match(sum(w[s] * C[s] for s in teachers) / sum(w.values()))
            single = {s: match(C[s]) for s in teachers}
            rows.append(dict(target=T, rep=r, batch=b, comparison='uniform vs LOSO weights', changed=float((m_uni != m_loso).mean())))
            for a, c in itertools.combinations(teachers, 2):
                rows.append(dict(target=T, rep=r, batch=b, comparison='one teacher vs another', changed=float((single[a] != single[c]).mean())))
            for s in teachers:
                rest = [x for x in teachers if x != s]
                rows.append(dict(target=T, rep=r, batch=b, comparison='uniform vs one teacher left out',
                                 changed=float((m_uni != match(sum(C[x] for x in rest) / len(rest))).mean())))
df = pd.DataFrame(rows); out = os.path.join(OUTPATH, 'student_regime', 'rule_reappraisal', 'weights_match_change.csv'); df.to_csv(out, index=False)
print(df.groupby(['target', 'comparison']).changed.mean().unstack().round(3).to_string())
