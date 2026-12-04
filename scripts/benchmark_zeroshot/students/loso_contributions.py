"""
What earns a teacher its LOSO weight (user request 2026-11-25): on the held-out paired validation datasets used by the LOSO fit (neither the
teacher's training dataset nor the target), how much worse are the true RNA-ATAC partners recovered when that teacher is removed from the
consensus? Teachers' zero-shot latents of the validation datasets (clip_teacher_nat08111004/<V>/<S>/<rep>), 3,000 nuclei per dataset as the
fit (seed 0). Per (target, rep, teacher), mean over the validation datasets where it is available:
  d_ll    drop in the stacking objective (mean log-probability of the true partner, rows and columns) with the fitted coefficients
  d_top1  drop in the share of nuclei whose true partner is the most similar nucleus, uniform-weight consensus of raw cosines
  d_pair  drop in 1-FOSCTTM of the uniform-weight consensus
  alone_* the same quantities for the teacher alone
  python loso_contributions.py -> $OUTPATH/student_regime/rule_reappraisal/loso_contributions.csv
"""
import os
import json
import numpy as np
import pandas as pd
import torch

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
TEACH = os.path.join(OUTPATH, 'clip_teacher_nat08111004')
WD = os.path.join(OUTPATH, 'student_regime', 'ensemble_diag')
D = ['DLPFC_Anderson', 'Midbrain_Adams', 'DLPFC_Ma', 'PFC_Zhu']


def cos(V, S, r, idx):
    z = np.load(os.path.join(TEACH, V, S, str(r), 'latents_target_eval.npz'), allow_pickle=True)
    n = lambda x: torch.nn.functional.normalize(torch.from_numpy(np.asarray(x, np.float32)), dim=1)
    return n(z['atac'][idx]) @ n(z['rna'][idx]).T, tuple(z['barcodes'])


def zs(C):
    return (C - C.mean()) / C.std()


def ll(F):
    return float(0.5 * (F.log_softmax(1).diagonal().mean() + F.log_softmax(0).diagonal().mean()))


def top1(C):
    return float(0.5 * ((C.argmax(1) == torch.arange(len(C))).float().mean() + (C.argmax(0) == torch.arange(len(C))).float().mean()))


def pair(C):
    d = C.diagonal()
    return float(1 - 0.5 * ((C > d[:, None]).float().mean() + (C > d[None, :]).float().mean()))


rows = []
for T in D + ['MDD']:
    teachers = [s for s in D if s != T]
    for r in range(3):
        beta = json.load(open(os.path.join(WD, f'weights_{T}_{r}.json')))['loso_raw']
        w = json.load(open(os.path.join(WD, f'weights_{T}_{r}.json')))['loso']
        for V in [v for v in D if v != T]:
            avail = [s for s in teachers if s != V]
            n = 5000; idx = np.sort(np.random.default_rng(0).choice(n, 3000, replace=False))
            C = {}; ref = None
            for s in avail:
                C[s], bc = cos(V, s, r, idx); assert ref is None or bc == ref; ref = bc
            F_all = sum(beta[s] * zs(C[s]) for s in avail); M_all = sum(C[s] for s in avail) / len(avail)
            for s in avail:
                rest = [x for x in avail if x != s]
                F_wo = sum(beta[x] * zs(C[x]) for x in rest); M_wo = sum(C[x] for x in rest) / len(rest)
                rows.append(dict(target=T, rep=r, teacher=s, val=V, weight=w[s],
                                 d_ll=ll(F_all) - ll(F_wo), d_top1=top1(M_all) - top1(M_wo), d_pair=pair(M_all) - pair(M_wo),
                                 alone_ll=ll(beta[s] * zs(C[s])), alone_top1=top1(C[s]), alone_pair=pair(C[s])))
df = pd.DataFrame(rows)
out = os.path.join(OUTPATH, 'student_regime', 'rule_reappraisal', 'loso_contributions.csv'); df.to_csv(out, index=False); print(out)
from scipy.stats import spearmanr
g = df.groupby(['target', 'teacher']).mean(numeric_only=True).reset_index()
for k in ['d_ll', 'd_top1', 'd_pair', 'alone_top1', 'alone_pair']:
    print(k.ljust(11), [round(spearmanr(x[k], x.weight)[0], 2) for _, x in g.groupby('target')], 'pooled', round(spearmanr(g[k], g.weight)[0], 2))
print(g[['target', 'teacher', 'weight', 'd_ll', 'd_top1', 'd_pair', 'alone_top1']].round(4).to_string())
