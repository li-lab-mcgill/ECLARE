"""
Teacher confidence proxies (label-free, computed on the target itself, as ECLARE's own weighting) vs source-domain LOSO stacking weights
vs the teachers' true quality on the target.

Proxies, per teacher, on unpaired 800 x 800 batches of the target evaluation nuclei (RNA from one half, ATAC from the other, as in
training; logits = e * cosine, T = 1):
  ot_conf      mean cosine of the OT-matched pairs (1 - transport cost): ECLARE's argmax criterion and the input of the manuscript's
               softmax weights (Eq. ensemble_lp)
  neg_entropy  minus the mean entropy of the teacher's row / column softmax distributions (entropy-based confidence)
  max_prob     mean maximum softmax probability
  ot_logprob   mean log softmax probability of the OT partner (= offset - alignment loss: the per-teacher term of ECLARE's KD
               confidence weights, distil_loss_weighting)
References: LOSO weights (ensemble_diagnostics.py, fitted on the other paired datasets only), oracle stacking weights (target pairing;
paired targets only), teacher quality on the target (1 - FOSCTTM, cross-modal cell-type NN; ensemble_diag eval_*.csv).
Agreement within each target x replicate (3 or 4 teachers): Spearman, and pairwise concordance (fraction of teacher pairs ordered the
same way), pooled over target x replicate cells.

  python confidence_vs_loso.py  -> $OUTPATH/student_regime/ensemble_diag/confidence_vs_loso_{long,agreement}.csv

Degraded teachers (2026-11-13): --deg_modes shuf ctswap ctswap2 scores every (paired target, replaced teacher) cell of
run_deg_diagnostics.sh <mode> (rep 0): rank of the degraded teacher among the 3 under each proxy, the LOSO / oracle weights and its
true quality (1 = highest); 'picked' = rank 1 (argmax would follow it); otsoft_w = its weight under the manuscript's softmax of the
OT confidences (= --ot_ensemble softmax).
  python confidence_vs_loso.py --deg_modes shuf ctswap ctswap2 -> ensemble_diag/confidence_deg_{long,summary}.csv
"""
import os
import sys
import json
import itertools

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import torch
import ot
from scipy.stats import spearmanr

from io_utils import OUTPATH, DATASETS, reference_datasets
from ensemble_diagnostics import load_lat, TEACH, SCALE

D = os.path.join(OUTPATH, 'student_regime', 'ensemble_diag')
PROXIES = ['ot_conf', 'neg_entropy', 'max_prob', 'ot_logprob']


def proxies(r, a, n_batches=30, bs=800, seed=0):
    g = np.random.default_rng(seed)
    n_r, n_a = len(r), len(a)
    pr, pa = g.permutation(n_r), g.permutation(n_a)
    hr, ha = pr[: n_r // 2], pa[n_a // 2:]          # disjoint halves (unpaired, as in training)
    out = {k: [] for k in PROXIES}
    for b in range(n_batches):
        ir = g.choice(hr, bs, replace=False); ia = g.choice(ha, bs, replace=False)
        C = (a[ia] @ r[ir].T).double()              # ATAC x RNA cosines
        plan = torch.from_numpy(ot.emd(np.full(bs, 1 / bs), np.full(bs, 1 / bs), (1 - C).numpy()))
        lab = plan.argmax(1)
        L = SCALE * C
        P, PT = L.softmax(1), L.T.softmax(1)
        ent = -0.5 * ((P * P.clamp_min(1e-30).log()).sum(1).mean() + (PT * PT.clamp_min(1e-30).log()).sum(1).mean())
        out['ot_conf'].append(float(C[torch.arange(bs), lab].mean()))
        out['neg_entropy'].append(float(-ent))
        out['max_prob'].append(float(0.5 * (P.max(1).values.mean() + PT.max(1).values.mean())))
        out['ot_logprob'].append(float(L.log_softmax(1)[torch.arange(bs), lab].mean()))
    return {k: float(np.mean(v)) for k, v in out.items()}


def concord(x, y):
    pairs = list(itertools.combinations(range(len(x)), 2))
    s = [np.sign(x[i] - x[j]) * np.sign(y[i] - y[j]) for i, j in pairs]
    return float(np.mean([v > 0 for v in s if v != 0])) if any(v != 0 for v in s) else np.nan


def deg_main(modes):
    from io_utils import OUTPATH as OP
    rows, cache = [], {}
    for mode in modes:
        Dm = os.path.join(OP, 'student_regime', f'ensemble_diag_{mode}'); ddir = os.path.join(OP, f'clip_teacher_{mode}08111004')
        for T in DATASETS:
            teachers = reference_datasets(T)
            for sd in teachers:
                wf, ef = os.path.join(Dm, f'weights_{T}_0_deg_{sd}.json'), os.path.join(Dm, f'eval_{T}_0_deg_{sd}.csv')
                if not (os.path.exists(wf) and os.path.exists(ef)):
                    print('missing', mode, T, sd, flush=True); continue
                w = json.load(open(wf)); ev = pd.read_csv(ef).set_index('estimator')
                cell = []
                for s in teachers:
                    leaf = os.path.join(ddir if s == sd else TEACH, T, s, '0')
                    if leaf not in cache:
                        r, a, _, _ = load_lat(leaf); cache[leaf] = proxies(r, a, seed=0)
                    q = ev.loc[f'teacher:{s}']
                    cell.append(dict(mode=mode, target=T, deg=sd, teacher=s, is_deg=s == sd, **cache[leaf], loso=w['loso'][s],
                                     oracle=w['oracle'][s], q_pair=q['foscttm'], q_ct=q['ct_nn']))
                c = pd.DataFrame(cell); e = np.exp(c.ot_conf - c.ot_conf.max()); c['otsoft_w'] = e / e.sum()
                rows += c.to_dict('records')
                print(mode, T, sd, flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(D, 'confidence_deg_long.csv'), index=False)
    keys = PROXIES + ['loso', 'oracle', 'q_pair', 'q_ct']
    for k in keys:
        df[f'rank_{k}'] = df.groupby(['mode', 'target', 'deg'])[k].rank(ascending=False, method='min')
    bad = df[df.is_deg]
    summ = []
    for mode, b in bad.groupby('mode', sort=False):
        row = dict(mode=mode, n_cells=len(b), loso_w=b.loso.mean(), loso_w_max=b.loso.max(), oracle_w=b.oracle.mean(), otsoft_w=b.otsoft_w.mean(),
                   q_pair=b.q_pair.mean(), q_ct=b.q_ct.mean())
        for k in keys:
            row[f'rank_{k}'] = b[f'rank_{k}'].mean(); row[f'picked_{k}'] = int((b[f'rank_{k}'] == 1).sum())
        summ.append(row)
    sm = pd.DataFrame(summ); sm.to_csv(os.path.join(D, 'confidence_deg_summary.csv'), index=False)
    pd.set_option('display.width', 250)
    print(sm.round(3).T.to_string())
    print(df[['mode', 'target', 'deg', 'teacher', 'is_deg'] + PROXIES + ['loso', 'q_pair', 'q_ct']].round(3).to_string(index=False))


def main():
    from argparse import ArgumentParser
    p = ArgumentParser(); p.add_argument('--deg_modes', nargs='*', default=None)
    if p.parse_args().deg_modes:
        return deg_main(p.parse_args().deg_modes)
    rows = []
    for T in DATASETS + ['MDD']:
        teachers = reference_datasets(T)
        for rep in [0, 1, 2]:
            wf = os.path.join(D, f'weights_{T}_{rep}.json'); ef = os.path.join(D, f'eval_{T}_{rep}.csv')
            if not (os.path.exists(wf) and os.path.exists(ef)):
                continue
            w = json.load(open(wf)); ev = pd.read_csv(ef).set_index('estimator')
            for s in teachers:
                r, a, _, _ = load_lat(os.path.join(TEACH, T, s, str(rep)))
                q = ev.loc[f'teacher:{s}']
                rows.append(dict(target=T, rep=rep, teacher=s, **proxies(r, a, seed=rep), loso=w['loso'][s], oracle=w.get('oracle', {}).get(s, np.nan),
                                 q_pair=q.get('foscttm', np.nan) if T != 'MDD' else np.nan, q_ct=q.get('ct_nn', np.nan)))
            print(T, rep, 'done', flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(D, 'confidence_vs_loso_long.csv'), index=False)
    refs = ['loso', 'oracle', 'q_pair', 'q_ct']
    agree = []
    for kind, sub in [('paired targets', df[df.target != 'MDD']), ('MDD', df[df.target == 'MDD'])]:
        for x in PROXIES + ['loso']:
            for y in refs:
                if x == y or sub[y].isna().all():
                    continue
                rho, con = [], []
                for _, c in sub.groupby(['target', 'rep']):
                    rho.append(spearmanr(c[x], c[y])[0]); con.append(concord(c[x].values, c[y].values))
                agree.append(dict(targets=kind, proxy=x, reference=y, n_cells=len(rho), mean_spearman=np.nanmean(rho), concordance=np.nanmean(con)))
    ag = pd.DataFrame(agree); ag.to_csv(os.path.join(D, 'confidence_vs_loso_agreement.csv'), index=False)
    pd.set_option('display.width', 200)
    print(ag.round(3).to_string(index=False))
    print(df.groupby(['target']).apply(lambda c: c.groupby('teacher')[PROXIES + ['loso', 'oracle', 'q_pair', 'q_ct']].mean()).round(3).to_string())


if __name__ == '__main__':
    main()
