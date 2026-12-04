"""
Does the teacher-weight scheme change the hyperparameters selected on the paired targets? (user request 2026-11-28)
Compares LOSO stacking weights (wloso, Fig. 2 model) with averaged per-dataset oracle weights (wavg, avg_oracle_weights.py) for the
ECLARE selection groups (MMD weight at lambda 0.1, lambda at weight 10, lambda x weight jointly), and the teacher rule with wavg as a
candidate. Metrics from each leaf's metrics_summary.json (1-FOSCTTM, iLISI, NMI, ARI). Scores:
  SL  source-label combined = 0.4 * mean(1-FOSCTTM, iLISI) + 0.6 * mean(NMI, ARI)
  S4  uniform mean of the four
Leave-one-dataset-out: value picked on three paired datasets, checked on the fourth; also with the three cortical folds only.
  python avg_oracle_selection.py -> $OUTPATH/student_regime/selection/avg_oracle_selection.{md,csv}
"""
import os
import json
import glob
import numpy as np
import pandas as pd

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
SR = os.path.join(OUTPATH, 'student_regime')
OUT = os.path.join(SR, 'selection'); os.makedirs(OUT, exist_ok=True)
PAIRED = ['DLPFC_Anderson', 'DLPFC_Ma', 'Midbrain_Adams', 'PFC_Zhu']
WS, LAMS = [0, 1, 3, 10, 30, 100], ['', '+lam0', '+lam0.25', '+lam0.5', '+lam1']


def d(w, wt, lam=''):
    return f'eclare_p0+mmd{w}+mid+otfused+fraw+{wt}{lam}'


def load(dirs):
    rows = []
    for x in dirs:
        for f in glob.glob(os.path.join(SR, x, '*', 'all', '*', 'metrics_summary.json')):
            t, rep = f.split('/')[-4], int(f.split('/')[-2])
            m = json.load(open(f))['target']
            rows.append(dict(dir=x, target=t, rep=rep, pair=1 - m['foscttm_score'] if 'foscttm_score' in m and m['foscttm_score'] == m['foscttm_score'] else np.nan,
                             ilisi=m['ilisis'], nmi=m['nmi'], ari=m['ari']))
    D = pd.DataFrame(rows)
    D['SL'] = 0.4 * D[['pair', 'ilisi']].mean(1) + 0.6 * D[['nmi', 'ari']].mean(1)
    D['S4'] = D[['pair', 'ilisi', 'nmi', 'ari']].mean(1)
    return D


def label(x):
    if x == 'eclare_p0+mmd10+mid':
        return 'argmax rule'
    if x == 'eclare_p0+mmd10+mid+otfused+fraw':
        return 'plain consensus'
    return x.replace('eclare_p0+', '').replace('+mid+otfused+fraw', '')


def main():
    groups = {}
    for wt in ['wloso', 'wavg']:
        groups[f'MMD weight, lambda 0.1 [{wt}]'] = ([d(w, wt) for w in WS], d(10, wt))
        groups[f'lambda, weight 10 [{wt}]'] = ([d(10, wt, l) for l in LAMS], d(10, wt))
        groups[f'lambda x weight [{wt}]'] = ([d(w, wt, l) for w in WS for l in ['', '+lam0']], d(10, wt))
    ## ECLARE checks of KD-CLIP-chosen settings (run_eclare_bw_temp.sh)
    F = d(10, 'wloso')
    groups['MMD bandwidths, ECLARE [wloso]'] = ([F, 'eclare_p0+mmd10+wide+otfused+fraw+wloso'], F)
    groups['temperature, ECLARE [wloso]'] = ([F, F + '+T0.5', F + '+T2'], F)
    groups['teacher rule, incl. averaged oracle'] = (['eclare_p0+mmd10+mid', 'eclare_p0+mmd10+mid+otfused+fraw', d(10, 'wloso'), d(10, 'wavg')], d(10, 'wloso'))
    D = load(sorted({x for v, _ in groups.values() for x in v}))
    D = D[D.target.isin(PAIRED)]
    D.to_csv(os.path.join(OUT, 'avg_oracle_leaves.csv'), index=False)
    out, md = [], ['| setting | folds | score | chosen | best | gap | held-out agrees |', '|---|---|---|---|---|---|---|']
    for name, (dirs, ch) in groups.items():
        for folds, tg in [('4 paired', PAIRED), ('3 cortical', [t for t in PAIRED if t != 'Midbrain_Adams'])]:
            g = D[D.dir.isin(dirs) & D.target.isin(tg)]
            for sc in ['SL', 'S4']:
                piv = g.groupby(['dir', 'target'])[sc].mean().unstack().dropna(axis=1)
                piv = piv.dropna(axis=0)
                if piv.empty or ch not in piv.index:
                    continue
                mu = piv.mean(1)
                picks = [piv.drop(columns=T).mean(1).idxmax() for T in piv.columns]
                r = dict(setting=name, folds=folds, score=sc, chosen=label(ch), best=label(mu.idxmax()), gap=round(mu.max() - mu[ch], 4),
                         loto=f'{sum(p == ch for p in picks)}/{len(picks)}', picks=';'.join(label(p) for p in picks), n_values=len(piv))
                out.append(r)
                md.append(f"| {name} | {folds} | {sc} | {r['chosen']} | {r['best']} | {r['gap']:.3f} | {r['loto']} |")
    pd.DataFrame(out).to_csv(os.path.join(OUT, 'avg_oracle_selection.csv'), index=False)
    means = D.groupby('dir')[['pair', 'ilisi', 'nmi', 'ari', 'SL', 'S4']].mean().round(3)
    means.index = [label(i) for i in means.index]
    open(os.path.join(OUT, 'avg_oracle_selection.md'), 'w').write('\n'.join(md) + '\n\n' + means.to_markdown() + '\n')
    print('\n'.join(md)); print(means.to_string())


if __name__ == '__main__':
    main()
