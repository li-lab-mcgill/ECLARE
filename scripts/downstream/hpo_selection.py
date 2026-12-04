"""
R1.9 / R3.4: hyperparameter selection without the target labels and without MDD.

The published values (Table 1: lambda 0.1, dropout 0.3, 256 units, 2 student layers) were selected on projected MDD nuclei with
compound = 0.5 iLISI + 0.25 ARI + 0.25 NMI (labels). Here each Table-1 hyperparameter is varied one at a time around the published
values for ECLARE students on the four paired brain datasets, each used in turn as the target with its pairing hidden (teachers =
the 3 other brain datasets; regime_sweep.py --methods eclare). Scored as published (dropout on at inference) and in eval mode.

Criteria
  label-free (source-domain): pair = 1 - FOSCTTM (uses the hidden pairing of the paired dataset, not labels), iLISI (no labels),
                              lf_compound = 0.5 iLISI + 0.5 pair
  label-based (as published): compound = 0.5 iLISI + 0.25 ARI + 0.25 NMI
Outputs per hyperparameter: value selected by each criterion (mean over targets), leave-one-target-out selection (select on 3
targets, evaluate the label compound on the 4th, regret vs the best value there), rank of the published value, and agreement of
criteria (Kendall tau across values, per target).

  python hpo_selection.py  -> $OUTPATH/downstream/hpo_selection/{grid.csv, selection.csv, loto.csv, agreement.csv}
"""
import os
import itertools
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
GRID = {
    'distil_lambda': {'lam0': 0, 'base': 0.1, 'lam0.25': 0.25, 'lam0.5': 0.5, 'lam0.75': 0.75, 'lam0.9': 0.9, 'lam1': 1},
    'dropout_p': {'p0': 0.0, 'p0.1': 0.1, 'base': 0.3, 'p0.5': 0.5, 'p0.7': 0.7, 'p0.9': 0.9},
    'num_units': {'u128': 128, 'base': 256, 'u512': 512},
    'student_num_layers': {'l1': 1, 'base': 2, 'l3': 3},
}
PUBLISHED = {'distil_lambda': 0.1, 'dropout_p': 0.3, 'num_units': 256, 'student_num_layers': 2}
CRITERIA = ['pair', 'ilisi', 'lf_compound', 'compound', 'nmi', 'ari']


def load(method='eclare'):
    m = pd.read_csv(os.path.join(OUTPATH, 'student_regime', 'metrics_long.csv'))
    rows = []
    for hp, vals in GRID.items():
        for cfg, v in vals.items():
            for mode, suffix in [('dropout_on', '__drop'), ('eval', '')]:
                name = f'{method}_{cfg}{suffix}'
                x = m[m['config'] == name]  # the sweep scores each model twice: '<cfg>' dropout off, '<cfg>__drop' dropout on
                for _, r in x.iterrows():
                    rows.append(dict(hp=hp, value=v, config=cfg, mode=mode, target=r['target'], rep=r['rep'],
                                     pair=r['pair'], ilisi=r['ilisi'], nmi=r['nmi'], ari=r['ari']))
    g = pd.DataFrame(rows)
    ## degenerate embeddings: RNA and ATAC in disjoint latent units (all cross-modal cosines 0, e.g. dropout 0.9) give tied
    ## distances, which the strict-inequality FOSCTTM of eval_utils.foscttm_moscot scores as perfect pairing; their tie-aware
    ## 1-FOSCTTM is 0.5 (chance)
    degenerate = (g['pair'] > 0.98) & (g['ilisi'] < 0.01)
    g.loc[degenerate, 'pair'] = 0.5
    g['compound'] = 0.5 * g['ilisi'] + 0.25 * g['ari'] + 0.25 * g['nmi']
    g['lf_compound'] = 0.5 * g['ilisi'] + 0.5 * g['pair']
    return g


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--method', default='eclare', choices=['eclare', 'kdclip']); a = ap.parse_args()
    out = os.path.join(OUTPATH, 'downstream', 'hpo_selection', a.method); os.makedirs(out, exist_ok=True)
    g = load(a.method)
    g.to_csv(os.path.join(out, 'grid.csv'), index=False)
    per_t = g.groupby(['mode', 'hp', 'value', 'target'])[CRITERIA].mean().reset_index()
    n_t = per_t['target'].nunique()
    per_t = per_t[per_t.groupby(['mode', 'hp', 'value'])['target'].transform('nunique') == n_t]  # values scored on every target
    per_t = per_t[per_t.groupby(['mode', 'hp'])['value'].transform('nunique') > 1]  # hyperparameters with at least 2 values present
    sel, loto, agree = [], [], []
    for (mode, hp), x in per_t.groupby(['mode', 'hp']):
        mean = x.groupby('value')[CRITERIA].mean()
        targets = sorted(x['target'].unique())
        for c in CRITERIA:
            ranks = mean[c].rank(ascending=False)
            sel.append(dict(mode=mode, hp=hp, criterion=c, selected=mean[c].idxmax(), published=PUBLISHED[hp],
                            published_rank=float(ranks[PUBLISHED[hp]]) if PUBLISHED[hp] in ranks.index else np.nan, n_values=len(mean),
                            best=float(mean[c].max()), at_published=float(mean[c].get(PUBLISHED[hp], np.nan)), n_targets=len(targets)))
        for held in targets:
            train = x[x['target'] != held].groupby('value')[CRITERIA].mean(); test = x[x['target'] == held].set_index('value')
            for c in ['pair', 'ilisi', 'lf_compound', 'compound']:
                v = train[c].idxmax()
                loto.append(dict(mode=mode, hp=hp, criterion=c, held_out=held, selected=v,
                                 heldout_compound=float(test.loc[v, 'compound']), heldout_best_compound=float(test['compound'].max()),
                                 regret=float(test['compound'].max() - test.loc[v, 'compound']),
                                 heldout_pair=float(test.loc[v, 'pair']), heldout_best_pair=float(test['pair'].max())))
        for t in targets:
            xt = x[x['target'] == t].set_index('value')
            for c1, c2 in itertools.combinations(['pair', 'ilisi', 'lf_compound', 'compound'], 2):
                if len(xt) > 2:
                    agree.append(dict(mode=mode, hp=hp, target=t, c1=c1, c2=c2, kendall_tau=kendalltau(xt[c1], xt[c2])[0]))
    for name, df in [('selection', sel), ('loto', loto), ('agreement', agree)]:
        pd.DataFrame(df).to_csv(os.path.join(out, f'{name}.csv'), index=False)
    s = pd.DataFrame(sel)
    print(s[s['criterion'].isin(['pair', 'ilisi', 'lf_compound', 'compound'])].pivot_table(index=['mode', 'hp'], columns='criterion',
          values='selected', aggfunc='first').to_string())
    l = pd.DataFrame(loto)
    print(l.groupby(['mode', 'hp', 'criterion'])[['regret']].mean().round(4).unstack('criterion').to_string())
    print(per_t[per_t['mode'] == 'dropout_on'].groupby(['hp', 'value'])[CRITERIA].mean().round(3).to_string())


if __name__ == '__main__':
    main()
