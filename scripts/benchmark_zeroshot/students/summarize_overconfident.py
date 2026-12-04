"""
Degraded-teacher students (rep 0, new regime p0+mmd10+mid; one of the 3 teachers replaced): how much each OT ensembling rule leans on the
bad teacher and what it costs.
  modes   shuf     teacher trained on shuffled pairs (collapsed, unconfident)            -> eclaredeg_*
          ctswap   every coarse class paired with ATAC of another class (wrong, structured) -> eclarectswap_*
          ctswap2  the two most abundant classes exchanged (mostly right, confidently wrong on the big types) -> eclarectswap2_*
  rules   argmax (current code: most confident teacher per batch), otsoft (manuscript Eq.: softmax of the OT confidences),
          consensus (one OT plan on the raw mean of the teacher cosines), consensus + LOSO weights (also the KD mixture weights)
References per (target, degraded source): the clean 3-teacher student with the same rule (d_*_vs_clean) and the 2-teacher student without
the degraded teacher (d_pair_vs_drop: what removing the teacher would give; eclare2_*, argmax rule for argmax / otsoft, consensus rule
for the consensus rules). From training_log.csv (mean over epochs): w_bad = KD mixture weight of the degraded teacher, pick_bad = fraction of
batches whose OT target came from it (argmax), or its OT weight (otsoft).

  python summarize_overconfident.py -> $OUTPATH/student_regime/overconfident_{summary.md,long.csv}
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from summarize_ensembles import leaves, SR, P

MODES = {'shuf': 'eclaredeg', 'ctswap': 'eclarectswap', 'ctswap2': 'eclarectswap2'}
RULES = {'argmax (current code)': ('', ''), 'confidence softmax (manuscript Eq.)': ('+otsoft', ''),
         'consensus OT': ('+otfused+fraw', '+otfused+fraw'), 'consensus OT, LOSO weights': ('+otfused+fraw+wloso', '+otfused+fraw')}
MET = ['pair', 'ilisi', 'nmi', 'ari']


def log_weights(leaf, bad):
    f = os.path.join(leaf, 'training_log.csv')
    if not os.path.exists(f):
        return np.nan, np.nan
    t = pd.read_csv(f); t = t[t.epoch >= 0]
    w = t[f'w_{bad}'].mean() if f'w_{bad}' in t else np.nan
    pk = t[f'pick_{bad}'].mean() if f'pick_{bad}' in t else np.nan
    return w, pk


def main():
    rows = []
    for mode, meth in MODES.items():
        for rule, (cfg, cfg2) in RULES.items():
            x = leaves(os.path.join(SR, f'{meth}_{P}{cfg}'))
            if not len(x):
                continue
            x = x[x.rep == 0]
            clean = leaves(os.path.join(SR, f'eclare_{P}{cfg}')); clean = clean[clean.rep == 0].set_index('target')
            drop = leaves(os.path.join(SR, f'eclare2_{P}{cfg2}')); drop = drop[drop.rep == 0].set_index(['target', 'source'])
            for _, r in x.iterrows():
                bad = r.source.replace('deg_', '')
                others = [s for s in ['DLPFC_Anderson', 'Midbrain_Adams', 'DLPFC_Ma', 'PFC_Zhu'] if s not in (r.target, bad)]
                key = (r.target, '+'.join(others))
                d = dict(mode=mode, rule=rule, target=r.target, bad=bad, **{m: r[m] for m in MET})
                for m in MET:
                    d[f'{m}_clean'] = clean.loc[r.target, m] if r.target in clean.index else np.nan
                    d[f'{m}_drop'] = drop.loc[key, m] if key in drop.index else np.nan
                d['w_bad'], d['pick_bad'] = log_weights(os.path.join(SR, f'{meth}_{P}{cfg}', r.target, r.source, '0'), bad)
                if rule.startswith('consensus'):
                    d['pick_bad'] = np.nan  # one plan on the averaged cosines: no per-teacher pick
                rows.append(d)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(SR, 'overconfident_long.csv'), index=False)
    out = []
    for (mode, rule), g in df.groupby(['mode', 'rule'], sort=False):
        o = dict(mode=mode, rule=rule, n=len(g), **g[MET].mean().round(3).to_dict())
        for m in MET:
            o[f'd_{m}_vs_clean'] = (g[m] - g[f'{m}_clean']).mean()
        o['d_pair_vs_drop'] = (g.pair - g.pair_drop).mean()
        o['worse_than_drop_pair'] = f"{int(((g.pair - g.pair_drop) < -0.005).sum())}/{int(g.pair_drop.notna().sum())}"
        o['w_bad'] = g.w_bad.mean(); o['pick_bad'] = g.pick_bad.mean()
        out.append(o)
    t = pd.DataFrame(out)
    md = ['# Degraded-teacher students (rep 0, new regime; one of 3 teachers replaced)', '',
          'd_*_vs_clean = vs the clean 3-teacher student with the same rule (same target); d_pair_vs_drop = vs the 2-teacher student '
          'without the degraded teacher; worse_than_drop_pair = cells more than 0.005 below it; w_bad = KD mixture weight of the degraded '
          'teacher; pick_bad = fraction of batches whose OT target it set (argmax) or its OT weight (softmax). Means over the 12 '
          '(target, degraded source) cells.', '', t.to_markdown(index=False, floatfmt='.3f'), '']
    open(os.path.join(SR, 'overconfident_summary.md'), 'w').write('\n'.join(md))
    pd.set_option('display.width', 250)
    print(t.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
