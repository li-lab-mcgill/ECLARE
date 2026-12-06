"""Table S4 (A): seed-to-seed and choice-of-source variability of CLIP, KD-CLIP and ECLARE students (uniform and LOSO teacher weights),
from the student_regime leaves (summarize_ensembles.leaves). Prints the table."""
import os, sys
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D); sys.path.insert(0, os.path.dirname(D))
import numpy as np, pandas as pd
from summarize_ensembles import leaves, SR, OUTPATH, ID, P
C = '+otfused+fraw'
def summarize(d, arm):
    rows = []
    for m in ['pair', 'ilisi']:
        per = []
        for t, g in d.groupby('target'):
            sm = g.groupby('source')[m].agg(['mean', 'std'])
            per.append({'mean': g[m].mean(), 'cv_seed': 100 * (sm['std'] / sm['mean']).mean(),
                        'cv_choice': 100 * sm['mean'].std() / sm['mean'].mean() if len(sm) > 1 else np.nan,
                        'bw': sm['mean'].max() - sm['mean'].min() if len(sm) > 1 else np.nan})
        r = pd.DataFrame(per).mean()
        rows.append({'arm': arm, 'metric': m, **r.round(4).to_dict()})
    return rows
out = []
kd = leaves(os.path.join(SR, f'kdclip_{P}')); clip = leaves(os.path.join(OUTPATH, f'clip_teacher_nat{ID}'))
out += summarize(clip, 'CLIP') + summarize(kd, 'KD-CLIP')
for W in ['', '+wloso']:
    for name, pre in [('two', 'eclare2_'), ('seeds', 'eclareseed_'), ('three', 'eclare_')]:
        out += summarize(leaves(os.path.join(SR, f'{pre}{P}{C}{W}')), f'ECLARE {name} {W or "uniform"}')
print(pd.DataFrame(out).to_string())
