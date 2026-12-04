"""
Summary of the student training-regime sweep (regime_sweep.py): per configuration, the mean over targets of per-target means (over
sources and replicates present) of the native metrics with dropout OFF at inference (primary) and ON (same models), plus the final-
epoch geometry of the evaluation nuclei from training_log.csv. Reference rows (same target/source/replicate leaves): the CLIP teachers
(zero-shot), and the published-regime students of the native benchmark, scored with dropout on (as published) and off.
  python summarize_regime.py [--root DIR]  -> <root>/summary.md, <root>/metrics_long.csv
"""
import os
import glob
import json
from argparse import ArgumentParser

import numpy as np
import pandas as pd

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
ID = '08111004'
METRICS = ['pair', 'ilisi', 'nmi', 'ari', 'asw']


def read_leaves(pattern, name):
    rows = []
    for f in glob.glob(pattern):
        parts = f.split(os.sep)
        t, s, r = parts[-4], parts[-3], int(parts[-2])
        d = json.load(open(f))['target']
        rows.append({'config': name, 'target': t, 'source': s, 'rep': r, 'pair': 1 - d['foscttm_score'], 'ilisi': d['ilisis'],
                     'nmi': d['nmi'], 'ari': d['ari'], 'asw': d['clisis']})
    return rows


def geometry(leaf_glob, name):
    rows = []
    for f in glob.glob(leaf_glob):
        g = pd.read_csv(f)
        if 'mix30' not in g:
            continue
        last = g.iloc[-1]
        parts = f.split(os.sep)
        rows.append({'config': name, 'target': parts[-4], 'source': parts[-3], 'rep': int(parts[-2]), 'mix30': last['mix30'],
                     'nbr30': 0.5 * (last['nbr30_rna'] + last['nbr30_atac']), 'matched': last.get('matched', np.nan),
                     'T_end': last.get('T_student', np.nan)})
    return rows


def agg(df, cols):
    per_target = df.groupby(['config', 'target'])[cols].mean()
    n = df.groupby('config').size().rename('n')
    return per_target.groupby('config').mean().join(n)


def main():
    p = ArgumentParser(); p.add_argument('--root', default=os.path.join(OUTPATH, 'student_regime')); a = p.parse_args()
    rows = []
    for d in sorted(glob.glob(os.path.join(a.root, '*_*'))):
        if os.path.isdir(d):
            rows += read_leaves(os.path.join(d, '*', '*', '*', 'metrics_summary.json'), os.path.basename(d))
    df = pd.DataFrame(rows)
    if df.empty:
        print('no scored leaves yet'); return
    keys = set(map(tuple, df[['target', 'source', 'rep']].values))
    ref = []
    for name, m in [('ref: CLIP teacher (zero-shot)', 'clip_teacher'), ('ref: KD-CLIP published regime, dropout ON', 'kdclip'),
                    ('ref: KD-CLIP published regime, dropout off', 'kdclip_nodropout'), ('ref: ECLARE published regime, dropout ON', 'eclare'),
                    ('ref: ECLARE published regime, dropout off', 'eclare_nodropout')]:
        r = pd.DataFrame(read_leaves(os.path.join(OUTPATH, f'{m}_nat{ID}', '*', '*', '*', 'metrics_summary.json'), name))
        if not r.empty:
            ref.append(r[[k in keys for k in map(tuple, r[['target', 'source', 'rep']].values)]])
    allm = pd.concat([df] + ref, ignore_index=True)
    allm.to_csv(os.path.join(a.root, 'metrics_long.csv'), index=False)
    geo = pd.DataFrame(sum([geometry(os.path.join(d, '*', '*', '*', 'training_log.csv'), os.path.basename(d))
                            for d in glob.glob(os.path.join(a.root, '*_*')) if not d.endswith('__drop')], []))

    off = agg(allm[~allm.config.str.endswith('__drop')], METRICS)
    on = agg(allm[allm.config.str.endswith('__drop')].assign(config=lambda x: x.config.str.replace('__drop', '', regex=False)), ['ilisi', 'nmi', 'ari', 'pair'])
    on.columns = [f'{c} (drop on)' for c in on.columns]
    tab = off.join(on.drop(columns='n (drop on)'), how='left')
    if not geo.empty:
        tab = tab.join(agg(geo, ['mix30', 'nbr30', 'matched', 'T_end']).drop(columns='n'), how='left')
    tab = tab.reset_index()
    tab['_ref'] = tab.config.str.startswith('ref:')
    tab = tab.sort_values(['_ref', 'ilisi'], ascending=[True, False]).drop(columns='_ref')
    with open(os.path.join(a.root, 'summary.md'), 'w') as f:
        f.write('# Student training-regime sweep\n\nDropout OFF at inference unless marked; mean over targets of per-target means. '
                'Geometry (final epoch, dropout off): mix30 = share of 30 nearest neighbours from the other modality; nbr30 = cosine to '
                'the 30th same-modality neighbour; matched = cosine of true pairs.\n\n')
        f.write(tab.to_markdown(index=False, floatfmt='.3f'))
        f.write('\n')
    print(tab.to_string(index=False, float_format=lambda x: f'{x:.3f}'))


if __name__ == '__main__':
    main()
