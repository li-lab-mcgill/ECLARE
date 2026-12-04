"""
Latent-collapse fixes on the paired targets (native protocol, rep 0, eval-mode inference unless __drop): benchmark metrics plus tie-aware
pairing and collapse, against the current new regime (p0+mmd10+mid), the clean-MMD regime and the published regime (base; __drop = dropout
on at inference, as published).
  python summarize_collapse_fixes.py -> $OUTPATH/student_regime/collapse/fixes_summary.md, fixes_long.csv
"""
import os
import json
import glob
import numpy as np
import pandas as pd

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
SR = os.path.join(OUTPATH, 'student_regime')
D = os.path.join(SR, 'collapse')
KD = ['base__drop', 'base', 'p0', 'p0+mmd10+mid', 'clean+mmd10+mid', 'p0+lin', 'p0+mmd10+mid+lin', 'p0.1+clean+mmd10+mid',
      'p0.1+clean+mmd10+mid+lin', 'clean+mmd10+mid+lin', 'p0+mmd30+mid+lin', 'p0+mmd10+xwide+lin', 'p0+mmd30+xwide+lin', 'p0+mmd100+xwide+lin']
EC = ['base__drop', 'base', 'p0+mmd10+mid', 'p0+mmd10+mid+otfused+fraw', 'p0+mmd10+mid+otfused+fraw+wloso', 'p0+mmd10+mid+otfused+fraw+lin',
      'p0+mmd10+mid+otfused+fraw+wloso+lin', 'p0.1+clean+mmd10+mid+otfused+fraw', 'p0.1+clean+mmd10+mid+otfused+fraw+lin']


def leaves(method, cfg):
    rows = []
    for f in glob.glob(os.path.join(SR, f'{method}_{cfg}', '*', '*', '0', 'metrics_summary.json')):
        t, s = f.split(os.sep)[-4:-2]
        if t == 'MDD':
            continue
        m = json.load(open(f))['target']
        rows.append(dict(method=method, config=cfg, target=t, source=s, pair=1 - m['foscttm_score'], ilisi=m['ilisis'], nmi=m['nmi'], ari=m['ari'],
                         path=os.path.relpath(os.path.join(os.path.dirname(f), 'latents_target_eval.npz'), OUTPATH)))
    return rows


def main():
    ties = pd.read_csv(os.path.join(D, 'ties_long.csv'))
    ties = ties.drop_duplicates('path', keep='last').set_index('path')
    rows = [r for c in KD for r in leaves('kdclip', c)] + [r for c in EC for r in leaves('eclare', c)]
    df = pd.DataFrame(rows)
    df['pair_tie'] = df.path.map(ties.foscttm_tieaware)
    df['active'] = df.path.map((ties.rna_med_active + ties.atac_med_active) / 2)
    df['le3'] = df.path.map((ties.rna_frac_le3 + ties.atac_frac_le3) / 2)
    df['dup'] = df.path.map((ties.rna_frac_dup + ties.atac_frac_dup) / 2)
    df.to_csv(os.path.join(D, 'fixes_long.csv'), index=False)
    md = ['# Latent-collapse fixes on the paired targets (rep 0)', '',
          'pair = 1-FOSCTTM as published, pair_tie = tie-aware; active = median active latent units (of 256); le3 = nuclei with <= 3 active '
          'units; dup = nuclei on a shared identical point. KD-CLIP: 12 source-target pairs; ECLARE: 4 targets (3 teachers each). '
          'Configs: base = published regime (dropout 0.3; __drop = dropout on at inference); p0 = no dropout; mmd10+mid = modality MMD; '
          'clean = MMD on a dropout-free pass; lin = linear final encoder layer; otfused+fraw = consensus OT; wloso = LOSO weights.', '']
    for method, cfgs in [('kdclip', KD), ('eclare', EC)]:
        g = df[df.method == method].groupby('config')[['pair', 'pair_tie', 'ilisi', 'nmi', 'ari', 'active', 'le3', 'dup']].mean().reindex(cfgs)
        g['n'] = df[df.method == method].groupby('config').size().reindex(cfgs)
        ref = 'p0+mmd10+mid' if method == 'kdclip' else 'p0+mmd10+mid+otfused+fraw'
        b = df[(df.method == method) & (df.config == ref)].set_index(['target', 'source'])
        for c in cfgs:
            x = df[(df.method == method) & (df.config == c)].set_index(['target', 'source'])
            j = x.join(b, rsuffix='_ref', how='inner')
            g.loc[c, 'wins_pair_tie'] = f"{int((j.pair_tie > j.pair_tie_ref).sum())}/{len(j)}" if len(j) else ''
        md += [f'## {method} (reference for wins: {ref})', '', g.reset_index().to_markdown(index=False, floatfmt='.3f'), '']
    open(os.path.join(D, 'fixes_summary.md'), 'w').write('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
