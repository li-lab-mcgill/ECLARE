"""
Fig. 2 model choice : updated KD-CLIP / ECLARE students scored with dropout OFF at inference (eval mode), two
training families x OT ensembling rules, on the native-protocol grid (run_cleanpass.sh):
  no dropout   P0 = p0+mmd10+mid       dropout 0, modality MMD 10 (RBF bandwidths 0.02-0.35)
  clean pass   P2 = clean+mmd10+mid    dropout 0.3 in training, modality MMD 10 on a dropout-free forward pass (as the Fig. 4 KL student)
  rules        argmax OT (current code), consensus OT (raw mean of the teacher cosines), LOSO consensus OT (+ LOSO weights in the KD mixture)
1-FOSCTTM in its original formulation (ties counted as matches), as reported in the manuscript.
Tables: paired targets (4 targets x 3 replicates), MDD (3 replicates), number of teachers (teacher weighting), lambda (loss ablation / label-free selection), scaling (MDD;
scalability), latent health (active units, nuclei on shared points; rescore_ties.collapse_stats).
  python summarize_fig2_candidates.py -> $OUTPATH/student_regime/fig2_candidates.md, fig2_candidates_long.csv
"""
import os
import sys
import glob
import json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from rescore_ties import collapse_stats

OUTPATH = os.environ['OUTPATH']
SR = os.path.join(OUTPATH, 'student_regime')
FAM = {'no dropout': 'p0+mmd10+mid', 'clean pass': 'clean+mmd10+mid'}
RULES = {'argmax OT': '', 'consensus OT': '+otfused+fraw', 'LOSO consensus OT': '+otfused+fraw+wloso'}
M = ['pair', 'ilisi', 'nmi', 'ari', 'asw']
MU = ['ilisi', 'nmi', 'ari', 'asw']  # unpaired (MDD): no pairing metric
LAMBDAS = ['0', '0.1', '0.25', '0.5', '1']


def load(dirname, health=False):
    """one row per leaf of SR/<dirname>/<target>/<source>/<rep> (metrics, runtime, optionally latent health)"""
    rows = []
    for f in sorted(glob.glob(os.path.join(SR, dirname, '*', '*', '*', 'metrics_summary.json'))):
        leaf = os.path.dirname(f); parts = leaf.split(os.sep)
        d = json.load(open(f))['target']
        r = {'dir': dirname, 'target': parts[-3], 'source': parts[-2], 'rep': int(parts[-1]), 'pair': 1 - d['foscttm_score'],
             'ilisi': d['ilisis'], 'nmi': d['nmi'], 'ari': d['ari'], 'asw': d['clisis']}
        rt = os.path.join(leaf, 'runtime.json')
        if os.path.exists(rt):
            t = json.load(open(rt)); ph = t.get('phases_seconds', {})
            r.update(total_min=t['total_seconds'] / 60, load_min=ph.get('load', np.nan) / 60, train_min=ph.get('train', np.nan) / 60,
                     embed_s=ph.get('embed', np.nan), gpu_gb=t.get('peak_gpu_gb_torch', np.nan), rss_gb=t.get('peak_rss_gb_self', np.nan))
        info = os.path.join(leaf, 'info.json')
        if os.path.exists(info):
            nt = json.load(open(info)).get('n_train', {})
            r['n_train'] = nt.get('rna', np.nan)
        if health:
            z = np.load(os.path.join(leaf, 'latents_target_eval.npz'), allow_pickle=True)
            for m in ['rna', 'atac']:
                r.update(collapse_stats(z[m], m))
        rows.append(r)
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=['dir', 'target', 'source', 'rep'] + M)


def per_target(df, cols):
    """mean over targets of per-target means (over replicates and sources)"""
    return df.groupby('target')[cols].mean().mean()


def md_table(rows, floatfmt='.3f'):
    return pd.DataFrame(rows).to_markdown(index=False, floatfmt=floatfmt) if rows else '_no results yet_'


def main():
    md = ['# Fig. 2 model candidates: no-dropout vs clean-pass family (dropout off at inference)', '',
          'Native protocol (pairing hidden), harness teachers (3 other human brain datasets for paired targets, 4 for MDD), shared evaluator; '
          '1-FOSCTTM original formulation. Means over targets of per-target means; d = paired difference vs the no-dropout LOSO consensus '
          'student on the same (target, replicate). Health: median active latent units, % nuclei with <= 3 active units, % nuclei on a '
          'point shared with another nucleus (mean of RNA and ATAC).', '']
    long = []
    ## ---- paired targets and MDD
    ref = {}
    for scope, cols in [('paired', M), ('MDD', MU)]:
        rows = []
        base = None
        for fam, F in FAM.items():
            for rule, R in RULES.items():
                df = load(f'eclare_{F}{R}', health=(scope == 'paired'))
                df = df[df.target == 'MDD'] if scope == 'MDD' else df[df.target != 'MDD']
                if not len(df):
                    continue
                long.append(df.assign(model='ECLARE', family=fam, rule=rule))
                row = {'model': 'ECLARE', 'family': fam, 'rule': rule, 'n': len(df), **per_target(df, cols).to_dict()}
                if scope == 'paired':
                    row.update(active=df[['rna_med_active', 'atac_med_active']].mean(axis=1).median(),
                               le3_pct=100 * df[['rna_frac_le3', 'atac_frac_le3']].mean(axis=1).mean(),
                               shared_pct=100 * df[['rna_frac_dup', 'atac_frac_dup']].mean(axis=1).mean())
                pt = df.groupby(['target', 'rep'])[cols].mean()
                if fam == 'no dropout' and rule == 'LOSO consensus OT':
                    base = pt
                if base is not None and not (fam == 'no dropout' and rule == 'LOSO consensus OT'):
                    common = pt.index.intersection(base.index)
                    if len(common):
                        dd = pt.loc[common] - base.loc[common]
                        for c in (['pair', 'ilisi'] if scope == 'paired' else ['ilisi', 'nmi']):
                            row[f'd_{c}'] = dd[c].mean()
                        if scope == 'paired':
                            row['wins_pair'] = f'{int((dd.pair > 0).sum())}/{len(common)}'
                rows.append(row)
            df = load(f'kdclip_{F}', health=(scope == 'paired'))
            df = df[df.target == 'MDD'] if scope == 'MDD' else df[df.target != 'MDD']
            if len(df):
                long.append(df.assign(model='KD-CLIP', family=fam, rule='single teacher'))
                row = {'model': 'KD-CLIP (mean over sources)', 'family': fam, 'rule': '-', 'n': len(df), **per_target(df, cols).to_dict()}
                if scope == 'paired':
                    row.update(active=df[['rna_med_active', 'atac_med_active']].mean(axis=1).median(),
                               le3_pct=100 * df[['rna_frac_le3', 'atac_frac_le3']].mean(axis=1).mean(),
                               shared_pct=100 * df[['rna_frac_dup', 'atac_frac_dup']].mean(axis=1).mean())
                rows.append(row)
                if scope == 'MDD':  # best single source per metric (hindsight) and per-source means
                    ps = df.groupby('source')[cols].mean()
                    rows.append({'model': 'KD-CLIP, best source per metric', 'family': fam, 'rule': '-', 'n': len(df), **ps.max().to_dict()})
        ref[scope] = rows
        md += [f'## {"Paired targets (4 targets x 3 replicates)" if scope == "paired" else "MDD (3 replicates; no pairing metric)"}', '',
               md_table(rows), '']
    ## ---- number of teachers (teacher weighting): k = 1 (KD-CLIP mean), 2 (all 2-teacher subsets), 3; consensus OT
    rows = []
    for fam, F in FAM.items():
        r = {'family': fam}
        for k, d in [(1, f'kdclip_{F}'), (2, f'eclare2_{F}+otfused+fraw'), (3, f'eclare_{F}+otfused+fraw')]:
            df = load(d); df = df[df.target != 'MDD']
            if len(df):
                for c in ['pair', 'ilisi', 'nmi', 'ari']:
                    r[f'k{k}_{c}'] = per_target(df, [c])[c]
                r[f'k{k}_n'] = len(df)
        rows.append(r)
    md += ['## Number of teachers (teacher weighting; consensus OT; paired targets, reps 0-2)', '', md_table(rows), '']
    ## ---- lambda (loss ablation / label-free selection): ECLARE LOSO consensus (reps 0-2), KD-CLIP (rep 0)
    rows = []
    for fam, F in FAM.items():
        for model, stem, reps in [('ECLARE (LOSO consensus OT)', f'eclare_{F}+otfused+fraw+wloso', [0, 1, 2]), ('KD-CLIP', f'kdclip_{F}', [0])]:
            for lam in LAMBDAS:
                df = load(stem if lam == '0.1' else f'{stem}+lam{lam}')
                df = df[(df.target != 'MDD') & df.rep.isin(reps)]
                if len(df):
                    long.append(df.assign(model=model, family=fam, rule=f'lambda {lam}'))
                    df = df.assign(lf=0.5 * (df.ilisi + df.pair))
                    rows.append({'model': model, 'family': fam, 'lambda': lam, 'n': len(df), **per_target(df, M + ['lf']).to_dict()})
    md += ['## Lambda (loss ablation / label-free selection): loss = lambda KD + (1 - lambda) OT-CLIP; lambda 0 = OT-CLIP only, 1 = KD only; lf = 0.5 iLISI + '
           '0.5 1-FOSCTTM (label-free)', '', md_table(rows), '']
    ## ---- scaling (MDD, LOSO consensus OT, rep 0): chosen Fig. 2 model (no dropout; user 2026-11-17) and the clean-pass family
    for famname, F in [('no dropout (Fig. 2 model)', 'p0+mmd10+mid'), ('clean pass', 'clean+mmd10+mid')]:
        rows = []
        S = F + '+otfused+fraw+wloso'
        for n, d in [(2500, f'eclare_{S}+n2500'), (5000, f'eclare_{S}+n5000'), (10000, f'eclare_{S}+n10000'), (20000, f'eclare_{S}+n20000'),
                     ('all', f'eclare_{S}')]:
            df = load(d); df = df[(df.target == 'MDD') & (df.rep == 0)]
            if len(df):
                rows.append({'teachers': 4, 'max nuclei / modality': n, **df.iloc[0][['n_train', 'load_min', 'train_min', 'embed_s', 'total_min',
                                                                                      'gpu_gb', 'rss_gb', 'ilisi', 'nmi', 'ari']].to_dict()})
        df = load(f'eclarescale_{S}'); df = df[(df.target == 'MDD') & (df.rep == 0)]
        for _, r in df.sort_values('source').iterrows():
            rows.append({'teachers': int(r.source[1:]), 'max nuclei / modality': 'all', **r[['n_train', 'load_min', 'train_min', 'embed_s',
                                                                                            'total_min', 'gpu_gb', 'rss_gb', 'ilisi', 'nmi', 'ari']].to_dict()})
        md += [f'## Scaling, {famname} (MDD target, LOSO consensus OT, replicate 0; 10 epochs; one RTX 2080 Ti per job, shared node)', '',
               'n_train = training nuclei per modality after the 5% held-out split; train_min = 10 epochs; embed_s = embedding of the 5000 + '
               '5000 evaluation nuclei; gpu_gb = peak torch GPU memory; rss_gb = peak host memory (data loading).', '', md_table(rows, '.2f'), '']
    pd.concat(long).to_csv(os.path.join(SR, 'fig2_candidates_long.csv'), index=False) if long else None
    open(os.path.join(SR, 'fig2_candidates.md'), 'w').write('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
