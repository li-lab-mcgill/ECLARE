"""
Summary of the teacher-ensemble student experiments (SCENA-style ensembling of the teachers; teacher ensembling / composition mismatch,
G; teacher multiplicity / teacher data quality / teacher weighting). Reads the scored leaves of regime_sweep.py ($OUTPATH/student_regime/<method>_<config>/<target>/<source>/<rep>/
metrics_summary.json) and the native-benchmark references; paired targets, native protocol (pairing hidden), shared evaluator.
Metrics: pair = 1-FOSCTTM, iLISI, NMI, ARI, ASW (cell type), lf = 0.5 iLISI + 0.5 pair (label-free compound of the model selection selection).
New regime = p0+mmd10+mid (dropout off at inference, MMD overlap term); published regime = dropout 0.3, no MMD, scored with dropout on
(as the published validation; the __drop leaves).
  python summarize_ensembles.py   -> $OUTPATH/student_regime/ensembles_summary.md
"""
import os
import sys
import glob
import json

import numpy as np
import pandas as pd

OUTPATH = os.environ['OUTPATH']
SR = os.path.join(OUTPATH, 'student_regime')
ID = '08111004'
P = 'p0+mmd10+mid'
M = ['pair', 'ilisi', 'nmi', 'ari', 'asw', 'lf']


def leaves(dirname, name=None):
    rows = []
    for f in glob.glob(os.path.join(dirname, '*', '*', '*', 'metrics_summary.json')):
        parts = f.split(os.sep)
        d = json.load(open(f))['target']
        rows.append({'config': name or os.path.basename(dirname), 'target': parts[-4], 'source': parts[-3], 'rep': int(parts[-2]),
                     'pair': 1 - d['foscttm_score'], 'ilisi': d['ilisis'], 'nmi': d['nmi'], 'ari': d['ari'], 'asw': d['clisis']})
    df = pd.DataFrame(rows, columns=['config', 'target', 'source', 'rep', 'pair', 'ilisi', 'nmi', 'ari', 'asw'])
    df['lf'] = 0.5 * (df.ilisi + df.pair)
    return df[df.target != 'MDD']


def table(df, base, label):
    """mean over targets of per-target means, plus paired differences vs the base config on matching (target, rep)"""
    out = []
    b = df[df.config == base].groupby(['target', 'rep'])[M].mean()
    for c, g in df.groupby('config', sort=False):
        pt = g.groupby(['target', 'rep'])[M].mean()
        row = {'config': c, 'n': len(g), **pt.groupby('target').mean().mean().to_dict()}
        common = pt.index.intersection(b.index)
        if len(common) and c != base:
            d = (pt.loc[common] - b.loc[common])
            row.update({'d_pair': d.pair.mean(), 'd_ilisi': d.ilisi.mean(), 'd_nmi': d.nmi.mean(), 'd_lf': d.lf.mean(),
                        'wins_pair': f'{int((d.pair > 0).sum())}/{len(common)}'})
        out.append(row)
    t = pd.DataFrame(out)
    return f'### {label}\n\n' + t.to_markdown(index=False, floatfmt='.3f') + '\n\n'


def main():
    md = ['# Teacher-ensemble experiments (paired targets, native protocol)', '',
          'Mean over targets of per-target means (sources / subsets and replicates pooled within target). d_* = mean paired difference '
          'vs the first row on matching (target, replicate); wins = (target, replicate) cells where pairing improves. lf = 0.5 iLISI + 0.5 '
          '(1-FOSCTTM).', '']
    ## 1. ensembling rules, new regime
    names = [('current code (argmax OT, confidence KD)', f'eclare_{P}'), ('published code (last-teacher OT)', f'eclare_{P}+otpub'),
             ('paper Eq. (softmax-weighted OT)', f'eclare_{P}+otsoft'), ('consensus OT (z-mean)', f'eclare_{P}+otfused'),
             ('consensus OT (raw mean)', f'eclare_{P}+otfused+fraw'),
             ('consensus OT (raw mean), LOSO weights (OT and KD)', f'eclare_{P}+otfused+fraw+wloso'),
             ('log-linear KD', f'eclare_{P}+kdfused'),
             ('consensus OT + log-linear KD', f'eclare_{P}+otfused+kdfused'),
             ('consensus OT (raw mean) + log-linear KD', f'eclare_{P}+otfused+kdfused+fraw'),
             ('consensus OT + log-linear KD, LOSO weights', f'eclare_{P}+otfused+kdfused+wloso'),
             ('softmax OT + mixture KD, LOSO weights', f'eclare_{P}+otsoft+wloso'),
             ('consensus OT + log-linear KD, triad weights', f'eclare_{P}+otfused+kdfused+wtriad'),
             ('consensus OT + log-linear KD, oracle weights (not admissible)', f'eclare_{P}+otfused+kdfused+worc')]
    df = pd.concat([leaves(os.path.join(SR, d), n) for n, d in names if os.path.isdir(os.path.join(SR, d))], ignore_index=True)
    kd = leaves(os.path.join(SR, f'kdclip_{P}'), 'KD-CLIP (1 teacher)')
    if len(kd):
        g = kd.groupby(['target', 'rep'])
        for lab, f in [('KD-CLIP, best source (oracle choice)', 'max'), ('KD-CLIP, mean over sources', 'mean'), ('KD-CLIP, worst source', 'min')]:
            x = g[M].agg(f).reset_index(); x['config'] = lab; x['source'] = '-'
            df = pd.concat([df, x], ignore_index=True)
    if len(df):
        md.append(table(df, names[0][0], 'Ensembling rules, ECLARE with 3 teachers, new regime (MMD, dropout off)'))
        ## regret vs the best single-teacher student (oracle choice of source), per (target, replicate)
        if len(kd):
            best = kd.groupby(['target', 'rep'])[['pair', 'lf']].max()
            rg = []
            for c, g in df[~df.config.str.startswith('KD-CLIP')].groupby('config', sort=False):
                pt = g.groupby(['target', 'rep'])[['pair', 'lf']].mean()
                common = pt.index.intersection(best.index)
                if len(common):
                    d = best.loc[common] - pt.loc[common]
                    rg.append({'config': c, 'regret_pair': d.pair.mean(), 'regret_pair_max': d.pair.max(), 'regret_lf': d.lf.mean(),
                               'beats_best_source': f'{int((d.pair < 0).sum())}/{len(common)}'})
            md.append('### Regret vs the best single-teacher KD-CLIP student (new regime; best source chosen with the target pairing)\n\n'
                      + pd.DataFrame(rg).to_markdown(index=False, floatfmt='.3f') + '\n\n')
        ## label-free, leave-one-target-out choice of the ensembling rule (teacher ensembling): pick the rule with the best mean lf on the other
        ## three targets (admissible rules only: no oracle weights), report its lf / pairing on the held-out target vs the best rule there
        adm = df[~df.config.str.contains('oracle') & ~df.config.str.startswith('KD-CLIP')]
        pt = adm.groupby(['config', 'target'])[['lf', 'pair']].mean().reset_index()
        full = pt.groupby('config').target.nunique(); keep = full[full == pt.target.nunique()].index
        pt = pt[pt.config.isin(keep)]
        if pt.target.nunique() >= 3 and len(keep) > 1:
            sel = []
            for t in sorted(pt.target.unique()):
                tr = pt[pt.target != t].groupby('config').lf.mean(); ch = tr.idxmax()
                te = pt[pt.target == t].set_index('config')
                sel.append({'held-out target': t, 'chosen rule': ch, 'lf held-out': te.loc[ch, 'lf'], 'best lf held-out': te.lf.max(),
                            'regret lf': te.lf.max() - te.loc[ch, 'lf'], 'pair held-out': te.loc[ch, 'pair'],
                            'current-code pair': te.loc[names[0][0], 'pair'] if names[0][0] in te.index else np.nan})
            md.append('### Label-free leave-one-target-out choice of the ensembling rule (lf = 0.5 iLISI + 0.5 pairing)\n\n'
                      + pd.DataFrame(sel).to_markdown(index=False, floatfmt='.3f') + '\n\n')
    ## 2. published regime (scored with dropout on)
    names_p = [('current code (argmax OT)', 'eclare_base__drop'), ('published code (last-teacher OT)', 'eclare_otpub__drop'),
               ('consensus OT (raw mean)', 'eclare_otfused+fraw__drop'),
               ('consensus OT + log-linear KD', 'eclare_otfused+kdfused__drop'),
               ('consensus OT + log-linear KD, LOSO weights', 'eclare_otfused+kdfused+wloso__drop'),
               ('softmax OT + mixture KD, LOSO weights', 'eclare_otsoft+wloso__drop')]
    dp = pd.concat([leaves(os.path.join(SR, d), n) for n, d in names_p if os.path.isdir(os.path.join(SR, d))], ignore_index=True)
    nat = leaves(os.path.join(OUTPATH, f'eclare_nat{ID}'), 'native benchmark ECLARE (= current code, dropout on)')
    dp = pd.concat([dp, nat], ignore_index=True)
    if len(dp):
        md.append(table(dp, dp.config.iloc[0], 'Ensembling rules, published regime (dropout 0.3, scored with dropout on)'))
    ## 3. number of teachers, subsets, seeds (new regime), for the current code and consensus OT
    for rule, suf in [('current code', ''), ('consensus OT', '+otfused+fraw')]:
        parts = []
        if len(kd):
            parts.append(kd.assign(config='1 teacher (KD-CLIP), mean over the 3 sources'))
        e2 = leaves(os.path.join(SR, f'eclare2_{P}{suf}'), '2 teachers (ECLARE), mean over the 3 subsets')
        e3 = leaves(os.path.join(SR, f'eclare_{P}{suf}'), '3 teachers (ECLARE)')
        es = leaves(os.path.join(SR, f'eclareseed_{P}{suf}'), '3 seeds of one source (ECLARE), mean over sources')
        parts += [x for x in [e2, e3, es] if len(x)]
        if len(parts) < 2:
            continue
        dn = pd.concat(parts, ignore_index=True)
        md.append(table(dn, dn.config.iloc[0], f'Number of teachers and teacher diversity (new regime; ECLARE {rule})'))
        if len(es) and len(kd):  # teacher multiplicity, same source: 3 seeds as 3 teachers vs 1 teacher
            j = es.merge(kd, on=['target', 'source', 'rep'], suffixes=('_seed', '_kd'))
            d = pd.DataFrame({m: j[f'{m}_seed'] - j[f'{m}_kd'] for m in M})
            md.append(f'teacher multiplicity, multiplicity: 3 seeds of a source vs 1 teacher of that source ({rule}; paired by target, source, replicate; '
                      f'n = {len(j)}): ' + ', '.join(f'd_{m} {d[m].mean():+.3f} ({int((d[m] > 0).sum())}/{len(d)})' for m in M) + '\n\n')
        if len(es) and len(e3):  # teacher multiplicity, diversity: 3 sources vs 3 seeds of one source (mean over sources), same rule
            j = es.groupby(['target', 'rep'])[M].mean().join(e3.groupby(['target', 'rep'])[M].mean(), lsuffix='_seed', rsuffix='_div', how='inner')
            d = pd.DataFrame({m: j[f'{m}_div'] - j[f'{m}_seed'] for m in M})
            bs = es.groupby(['target', 'rep'])[M].max().join(e3.groupby(['target', 'rep'])[M].mean(), lsuffix='_seed', rsuffix='_div', how='inner')
            db = pd.DataFrame({m: bs[f'{m}_div'] - bs[f'{m}_seed'] for m in M})
            md.append(f'teacher multiplicity, diversity: 3 sources vs 3 seeds of one source ({rule}; paired by target, replicate; n = {len(j)}): vs the '
                      'mean seed ensemble ' + ', '.join(f'd_{m} {d[m].mean():+.3f} ({int((d[m] > 0).sum())}/{len(d)})' for m in M)
                      + '; vs the best seed ensemble (per-metric oracle) ' + ', '.join(f'd_{m} {db[m].mean():+.3f}' for m in M) + '\n\n')
        if len(e2):  # best / worst subset
            g = e2.groupby(['target', 'rep'])
            for lab, fn in [('2 teachers, best subset', 'max'), ('2 teachers, worst subset', 'min')]:
                x = g[M].agg(fn).groupby('target').mean().mean()
                md.append(f'{lab} ({rule}): ' + ', '.join(f'{m} {x[m]:.3f}' for m in M) + '\n\n')
        if len(e2) and len(e3):  # label-free teacher dropping: drop the teacher with the lowest LOSO (source-domain) weight
            rows = []
            for (t, r), g in e2.groupby(['target', 'rep']):
                wf = os.path.join(SR, 'ensemble_diag', f'weights_{t}_{r}.json')
                e3r = e3[(e3.target == t) & (e3.rep == r)]
                if g.source.nunique() < 3 or not len(e3r) or not os.path.exists(wf):
                    continue
                w = json.load(open(wf))['loso']; drop = min(w, key=w.get)
                kept = g[~g.source.str.split('+').apply(lambda s: drop in s)]
                rows.append({'target': t, 'rep': r, 'rank_pair': int((g.pair > kept.pair.iloc[0]).sum()) + 1,
                             **{f'{m}_drop': kept[m].iloc[0] for m in M}, **{f'{m}_full': e3r[m].mean() for m in M}})
            if rows:
                o = pd.DataFrame(rows); pt = o.groupby('target').mean(numeric_only=True).mean()
                md.append(f'Label-free teacher dropping ({rule}; drop the teacher with the lowest LOSO weight, n = {len(o)}): '
                          + ', '.join(f'{m} {pt[f"{m}_drop"]:.3f} vs {pt[f"{m}_full"]:.3f} with all 3' for m in M)
                          + f'; kept subset is the best of the 3 subsets by pairing in {int((o.rank_pair == 1).sum())}/{len(o)}, '
                          f'pairing wins vs all 3 in {int((o.pair_drop > o.pair_full).sum())}/{len(o)}\n\n')
    ## 3b. variability on a common footing (choice of teachers): within target, seed-induced CV (SD over replicates / mean, averaged over the teacher
    ## subsets), source-choice CV (SD over subsets of the replicate means / mean; needs >= 2 subsets) and range (best - worst subset)
    var_arms = [('CLIP teacher (k = 1, zero-shot)', os.path.join(OUTPATH, f'clip_teacher_nat{ID}')),
                ('KD-CLIP (k = 1)', os.path.join(SR, f'kdclip_{P}')),
                ('ECLARE k = 2, current code', os.path.join(SR, f'eclare2_{P}')),
                ('ECLARE k = 2, consensus OT', os.path.join(SR, f'eclare2_{P}+otfused+fraw')),
                ('ECLARE k = 3, current code', os.path.join(SR, f'eclare_{P}')),
                ('ECLARE k = 3, consensus OT', os.path.join(SR, f'eclare_{P}+otfused+fraw')),
                ('ECLARE, 3 seeds of one source, current code', os.path.join(SR, f'eclareseed_{P}')),
                ('ECLARE, 3 seeds of one source, consensus OT', os.path.join(SR, f'eclareseed_{P}+otfused+fraw'))]
    vr = []
    for n, d in var_arms:
        x = leaves(d, n)
        if not len(x):
            continue
        for t, g in x.groupby('target'):
            row = {'arm': n, 'target': t, 'n_subsets': g.source.nunique(), 'n': len(g)}
            for m in ['pair', 'ilisi', 'nmi']:
                sm = g.groupby('source')[m].agg(['mean', 'std'])
                row[f'{m}_mean'] = g[m].mean()
                row[f'{m}_cv_seed'] = (sm['std'] / sm['mean']).mean()
                row[f'{m}_cv_source'] = sm['mean'].std() / sm['mean'].mean() if len(sm) > 1 else np.nan
                row[f'{m}_range'] = sm['mean'].max() - sm['mean'].min() if len(sm) > 1 else np.nan
            vr.append(row)
    if vr:
        vr = pd.DataFrame(vr)
        cols = [c for c in vr.columns if c not in ('arm', 'target')]
        v = vr.groupby('arm', sort=False)[cols].mean().reset_index()
        v['targets'] = vr.groupby('arm', sort=False).target.nunique().values
        md.append('### Variability on a common footing (choice of teachers; new regime; within target, then mean over targets; CV in %)\n\n'
                  'cv_seed = SD over replicates / mean (per teacher subset, averaged); cv_source = SD over teacher subsets of the replicate '
                  'means / mean; range = best - worst subset. k = 3 has a single subset per target (the three other datasets).\n\n')
        for m in ['pair', 'ilisi', 'nmi']:
            t = v[['arm', 'targets', 'n_subsets', f'{m}_mean', f'{m}_cv_seed', f'{m}_cv_source', f'{m}_range']].copy()
            t[f'{m}_cv_seed'] *= 100; t[f'{m}_cv_source'] *= 100
            md.append(f'{m}:\n\n' + t.to_markdown(index=False, floatfmt='.3f') + '\n\n')
    ## 4. degraded teacher (rep 0): one of the 3 teachers trained on shuffled pairs; d = vs the clean 3-teacher student with the same rule
    deg_arms = [('current code', f'eclaredeg_{P}', f'eclare_{P}'),
                ('consensus OT (raw mean), mixture KD', f'eclaredeg_{P}+otfused+fraw', f'eclare_{P}+otfused+fraw'),
                ('consensus OT (z-mean) + log-linear KD', f'eclaredeg_{P}+otfused+kdfused', f'eclare_{P}+otfused+kdfused'),
                ('consensus OT (raw mean) + log-linear KD', f'eclaredeg_{P}+otfused+kdfused+fraw', f'eclare_{P}+otfused+kdfused+fraw'),
                ('consensus OT (z-mean) + log-linear KD, LOSO weights', f'eclaredeg_{P}+otfused+kdfused+wloso', f'eclare_{P}+otfused+kdfused+wloso'),
                ('consensus OT (raw mean), mixture KD, LOSO weights', f'eclaredeg_{P}+otfused+fraw+wloso', f'eclare_{P}+otfused+fraw+wloso')]
    dd = []
    for n, d, clean in deg_arms:
        x = leaves(os.path.join(SR, d), n)
        if not len(x):
            continue
        row = {'config': n, 'n': len(x), **x[M].mean().to_dict()}
        if clean:
            c = leaves(os.path.join(SR, clean), 'clean'); c = c[c.rep == 0].groupby('target')[M].mean()
            j = x.join(c, on='target', rsuffix='_clean').dropna(subset=['pair_clean'])
            for m in ['pair', 'ilisi', 'nmi', 'ari']:
                row[f'd_{m}_vs_clean'] = (j[m] - j[f'{m}_clean']).mean()
        dd.append(row)
    if dd:
        md.append('### One teacher trained on shuffled pairs (rep 0; mean over target x degraded source; d = vs the clean 3-teacher student, '
                  'same rule, same target)\n\n' + pd.DataFrame(dd).to_markdown(index=False, floatfmt='.3f') + '\n\n')
    ## 5. MDD (unpaired: no pairing metric; 4 brain teachers; new-regime students vs the published Fig. 2c models re-embedded)
    mdd_arms = [('ECLARE new regime, current code (argmax OT)', os.path.join(SR, f'eclare_{P}')),
                ('ECLARE new regime, published code (last-teacher OT)', os.path.join(SR, f'eclare_{P}+otpub')),
                ('ECLARE new regime, manuscript Eq. (softmax-weighted OT)', os.path.join(SR, f'eclare_{P}+otsoft')),
                ('ECLARE new regime, consensus OT (raw mean)', os.path.join(SR, f'eclare_{P}+otfused+fraw')),
                ('ECLARE new regime, consensus OT (raw mean), LOSO weights', os.path.join(SR, f'eclare_{P}+otfused+fraw+wloso')),
                ('ECLARE new regime, consensus OT (z-mean)', os.path.join(SR, f'eclare_{P}+otfused')),
                ('ECLARE new regime, consensus OT + log-linear KD', os.path.join(SR, f'eclare_{P}+otfused+kdfused')),
                ('ECLARE new regime, consensus OT + log-linear KD, LOSO weights', os.path.join(SR, f'eclare_{P}+otfused+kdfused+wloso')),
                ('KD-CLIP new regime (1 teacher)', os.path.join(SR, f'kdclip_{P}')),
                ('ECLARE published model (dropout on, as published)', os.path.join(OUTPATH, f'pub_eclare_nat{ID}')),
                ('ECLARE published model, dropout off', os.path.join(OUTPATH, f'pub_eclare_nodropout_nat{ID}')),
                ('KD-CLIP published models (dropout on, as published)', os.path.join(OUTPATH, f'pub_kdclip_nat{ID}')),
                ('KD-CLIP published models, dropout off', os.path.join(OUTPATH, f'pub_kdclip_nodropout_nat{ID}')),
                ('CLIP teacher (harness, zero-shot)', os.path.join(OUTPATH, f'clip_teacher_nat{ID}'))]
    mrows = []
    for n, d in mdd_arms:
        for f in glob.glob(os.path.join(d, 'MDD', '*', '*', 'metrics_summary.json')):
            parts = f.split(os.sep); x = json.load(open(f))['target']
            mrows.append({'config': n, 'source': parts[-3], 'rep': int(parts[-2]), 'ilisi': x['ilisis'], 'nmi': x['nmi'], 'ari': x['ari'],
                          'asw': x['clisis']})
    mm = pd.DataFrame(mrows, columns=['config', 'source', 'rep', 'ilisi', 'nmi', 'ari', 'asw'])
    if len(mm):
        MM = ['ilisi', 'nmi', 'ari', 'asw']
        t = mm.groupby('config', sort=False).agg(n=('rep', 'size'), **{m: (m, 'mean') for m in MM}).reset_index()
        b = mm[mm.config == mdd_arms[0][0]].groupby('rep')[MM].mean()
        for i, c in enumerate(t.config):
            pt = mm[mm.config == c].groupby('rep')[MM].mean(); common = pt.index.intersection(b.index)
            if len(common) and c != mdd_arms[0][0]:
                for m in ['ilisi', 'nmi', 'ari']:
                    t.loc[i, f'd_{m}'] = (pt.loc[common, m] - b.loc[common, m]).mean()
        md.append('### MDD (unpaired; 4 brain teachers; mean over replicates and, for single-teacher arms, sources; d_* vs the first row, '
                  'paired by replicate)\n\n' + t.to_markdown(index=False, floatfmt='.3f') + '\n\n')
        per = mm[mm.source != 'all'].groupby(['config', 'source'], sort=False)[MM].mean().reset_index()
        if len(per):
            md.append('MDD, single-teacher arms per source (mean over replicates):\n\n' + per.to_markdown(index=False, floatfmt='.3f') + '\n\n')
    out = '\n'.join(md)
    open(os.path.join(SR, 'ensembles_summary.md'), 'w').write(out)
    print(out)


if __name__ == '__main__':
    main()
