"""
Plain vs LOSO consensus OT (and argmax) reappraisal (user request 2026-11-24): one table set from every harness leaf of the rule comparison.
  clean   full teacher set (paired targets: the 3 other brain datasets; MDD: the 4 brain datasets), reps 0-2
  k       number of teachers: k = 1 (KD-CLIP, rule-free), every k-subset (eclare2, eclare3), full set
  broken  one teacher replaced by a degraded variant (shuf: trained on shuffled pairs; ctswap: every coarse class paired with the ATAC of
          another class; ctswap2: the two most abundant classes swapped); compared with the clean full set and with the clean subset that
          simply omits that teacher (same rule, target, replicate)
Families: P0 = p0+mmd10+mid (no dropout, modality MMD 10), P2 = clean+mmd10+mid (dropout 0.3, MMD on a dropout-free pass); dropout off at
inference in both. Metrics: pair = 1-FOSCTTM (paired targets only), iLISI (modality mixing), NMI, ARI, ASW (cell type); integration = mean
of pair and iLISI (MDD: iLISI), biology = mean of NMI and ARI, overall = 0.4 integration + 0.6 biology (scib weighting).
  python rule_reappraisal.py  -> $OUTPATH/student_regime/rule_reappraisal/{long.csv, summary.md, *.png}
"""
import os
import glob
import json
import itertools

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
SR = os.path.join(OUTPATH, 'student_regime')
OUT = os.path.join(SR, 'rule_reappraisal')
DATASETS = ['DLPFC_Anderson', 'Midbrain_Adams', 'DLPFC_Ma', 'PFC_Zhu']
TARGETS = DATASETS + ['MDD']
FAMILIES = {'P0': 'p0+mmd10+mid', 'P2': 'clean+mmd10+mid'}
RULES = {'argmax': '', 'plain': '+otfused+fraw', 'loso': '+otfused+fraw+wloso'}
RULE_LABEL = {'argmax': 'argmax OT', 'plain': 'plain consensus OT', 'loso': 'LOSO consensus OT', 'kdclip': 'KD-CLIP (k = 1)'}
DEG = {'eclaredeg': 'shuf', 'eclarectswap': 'ctswap', 'eclarectswap2': 'ctswap2'}
M = ['pair', 'ilisi', 'nmi', 'ari', 'asw', 'integ', 'bio', 'overall']


def read_leaves():
    rows = []
    for fam, base in FAMILIES.items():
        specs = [('kdclip', base, 'kdclip')]
        for rule, suf in RULES.items():
            specs += [(m, base + suf, rule) for m in ['eclare', 'eclare2', 'eclare3', *DEG]]
        for method, cfg, rule in specs:
            for f in glob.glob(os.path.join(SR, f'{method}_{cfg}', '*', '*', '*', 'metrics_summary.json')):
                t, src, rep = f.split(os.sep)[-4:-1]
                d = json.load(open(f))['target']
                if method == 'kdclip':
                    tset, k, deg_src = (src,), 1, None
                elif method == 'eclare':
                    tset = tuple(x for x in DATASETS if x != t); k, deg_src = len(tset), None
                elif method in ('eclare2', 'eclare3'):
                    tset = tuple(src.split('+')); k, deg_src = len(tset), None
                else:
                    tset = tuple(x for x in DATASETS if x != t); k, deg_src = len(tset), src.replace('deg_', '')
                rows.append({'family': fam, 'rule': rule, 'method': method, 'target': t, 'subset': '+'.join(sorted(tset)), 'k': k,
                             'deg_mode': DEG.get(method), 'deg_source': deg_src, 'rep': int(rep),
                             'pair': np.nan if t == 'MDD' else 1 - d['foscttm_score'], 'ilisi': d['ilisis'], 'nmi': d['nmi'],
                             'ari': d['ari'], 'asw': d['clisis']})
    df = pd.DataFrame(rows)
    df['integ'] = np.where(df.target == 'MDD', df.ilisi, 0.5 * (df.pair + df.ilisi))
    df['bio'] = 0.5 * (df.nmi + df.ari)
    df['overall'] = 0.4 * df.integ + 0.6 * df.bio
    return df


def mean_over(g, cols=M):
    """mean over targets of per-target means (replicates / subsets pooled within target)"""
    return g.groupby('target')[cols].mean().mean()


def fmt(x, d=3):
    return '–' if pd.isna(x) else f'{x:.{d}f}'


def md_table(rows, cols):
    head = '| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n'
    return head + ''.join('| ' + ' | '.join(str(r.get(c, '')) for c in cols) + ' |\n' for r in rows)


def paired_diff(a, b, keys, metrics):
    """per-cell difference a - b on matching keys; returns dict metric -> (mean, wins/n, wilcoxon p)"""
    j = a.groupby(keys)[metrics].mean().join(b.groupby(keys)[metrics].mean(), rsuffix='_b', how='inner')
    out = {}
    for m in metrics:
        d = (j[m] - j[m + '_b']).dropna()
        if not len(d):
            out[m] = (np.nan, '', np.nan); continue
        p = wilcoxon(d).pvalue if len(d) >= 5 and (d != 0).any() else np.nan
        out[m] = (d.mean(), f'{int((d > 0).sum())}/{len(d)}', p)
    return out


def section_clean(df, fam, md):
    md.append(f'### Clean teachers, full set ({fam})\n')
    for scope, tg in [('paired targets (4 targets x 3 reps)', DATASETS), ('MDD (3 reps)', ['MDD'])]:
        g = df[(df.family == fam) & (df.method == 'eclare') & df.target.isin(tg)]
        rows = []
        for rule in RULES:
            x = g[g.rule == rule]
            if not len(x):
                continue
            mu = mean_over(x)
            rows.append({'rule': RULE_LABEL[rule], 'n': len(x), **{m: fmt(mu[m]) for m in M}})
        kd = df[(df.family == fam) & (df.method == 'kdclip') & df.target.isin(tg)]
        if len(kd):
            mu = mean_over(kd); rows.append({'rule': 'KD-CLIP, mean of sources', 'n': len(kd), **{m: fmt(mu[m]) for m in M}})
        md.append(f'{scope}\n\n' + md_table(rows, ['rule', 'n'] + M) + '\n')
        a, b = g[g.rule == 'loso'], g[g.rule == 'plain']
        if len(a) and len(b):
            d = paired_diff(a, b, ['target', 'rep'], M)
            md.append('LOSO - plain per (target, rep): ' + '; '.join(f'{m} {fmt(v[0])} ({v[1]}' + (f', p {v[2]:.2g})' if not pd.isna(v[2]) else ')')
                                                         for m, v in d.items() if not pd.isna(v[0])) + '\n\n')
        if scope.startswith('paired'):  # per target
            rows = []
            for t in DATASETS:
                r = {'target': t}
                for rule in ['plain', 'loso']:
                    x = g[(g.rule == rule) & (g.target == t)][['pair', 'ilisi', 'nmi', 'ari']].mean()
                    r[rule] = ' / '.join(fmt(v) for v in x)
                rows.append(r)
            md.append('per target (pair / iLISI / NMI / ARI)\n\n' + md_table(rows, ['target', 'plain', 'loso']) + '\n')


def section_k(df, fam, md, figs):
    md.append(f'### Number of teachers ({fam}; k = 1 is KD-CLIP for every rule; per k: mean over subsets, then reps and targets)\n')
    out = []
    for scope, tg in [('paired', DATASETS), ('MDD', ['MDD'])]:
        base = df[(df.family == fam) & df.target.isin(tg) & df.deg_mode.isna()]
        kd = base[base.method == 'kdclip']
        for rule in RULES:
            x = pd.concat([kd.assign(rule=rule), base[(base.rule == rule) & base.method.isin(['eclare', 'eclare2', 'eclare3'])]])
            for k, gk in x.groupby('k'):
                ## per (target, rep): mean / min / max over subsets
                per = gk.groupby(['target', 'rep', 'subset'])[M].mean()
                cell_mean = per.groupby(['target', 'rep']).mean(); cell_min = per.groupby(['target', 'rep']).min()
                cell_max = per.groupby(['target', 'rep']).max()
                out.append({'scope': scope, 'rule': rule, 'k': k, 'n_subsets': gk.subset.nunique() // max(1, gk.target.nunique()) if scope == 'paired' else gk.subset.nunique(),
                            **{f'{m}': cell_mean.groupby('target').mean()[m].mean() for m in M},
                            **{f'{m}_min': cell_min.groupby('target').mean()[m].mean() for m in M},
                            **{f'{m}_max': cell_max.groupby('target').mean()[m].mean() for m in M}})
    K = pd.DataFrame(out)
    if not len(K):
        return K
    for scope in ['paired', 'MDD']:
        s = K[K.scope == scope]
        if not len(s):
            continue
        mets = ['pair', 'ilisi', 'nmi', 'ari', 'overall'] if scope == 'paired' else ['ilisi', 'nmi', 'ari', 'overall']
        rows = []
        for rule in RULES:
            r = s[s.rule == rule].set_index('k')
            if len(r) < 2:
                continue
            row = {'rule': RULE_LABEL[rule]}
            for m in mets:
                row[m] = ' / '.join(fmt(r.loc[k, m]) for k in r.index)
                row[m + ' (worst subset)'] = ' / '.join(fmt(r.loc[k, m + '_min']) for k in r.index)
            rows.append(row)
        ks = ' / '.join(str(k) for k in sorted(s.k.unique()))
        md.append(f'{scope}: values at k = {ks}\n\n' + md_table(rows, ['rule'] + [c for m in mets for c in (m, m + ' (worst subset)')]) + '\n')
        ## gains between consecutive k, and per-cell monotonicity
        rows = []
        for rule in RULES:
            r = s[s.rule == rule].set_index('k').sort_index()
            if len(r) < 3:
                continue
            row = {'rule': RULE_LABEL[rule]}
            for m in mets:
                row[m] = ' / '.join(f'{r.loc[k2, m] - r.loc[k1, m]:+.3f}' for k1, k2 in zip(r.index[:-1], r.index[1:]))
            rows.append(row)
        md.append(f'{scope}: gain per added teacher (k-1 -> k, mean over subsets)\n\n' + md_table(rows, ['rule'] + mets) + '\n')
    G = superset_gains(df, fam)
    if len(G):
        for scope in ['paired', 'MDD']:
            g = G[G.scope == scope]
            if not len(g):
                continue
            mets = ['pair', 'ilisi', 'nmi', 'ari', 'overall'] if scope == 'paired' else ['ilisi', 'nmi', 'ari', 'overall']
            rows = []
            for (rule, step), h in g.groupby(['rule', 'step'], sort=False):
                rows.append({'rule': RULE_LABEL[rule], 'step': step, 'n': len(h),
                             **{m: f'{h[m].mean():+.3f} ({100 * (h[m] > 0).mean():.0f}%)' for m in mets}})
            md.append(f'{scope}: adding one teacher to a subset (every subset -> superset pair; mean change, % of pairs improved)\n\n'
                      + md_table(rows, ['rule', 'step', 'n'] + mets) + '\n')
        G.to_csv(os.path.join(OUT, f'superset_gains_{fam}.csv'), index=False)
    return K


def superset_gains(df, fam):
    """for every k-subset A and every (k+1)-superset B of it (same target, rep, rule): d = metric(B) - metric(A); mean d, share of d > 0"""
    rows = []
    for scope, tg in [('paired', DATASETS), ('MDD', ['MDD'])]:
        base = df[(df.family == fam) & df.target.isin(tg) & df.deg_mode.isna()]
        kd = base[base.method == 'kdclip']
        for rule in RULES:
            x = pd.concat([kd.assign(rule=rule), base[(base.rule == rule) & base.method.isin(['eclare', 'eclare2', 'eclare3'])]])
            per = x.groupby(['target', 'rep', 'subset', 'k'])[M].mean().reset_index()
            for (t, r), g in per.groupby(['target', 'rep']):
                sets = {frozenset(s.split('+')): row for s, row in zip(g.subset, g.itertuples())}
                for A, ra in sets.items():
                    for B, rb in sets.items():
                        if len(B) == len(A) + 1 and A < B:
                            rows.append({'scope': scope, 'rule': rule, 'step': f'{len(A)}->{len(B)}', 'target': t, 'rep': r,
                                         'added': next(iter(B - A)), **{m: getattr(rb, m) - getattr(ra, m) for m in M}})
    return pd.DataFrame(rows)


def section_broken(df, fam, md):
    md.append(f'### One degraded teacher ({fam})\n')
    md.append('d_clean = vs the clean full set (same rule); d_omit = vs the clean subset without that teacher (same rule): positive d_omit means '
              'keeping the degraded teacher is better than omitting it.\n\n')
    allrows = []
    for mode in ['shuf', 'ctswap', 'ctswap2']:
        for scope, tg in [('paired', DATASETS), ('MDD', ['MDD'])]:
            mets = ['pair', 'ilisi', 'nmi', 'ari', 'overall'] if scope == 'paired' else ['ilisi', 'nmi', 'ari', 'overall']
            rows = []
            for rule in RULES:
                b = df[(df.family == fam) & (df.deg_mode == mode) & (df.rule == rule) & df.target.isin(tg)]
                if not len(b):
                    continue
                clean = df[(df.family == fam) & (df.method == 'eclare') & (df.rule == rule) & df.target.isin(tg)]
                sub = df[(df.family == fam) & df.method.isin(['eclare2', 'eclare3']) & (df.rule == rule) & df.target.isin(tg)]
                b = b.assign(omit=[ '+'.join(sorted(set(s.split('+')) - {d})) for s, d in zip(b.subset, b.deg_source)])
                dc = paired_diff(b, clean, ['target', 'rep'], mets)
                j = b.set_index(['target', 'rep', 'omit'])[mets].join(sub.set_index(['target', 'rep', 'subset'])[mets].rename_axis(['target', 'rep', 'omit']), rsuffix='_o', how='inner')
                row = {'rule': RULE_LABEL[rule], 'n': len(b), 'reps': ','.join(map(str, sorted(b.rep.unique())))}
                mu = mean_over(b, mets)
                for m in mets:
                    row[m] = fmt(mu[m])
                    row['d_clean ' + m] = fmt(dc[m][0])
                    if len(j):
                        dd = j[m] - j[m + '_o']
                        row['d_omit ' + m] = f'{dd.mean():+.3f} ({int((dd > 0).sum())}/{len(dd)})'
                rows.append(row)
                allrows.append({'family': fam, 'mode': mode, 'scope': scope, **row})
            if rows:
                md.append(f'{mode}, {scope}\n\n' + md_table(rows, ['rule', 'n', 'reps'] + mets + ['d_clean ' + m for m in mets] + ['d_omit ' + m for m in mets]) + '\n')
            ## LOSO - plain under the degraded teacher, per cell
            a = df[(df.family == fam) & (df.deg_mode == mode) & (df.rule == 'loso') & df.target.isin(tg)]
            p = df[(df.family == fam) & (df.deg_mode == mode) & (df.rule == 'plain') & df.target.isin(tg)]
            if len(a) and len(p):
                d = paired_diff(a, p, ['target', 'rep', 'deg_source'], mets)
                md.append(f'LOSO - plain ({mode}, {scope}; per target x rep x degraded source): ' +
                          '; '.join(f'{m} {fmt(v[0])} ({v[1]}' + (f', p {v[2]:.2g})' if not pd.isna(v[2]) else ')') for m, v in d.items()) + '\n\n')
    return pd.DataFrame(allrows)


def weights_table(md):
    rows = []
    for mode, d in [('clean', 'ensemble_diag'), ('shuf', 'ensemble_diag_shuf'), ('ctswap', 'ensemble_diag_ctswap'), ('ctswap2', 'ensemble_diag_ctswap2')]:
        for f in sorted(glob.glob(os.path.join(SR, d, 'weights_*.json'))):
            name = os.path.basename(f)[len('weights_'):-len('.json')]
            parts = name.split('_deg_')
            tr = parts[0].rsplit('_', 1)
            if len(tr) != 2 or not tr[1].isdigit():
                continue
            w = json.load(open(f)).get('loso')
            if w is None:
                continue
            rows.append({'mode': mode, 'target': tr[0], 'rep': int(tr[1]), 'deg': parts[1] if len(parts) > 1 else None, **w})
    W = pd.DataFrame(rows)
    if not len(W):
        return W
    lines = []
    for mode, g in W.groupby('mode', sort=False):
        if mode == 'clean':
            for t, gt in g.groupby('target'):
                cols = [c for c in DATASETS if c in gt and gt[c].notna().any()]
                lines.append(f'- clean, {t}: ' + ', '.join(f'{c} {gt[c].mean():.2f} (sd {gt[c].std():.2f})' for c in cols))
        else:
            bw = np.array([r[r['deg']] for _, r in g.iterrows()])
            lines.append(f'- {mode}: weight of the degraded teacher {bw.mean():.3f} (range {bw.min():.3f}-{bw.max():.3f}; n {len(bw)}; uniform '
                         f'would be {1 / 3:.2f} on paired targets, 0.25 on MDD)')
    md.append('### LOSO weights\n\n' + '\n'.join(lines) + '\n\n')
    return W


## where the teachers are pooled, per loss (user question 2026-11-24). Both losses are linear in their target (KL(p_t || q) in p_t,
## cross-entropy in the label), so weighting per-teacher losses = one loss towards the weighted average of the teachers' targets. The real
## choice is what gets averaged: the similarity matrices before a target is formed ("pre": one OT plan on sum_t w_t C_t; KD towards
## softmax(e sum_t w_t C_t), log-linear pool), or the targets ("post": average of the teachers' OT matches = manuscript Eq.; KD mixture =
## KD towards sum_t w_t softmax(e C_t), linear pool). (OT, KD, weights) per config suffix.
POOLING = [('', 'argmax (1 teacher / batch)', 'post (mixture)', 'conf'),
           ('+kdfused', 'argmax (1 teacher / batch)', 'pre (log-linear)', 'uniform'),
           ('+otsoft', 'post (average of plans)', 'post (mixture)', 'OT softmax(1-cost); KD conf'),
           ('+otsoft+wloso', 'post (average of plans)', 'post (mixture)', 'LOSO'),
           ('+otfused', 'pre, z-scored', 'post (mixture)', 'OT uniform; KD conf'),
           ('+otfused+fraw', 'pre, raw', 'post (mixture)', 'OT uniform; KD conf'),
           ('+otfused+fraw+wuni', 'pre, raw', 'post (mixture)', 'uniform'),
           ('+otfused+fraw+wloso', 'pre, raw', 'post (mixture)', 'LOSO'),
           ('+otfused+kdfused', 'pre, z-scored', 'pre (log-linear)', 'uniform'),
           ('+otfused+kdfused+fraw', 'pre, raw', 'pre (log-linear)', 'uniform'),
           ('+otfused+kdfused+fraw+wloso', 'pre, raw', 'pre (log-linear)', 'LOSO'),
           ('+otfused+kdfused+wloso', 'pre, z-scored', 'pre (log-linear)', 'LOSO')]


def section_pooling(md):
    md.append('## Where the teachers are pooled, per loss (OT-CLIP vs KD)\n\n"pre" = similarity matrices averaged before the target is formed; '
              '"post" = targets (equivalently, per-teacher losses) averaged. pair / iLISI / NMI / ARI; broken = one teacher trained on shuffled pairs '
              '(rep 0, 12 cells), with d iLISI vs the clean full set of the same config.\n\n')
    rows = []
    for fam, base in FAMILIES.items():
        for suf, ot, kd, w in POOLING:
            r = {'family': fam, 'OT-CLIP pooling': ot, 'KD pooling': kd, 'weights': w}
            have = False
            for scope, method, tg in [('paired', 'eclare', DATASETS), ('MDD', 'eclare', ['MDD']), ('broken', 'eclaredeg', DATASETS),
                                      ('wrong', 'eclarectswap', DATASETS)]:
                rec = []
                for f in glob.glob(os.path.join(SR, f'{method}_{base}{suf}', '*', '*', '*', 'metrics_summary.json')):
                    t, src, rep = f.split(os.sep)[-4:-1]
                    if t not in tg:
                        continue
                    d = json.load(open(f))['target']
                    rec.append({'target': t, 'rep': int(rep), 'pair': 1 - d['foscttm_score'], 'ilisi': d['ilisis'], 'nmi': d['nmi'], 'ari': d['ari']})
                if not rec:
                    r[scope] = '–'; continue
                have = True
                x = pd.DataFrame(rec); mu = x.groupby('target')[['pair', 'ilisi', 'nmi', 'ari']].mean().mean()
                n = f' (n {len(x)})'
                if scope == 'MDD':
                    r[scope] = ' / '.join(fmt(mu[m]) for m in ['ilisi', 'nmi', 'ari']) + n
                else:
                    r[scope] = ' / '.join(fmt(mu[m]) for m in ['pair', 'ilisi', 'nmi', 'ari']) + n
                if scope in ('broken', 'wrong'):
                    c = []
                    for f in glob.glob(os.path.join(SR, f'eclare_{base}{suf}', '*', 'all', '*', 'metrics_summary.json')):
                        t = f.split(os.sep)[-4]
                        if t in DATASETS and int(f.split(os.sep)[-2]) in set(x.rep):
                            c.append({'target': t, 'ilisi': json.load(open(f))['target']['ilisis']})
                    if c:
                        cc = pd.DataFrame(c).groupby('target').ilisi.mean()
                        bb = x.groupby('target').ilisi.mean()
                        r[scope] += f'; d iLISI {(bb - cc.reindex(bb.index)).mean():+.3f}'
            if have:
                rows.append(r)
    md.append(md_table(rows, ['family', 'OT-CLIP pooling', 'KD pooling', 'weights', 'paired', 'MDD', 'broken', 'wrong']) + '\n')


def section_noise(md):
    """run-to-run yardstick: ECLARE's confidence KD weights are within 0.5% of uniform, so 'uniform' minus 'conf' (plain consensus, same
    seeds) measures how far a negligible perturbation moves the metrics; compared with LOSO - plain on the same cells"""
    md.append('## Noise yardstick: plain consensus with uniform vs confidence KD weights (within 0.5% of each other)\n\n'
              'mean |difference| per cell and mean signed difference; the LOSO - plain differences of the clean comparison for reference.\n\n')
    rows = []
    for fam, base in FAMILIES.items():
        def load(cfg):
            rec = []
            for f in glob.glob(os.path.join(SR, f'eclare_{base}{cfg}', '*', 'all', '*', 'metrics_summary.json')):
                t, _, rep = f.split(os.sep)[-4:-1]
                d = json.load(open(f))['target']
                rec.append({'target': t, 'rep': int(rep), 'pair': np.nan if t == 'MDD' else 1 - d['foscttm_score'], 'ilisi': d['ilisis'],
                            'nmi': d['nmi'], 'ari': d['ari']})
            return pd.DataFrame(rec).set_index(['target', 'rep']) if rec else None
        conf, uni, loso = load('+otfused+fraw'), load('+otfused+fraw+wuni'), load('+otfused+fraw+wloso')
        if uni is None:
            continue
        for scope, tg in [('paired', DATASETS), ('MDD', ['MDD'])]:
            for name, a in [('uniform - conf (noise)', uni), ('LOSO - plain (conf)', loso)]:
                d = (a - conf).dropna(how='all')
                d = d[d.index.get_level_values(0).isin(tg)]
                mets = ['pair', 'ilisi', 'nmi', 'ari'] if scope == 'paired' else ['ilisi', 'nmi', 'ari']
                rows.append({'family': fam, 'scope': scope, 'difference': name, 'n': len(d),
                             **{m: f'{d[m].mean():+.3f} (|d| {d[m].abs().mean():.3f})' for m in mets}})
    md.append(md_table(rows, ['family', 'scope', 'difference', 'n', 'pair', 'ilisi', 'nmi', 'ari']) + '\n')


def main():
    os.makedirs(OUT, exist_ok=True)
    df = read_leaves()
    df.to_csv(os.path.join(OUT, 'long.csv'), index=False)
    md = ['# Plain vs LOSO consensus OT: reappraisal (harness, native protocol)\n',
          'Generated by `students/rule_reappraisal.py`. Means over targets of per-target means. Wins = cells where the first arm is higher; '
          'p = Wilcoxon signed-rank over cells (descriptive).\n']
    weights_table(md)
    Ks, Bs = [], []
    for fam in FAMILIES:
        md.append(f'## {fam} ({FAMILIES[fam]})\n')
        section_clean(df, fam, md)
        Ks.append(section_k(df, fam, md, None).assign(family=fam))
        Bs.append(section_broken(df, fam, md))
    pd.concat(Ks).to_csv(os.path.join(OUT, 'k_scaling.csv'), index=False)
    pd.concat(Bs).to_csv(os.path.join(OUT, 'broken.csv'), index=False)
    section_pooling(md)
    section_noise(md)
    open(os.path.join(OUT, 'summary.md'), 'w').write('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
