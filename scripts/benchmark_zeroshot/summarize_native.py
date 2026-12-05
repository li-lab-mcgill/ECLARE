"""
Summary of the native-protocol benchmarks (eclare_env), written into <OUTPATH>/native_benchmark_<ID>/:
  metrics_long.csv   every scored leaf of the native benchmarks, plus the Fig. 2a zero-shot leaves reused here
  runtime_long.csv   wall time and memory of every native leaf
  summary.md         Exp 1 (paired targets), Exp 2 (MDD), Exp 3 (zero-shot vs native) and the KD-CLIP teacher -> student check
Statistics are descriptive: per target, means over replicates (and over sources for single-teacher / single-source methods); across
paired targets, mean and SD over the 4 targets (n = 4), without pooled tests over source-target combinations (pseudo-replication).
  python summarize_native.py --id <ID> [--zeroshot_id 06084010]
"""
import os
import sys
import json
from glob import glob
from argparse import ArgumentParser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from io_utils import OUTPATH, DATASETS
BENCH_TARGETS = list(DATASETS) + ['MDD']  # targets of the native benchmark (Fig. 2B, 2C)
from summarize_benchmark import read_leaf_csv, runtime

import numpy as np
import pandas as pd

## method: (label, mode, flags); order of the tables
## updated students (2026-11-16 policy: Fig. 2 uses an updated model with dropout OFF at inference), from $OUTPATH/student_regime/<dir>:
## two training families (no dropout / clean pass: dropout 0.3 with the modality MMD on a dropout-free pass) x consensus rules
CANDIDATES = {
    'eclare_p0c': ('ECLARE, updated (no dropout, consensus OT)', 'eclare_p0+mmd10+mid+otfused+fraw'),
    'eclare_p0l': ('ECLARE, updated (no dropout, LOSO consensus OT)', 'eclare_p0+mmd10+mid+otfused+fraw+wloso'),
    'eclare_p2c': ('ECLARE, updated (clean pass, consensus OT)', 'eclare_clean+mmd10+mid+otfused+fraw'),
    'eclare_p2l': ('ECLARE, updated (clean pass, LOSO consensus OT)', 'eclare_clean+mmd10+mid+otfused+fraw+wloso'),
    'kdclip_p0':  ('KD-CLIP, updated (no dropout)', 'kdclip_p0+mmd10+mid'),
    'kdclip_p2':  ('KD-CLIP, updated (clean pass)', 'kdclip_clean+mmd10+mid'),
}
METHODS = {
    **{k: (lab, 'inductive', 'dropout off') for k, (lab, _) in CANDIDATES.items()},
    'eclare':        ('ECLARE (published regime, dropout on)', 'inductive', ''),
    'kdclip':        ('KD-CLIP (published regime, dropout on)', 'inductive', ''),
    'pub_eclare':    ('ECLARE (published model)', 'inductive', ''),
    'pub_kdclip':    ('KD-CLIP (published model)', 'inductive', ''),
    'glue':          ('GLUE', 'inductive', ''),
    'multivi':       ('multiVI', 'inductive', 'reference-assisted'),
    'scdart':        ('scDART', 'inductive', ''),
    'scjoint':       ('scJoint', 'inductive', 'label-supervised'),
    'sccross':       ('scCross', 'transductive', ''),
    'cobolt':        ('Cobolt', 'transductive', 'reference-assisted'),
    'seurat_bridge': ('Seurat v5 bridge', 'transductive (RNA)', 'reference-assisted'),
    'clip':          ('CLIP (zero-shot, harness)', 'zero-shot', 'source-trained'),
    'pub_clip':      ('CLIP (published teacher)', 'zero-shot', 'source-trained'),
    'clip_teacher':  ('CLIP teacher (zero-shot)', 'zero-shot', 'source-trained'),
}
## Fig. 2a runs reused in the native tables: methods whose native use is training on paired data (no target training possible)
## (MOJITOO, a vertical method, appears in the zero-shot Fig. 2a only, not in the native-protocol benchmark)
REUSED = {'clip': 'CLIP (Fig. 2a, zero-shot)', 'scbutterfly': 'scButterfly (Fig. 2a, source-trained)'}
ZS_LABELS = {'clip': 'CLIP', 'multivi': 'multiVI', 'glue': 'GLUE', 'scdart': 'scDART', 'scjoint': 'scJoint', 'seurat_bridge': 'Seurat v5 bridge',
             'scbutterfly': 'scButterfly', 'sccross': 'scCross', 'mojitoo': 'MOJITOO'}
PAIRED_METRICS = ['1 - foscttm', 'ilisis', 'nmi', 'ari', 'clisis']
MDD_METRICS = ['ilisis', 'nmi', 'ari', 'clisis']
NAMES = {'1 - foscttm': '1-FOSCTTM', 'ilisis': 'iLISI', 'nmi': 'NMI', 'ari': 'ARI', 'clisis': 'ASW'}


def collect(root, method, kind, benchmark):
    rows = []
    for path in sorted(glob(os.path.join(root, '*', '*', '*', f'*_metrics_{kind}_valid.csv'))):
        leaf = os.path.dirname(path)
        rep, source, target = os.path.basename(leaf), os.path.basename(os.path.dirname(leaf)), os.path.basename(os.path.dirname(os.path.dirname(leaf)))
        rows.append(dict(benchmark=benchmark, method=method, kind=kind, target=target, source=source, rep=int(rep), **read_leaf_csv(path)))
    return rows


def per_target(d, metrics):
    """mean over replicates and sources, per (method, target)"""
    return d.groupby(['method', 'target'])[metrics].mean()


def fmt(x, sd=None):
    if pd.isna(x):
        return 'n/a'
    return f'{x:.3f}' if sd is None or pd.isna(sd) else f'{x:.3f} ± {sd:.3f}'


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--id', required=True)
    parser.add_argument('--zeroshot_id', default='06084010')
    args = parser.parse_args()
    bench = os.path.join(OUTPATH, f'native_benchmark_{args.id}')
    os.makedirs(bench, exist_ok=True)

    rows, rt = [], []
    for m in METHODS:
        root = os.path.join(OUTPATH, f'{m}_nat{args.id}')
        rows += collect(root, m, 'target', 'native')
        if m == 'clip_teacher':
            rows += collect(root, m, 'source', 'native')
        for leaf in sorted(glob(os.path.join(root, '*', '*', '*'))):
            if leaf.split(os.sep)[-3] not in BENCH_TARGETS:  # later runs in the same folders (e.g. Cortex_Velmeshev teachers) are not part of the benchmark
                continue
            rt.append(dict(method=m, leaf=leaf, **runtime(leaf)))
    for m, (_, d) in CANDIDATES.items():  # updated students (student_regime leaves, scored by the same evaluator)
        rows += collect(os.path.join(OUTPATH, 'student_regime', d), m, 'target', 'native')
    for m in ZS_LABELS:
        rows += collect(os.path.join(OUTPATH, f'{m}_zs{args.zeroshot_id}'), m, 'target', 'zeroshot')
    df = pd.DataFrame(rows)
    df['is_mdd'] = df['target'] == 'MDD'
    df.to_csv(os.path.join(bench, 'metrics_long.csv'), index=False)
    pd.DataFrame(rt).to_csv(os.path.join(bench, 'runtime_long.csv'), index=False)

    nat = df[(df.benchmark == 'native') & (df.kind == 'target')]
    zs = df[(df.benchmark == 'zeroshot') & (df.kind == 'target')]
    L = [f'# Native-protocol benchmarks {args.id}', '',
         'Each method under its intended protocol on a common task (zero-shot benchmark). Paired targets (Exp 1): trained on the target with pairing '
         'hidden (RNA and ATAC barcodes renamed and shuffled independently), scored on the 5000 evaluation nuclei of Fig. 2a (replicates '
         '0-2). MDD (Exp 2): trained on unpaired MDD nuclei, scored on 5000 RNA + 5000 ATAC nuclei drawn from the published students\' '
         'validation nuclei (no FOSCTTM: no pairing). Inductive methods embed evaluation nuclei not seen in training; transductive '
         'methods (Cobolt, scCross, Seurat RNA reference) fit them, without their pairing. Reference-assisted methods also train on the '
         'paired brain datasets other than the target (all four for MDD), the data ECLARE\'s teachers are trained on. '
         'Updated KD-CLIP / ECLARE students (Fig. 2 candidates: no-dropout or clean-pass family, consensus or LOSO consensus OT) embed '
         'with dropout off (eval mode), like every other method; the published-regime rows embed with dropout active (p = 0.3), as the '
         'original validation, and are kept for reference. 1-FOSCTTM: original formulation.', '']

    ## ---------------------------------------------------------------- Exp 1
    p = nat[~nat.is_mdd]
    if len(p):
        pt = per_target(p, PAIRED_METRICS)
        zs_pt = per_target(zs, PAIRED_METRICS)
        L += ['## Exp 1: paired targets (mean ± SD over the 4 targets of per-target means)', '',
              '| method | mode | flags | n leaves | ' + ' | '.join(NAMES[c] for c in PAIRED_METRICS) + ' |', '|---|---|---|---|' + '---|' * len(PAIRED_METRICS)]
        for m, (label, mode, flags) in METHODS.items():
            if m not in pt.index.get_level_values(0) or m in ('clip', 'pub_clip', 'pub_eclare', 'pub_kdclip'):
                continue
            t = pt.loc[m]
            L.append(f'| {label} | {mode} | {flags} | {int((p.method == m).sum())} | ' + ' | '.join(fmt(t[c].mean(), t[c].std()) for c in PAIRED_METRICS) + ' |')
        for m, label in REUSED.items():
            if m in zs_pt.index.get_level_values(0):
                t = zs_pt.loc[m]
                L.append(f'| {label} | zero-shot | reused from Fig. 2a | {int((zs.method == m).sum())} | ' + ' | '.join(fmt(t[c].mean(), t[c].std()) for c in PAIRED_METRICS) + ' |')
        L += ['', '### Per target (mean over replicates and sources)', '']
        for c in PAIRED_METRICS:
            tab = pt[c].unstack('target').reindex(columns=[d for d in DATASETS if d in pt.index.get_level_values(1)])
            L += [f'**{NAMES[c]}**', '', '| method | ' + ' | '.join(tab.columns) + ' |', '|---|' + '---|' * len(tab.columns)]
            L += [f'| {METHODS[m][0]} | ' + ' | '.join(fmt(v) for v in tab.loc[m]) + ' |' for m in tab.index]
            L.append('')

        ## ------------------------------------------------------------ Exp 3: zero-shot (Fig. 2a) vs native (Exp 1), per method and target
        L += ['## Exp 3: zero-shot (Fig. 2a) vs native protocol (Exp 1), paired targets', '',
              'Per target: Fig. 2a value (mean over the 3 sources x 3 replicates) and native value (mean over replicates, and over sources for '
              'KD-CLIP). For KD-CLIP and ECLARE, the zero-shot reference is CLIP (their teachers\' base model). Difference = native - zero-shot; '
              'mean ± SD over the 4 targets.', '',
              '| method | zero-shot reference | ' + ' | '.join(f'Δ {NAMES[c]}' for c in PAIRED_METRICS) + ' |', '|---|---|' + '---|' * len(PAIRED_METRICS)]
        for m in list(CANDIDATES) + ['eclare', 'kdclip', 'glue', 'multivi', 'scdart', 'scjoint', 'sccross', 'cobolt', 'seurat_bridge']:
            ref = 'clip' if (m in ('eclare', 'kdclip', 'cobolt') or m in CANDIDATES) else m
            if m not in pt.index.get_level_values(0) or ref not in zs_pt.index.get_level_values(0):
                continue
            d = (pt.loc[m] - zs_pt.loc[ref]).dropna(how='all')
            L.append(f'| {METHODS[m][0]} | {ZS_LABELS[ref]} (Fig. 2a) | ' + ' | '.join(fmt(d[c].mean(), d[c].std()) for c in PAIRED_METRICS) + ' |')
        L += ['', 'Cobolt has no zero-shot run (it cannot embed new nuclei); its row uses CLIP as reference.', '']

        ## ------------------------------------------------------------ teacher -> student check (as Fig. 2b)
        if {'kdclip', 'clip_teacher'} <= set(p.method):
            k = p[p.method == 'kdclip'].set_index(['target', 'source', 'rep'])
            t = p[p.method == 'clip_teacher'].set_index(['target', 'source', 'rep'])
            both = k.index.intersection(t.index)
            if len(both):
                diff = (k.loc[both, PAIRED_METRICS] - t.loc[both, PAIRED_METRICS]).groupby(level='target').mean()
                L += ['## KD-CLIP student vs its CLIP teacher (same source, target, replicate)', '',
                      f'{len(both)} matched leaves. Mean difference (student - teacher) per target:', '',
                      '| target | ' + ' | '.join(f'Δ {NAMES[c]}' for c in PAIRED_METRICS) + ' |', '|---|' + '---|' * len(PAIRED_METRICS)]
                L += [f'| {tg} | ' + ' | '.join(fmt(v) for v in diff.loc[tg, PAIRED_METRICS]) + ' |' for tg in diff.index]
                L.append('')
        if 'clip_teacher' in set(p.method) and 'clip' in set(zs.method):
            a = p[p.method == 'clip_teacher'].groupby(['target'])['1 - foscttm'].mean()
            b = zs[zs.method == 'clip'].groupby(['target'])['1 - foscttm'].mean()
            L += ['Consistency check: harness CLIP teachers vs Fig. 2a CLIP (same code and seeds), mean target 1-FOSCTTM per target: ' +
                  ', '.join(f'{tg} {a.get(tg, np.nan):.3f} vs {b.get(tg, np.nan):.3f}' for tg in a.index), '']

    ## ---------------------------------------------------------------- Exp 2
    q = nat[nat.is_mdd]
    if len(q):
        L += ['## Exp 2: MDD (mean ± SD over replicates; per-source methods: over sources x replicates)', '',
              '| method | mode | flags | n leaves | ' + ' | '.join(NAMES[c] for c in MDD_METRICS) + ' |', '|---|---|---|---|' + '---|' * len(MDD_METRICS)]
        for m, (label, mode, flags) in METHODS.items():
            g = q[q.method == m]
            if not len(g):
                continue
            r = g.groupby('rep')[MDD_METRICS].mean()  # one value per replicate
            L.append(f'| {label} | {mode} | {flags} | {len(g)} | ' + ' | '.join(fmt(r[c].mean(), r[c].std()) for c in MDD_METRICS) + ' |')
        L += ['', 'Published models (Fig. 2c, January 2025) are re-embedded on the evaluation nuclei. KD-CLIP and ECLARE embed with dropout '
              'active (p = 0.3, seeded), as in the published validation ; CLIP embeds with dropout off. '
              'Dropout-off student latents are saved in each leaf (latents_target_eval_nodropout.npz).', '']
        for m in ['pub_kdclip', 'pub_clip', 'clip']:
            g = q[q.method == m]
            if len(g):
                s = g.groupby('source')[MDD_METRICS].mean()
                L += [f'**{METHODS[m][0]}, per source (mean over replicates)**', '', '| source | ' + ' | '.join(NAMES[c] for c in MDD_METRICS) + ' |', '|---|' + '---|' * len(MDD_METRICS)]
                L += [f'| {src} | ' + ' | '.join(fmt(v) for v in s.loc[src]) + ' |' for src in s.index] + ['']

    ## ---------------------------------------------------------------- runtime
    rtdf = pd.DataFrame(rt)
    if len(rtdf) and 'elapsed_min' in rtdf:
        rtdf['target'] = rtdf.leaf.map(lambda x: os.path.basename(os.path.dirname(os.path.dirname(x))))
        g = rtdf.groupby(['method', rtdf.target == 'MDD'])[['elapsed_min', 'peak_rss_gb', 'peak_gpu_gb']].median()
        L += ['## Runtime (median per leaf)', '', '| method | MDD | wall (min) | peak RSS (GB) | peak GPU (GB, torch) |', '|---|---|---|---|---|']
        for (m, mdd), r in g.iterrows():
            L.append(f'| {METHODS.get(m, (m,))[0]} | {"yes" if mdd else "no"} | {fmt(r.elapsed_min)} | {fmt(r.peak_rss_gb)} | {fmt(r.peak_gpu_gb)} |')
        L.append('')

    open(os.path.join(bench, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    print(f'summary written to {bench}/summary.md')
