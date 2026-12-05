"""
Summary of the zero-shot benchmark (eclare_env): metrics of every leaf, per-method medians/IQR, transfer gap (held-out source vs target),
runtime and memory, gate outcomes, and the published Fig. 2a numbers for comparison. Writes into <OUTPATH>/zeroshot_benchmark_<ID>/:
  metrics_long.csv, runtime_long.csv, summary.md (numbers for  / the response letter)
  python summarize_benchmark.py --id <ID>
"""
import os
import sys
import json
import re
from glob import glob
from argparse import ArgumentParser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from io_utils import OUTPATH, DATASETS

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

MAIN = ['clip', 'multivi', 'glue', 'scdart', 'scjoint', 'seurat_bridge', 'scbutterfly', 'sccross']
EXCLUDED = {
    'cobolt': 'Cobolt was not run: it integrates single-modality datasets by training jointly on them and provides no procedure to embed '
              'new nuclei (inclusion criterion iii). It is included in the native-protocol benchmarks, where it is fitted on the target.',
}
SI = ['mojitoo']  # vertical method (needs paired nuclei at inference): shown in the main panel, after a separator, labelled as vertical
LABELS = {'clip': 'CLIP', 'multivi': 'multiVI', 'glue': 'GLUE', 'scdart': 'scDART', 'scjoint': 'scJoint', 'seurat_bridge': 'Seurat v5 bridge',
          'scbutterfly': 'scButterfly', 'sccross': 'scCross', 'mojitoo': 'MOJITOO (vertical)'}
METRICS = {'1-FOSCTTM': '1 - foscttm', 'iLISI': 'ilisis', 'ARI': 'ari', 'NMI': 'nmi', 'ASW': 'clisis'}
## published Fig. 2a jobs (CLARE code, Jan 2025; old dataset names), for comparison
PUBLISHED = {'clip': 'clip_15122421', 'multivi': 'multiVI_18175921', 'glue': 'glue_18234131_19205223', 'scdart': 'scDART_22083939',
             'scjoint': 'scJoint_19115016', 'mojitoo': 'mojitoo_20212916'}
OLD = {'AD_Anderson_et_al': 'DLPFC_Anderson', 'PD_Adams_et_al': 'Midbrain_Adams', 'human_dlpfc': 'DLPFC_Ma', 'roussos': 'PFC_Zhu'}


def read_leaf_csv(path):
    s = pd.read_csv(path, index_col=0).iloc[:, 0]
    s = s.rename(index={'asw_ct': 'clisis', 'foscttm': 'foscttm_score', 'ilisi': 'ilisis'})  # names used by the published CLIP CSVs
    out = {}
    for k in ['ilisis', 'clisis', 'nmi', 'ari', 'foscttm_score', 'top1_accuracy', 'top5_accuracy']:
        try:
            out[k] = float(s[k])
        except (KeyError, ValueError, TypeError):
            pass
    if 'foscttm_score' in out:
        out['1 - foscttm'] = 1 - out.pop('foscttm_score')
    return out


def collect(root, method, kind):
    rows = []
    for path in sorted(glob(os.path.join(root, '*', '*', '*', f'*_metrics_{kind}_valid.csv'))):
        leaf = os.path.dirname(path)
        rep, source, target = os.path.basename(leaf), os.path.basename(os.path.dirname(leaf)), os.path.basename(os.path.dirname(os.path.dirname(leaf)))
        rows.append(dict(method=method, kind=kind, target=OLD.get(target, target), source=OLD.get(source, source), rep=int(rep), **read_leaf_csv(path)))
    return rows


def runtime(leaf):
    out = {}
    try:
        r = json.load(open(os.path.join(leaf, 'runtime.json')))
        out['wall_min'] = r.get('total_seconds', np.nan) / 60
        out['peak_gpu_gb'] = r.get('peak_gpu_gb_torch')
        for k, v in (r.get('phases_seconds') or {}).items():
            out[f'{k}_min'] = v / 60
    except Exception:
        pass
    try:
        txt = open(os.path.join(leaf, 'time_run.txt')).read()
        out['peak_rss_gb'] = int(re.search(r'Maximum resident set size \(kbytes\): (\d+)', txt).group(1)) / 1e6
        el = re.search(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)', txt).group(1).split(':')
        out['elapsed_min'] = sum(float(x) * 60 ** i for i, x in enumerate(reversed(el))) / 60
    except Exception:
        pass
    return out


def med_iqr(x):
    x = pd.Series(x).dropna()
    return f'{x.median():.3f} [{x.quantile(.25):.3f}-{x.quantile(.75):.3f}]' if len(x) else 'n/a'


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--id', required=True)
    args = parser.parse_args()
    bench = os.path.join(OUTPATH, f'zeroshot_benchmark_{args.id}')
    os.makedirs(bench, exist_ok=True)

    rows, rt = [], []
    for m in MAIN + SI:
        root = os.path.join(OUTPATH, f'{m}_zs{args.id}')
        rows += collect(root, m, 'target') + collect(root, m, 'source')
        for leaf in glob(os.path.join(root, '*', '*', '*')):
            rt.append(dict(method=m, leaf=leaf, **runtime(leaf)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(bench, 'metrics_long.csv'), index=False)
    rtdf = pd.DataFrame(rt)
    rtdf.to_csv(os.path.join(bench, 'runtime_long.csv'), index=False)
    pub = pd.DataFrame([r for m, job in PUBLISHED.items() for r in collect(os.path.join(OUTPATH, job), m, 'target')])

    L = [f'# Zero-shot benchmark {args.id}: summary', '',
         'Task: train on a paired source dataset, embed RNA and ATAC nuclei of a held-out paired target dataset separately; '
         '12 source->target pairs x 3 replicates; metrics on identical 5000 target nuclei per replicate (evaluate_latents.py).', '']
    L += ['## Excluded methods', ''] + [f'- **{m}**: {why}' for m, why in EXCLUDED.items()] + ['']
    gate_path = os.path.join(bench, 'gate.tsv')
    if os.path.exists(gate_path):
        L += ['## Gate (smoke test DLPFC_Ma -> DLPFC_Anderson, rep 0; held-out source 1-FOSCTTM)', '', open(gate_path).read(), '']

    for title, group in [('Diagonal and cross-modal methods (Fig. 2a)', MAIN), ('Vertical method (Fig. 2a, separated)', SI)]:
        L += [f'## {title}: zero-shot target metrics, median [IQR] over leaves', '', '| method | leaves | ' + ' | '.join(METRICS) + ' |', '|---' * (len(METRICS) + 2) + '|']
        for m in group:
            d = df[(df.method == m) & (df.kind == 'target')] if len(df) else df
            if len(d) == 0:
                continue
            L.append(f'| {LABELS[m]} | {len(d)} | ' + ' | '.join(med_iqr(d[c]) if c in d else 'n/a' for c in METRICS.values()) + ' |')
        L.append('')

    if len(df):
        L += ['## Transfer gap: median held-out source (in-distribution) vs zero-shot target', '', '| method | metric | source | target | source - target |', '|---|---|---|---|---|']
        for m in MAIN + SI:
            for name, c in [('1-FOSCTTM', '1 - foscttm'), ('iLISI', 'ilisis'), ('NMI', 'nmi')]:
                s, t = df[(df.method == m) & (df.kind == 'source')], df[(df.method == m) & (df.kind == 'target')]
                if len(s) and len(t) and c in s and c in t:
                    L.append(f'| {LABELS[m]} | {name} | {s[c].median():.3f} | {t[c].median():.3f} | {s[c].median() - t[c].median():+.3f} |')
        L.append('')

        ## CLIP vs each method on the 12 source->target pairs (replicates averaged first, to avoid pseudo-replication)
        t = df[df.kind == 'target'].groupby(['method', 'source', 'target'])[list(METRICS.values())].mean()
        if 'clip' in t.index.get_level_values(0):
            L += ['## CLIP vs each method (12 source->target pairs, replicate means): pairs where CLIP is higher, two-sided Wilcoxon signed-rank p', '',
                  '| method | ' + ' | '.join(METRICS) + ' |', '|---' * (len(METRICS) + 1) + '|']
            clip = t.loc['clip']
            for m in [x for x in MAIN + SI if x != 'clip' and x in t.index.get_level_values(0)]:
                other = t.loc[m]
                common = clip.index.intersection(other.index)
                cells = []
                for c in METRICS.values():
                    a, b = clip.loc[common, c], other.loc[common, c]
                    ok = (a - b).abs().sum() > 0 and len(common) >= 6
                    p = wilcoxon(a, b).pvalue if ok else np.nan
                    cells.append(f'{int((a > b).sum())}/{len(common)}, p={p:.3g}')
                L.append(f'| {LABELS[m]} | ' + ' | '.join(cells) + ' |')
            L.append('')

    if len(pub):
        L += ['## Published Fig. 2a (original runs) vs re-run, zero-shot target medians', '', '| method | metric | published | re-run |', '|---|---|---|---|']
        for m in PUBLISHED:
            for name, c in [('1-FOSCTTM', '1 - foscttm'), ('iLISI', 'ilisis'), ('NMI', 'nmi'), ('ARI', 'ari'), ('ASW', 'clisis')]:
                old = pub[pub.method == m][c].median() if c in pub else np.nan
                new = df[(df.method == m) & (df.kind == 'target')][c].median() if len(df) and c in df else np.nan
                L.append(f'| {LABELS[m]} | {name} | {old:.3f} | {new:.3f} |')
        L.append('')

    if len(rtdf):
        cols = [c for c in ['elapsed_min', 'train_min', 'embed_min', 'peak_rss_gb', 'peak_gpu_gb'] if c in rtdf]
        L += ['## Runtime and memory per run (median over leaves; scalability)', '', '| method | ' + ' | '.join(cols) + ' |', '|---' * (len(cols) + 1) + '|']
        for m in MAIN + SI:
            r = rtdf[rtdf.method == m]
            if len(r):
                L.append(f'| {LABELS[m]} | ' + ' | '.join(f'{pd.to_numeric(r[c], errors="coerce").median():.2f}' for c in cols) + ' |')
        L.append('')

    with open(os.path.join(bench, 'summary.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))
