"""
Theme H summaries of scib_eval.py rows -> $OUTPATH/batch_benchmark/summary.md (+ summary_<table>.csv).
Per target: mean over replicates and sources (KD-CLIP, CLIP: one row per source); then the mean over the paired targets (MDD separately).
Synthetic-batch stress test (tags synb0-3): batch label = the synthetic batch; L0 = same labels, unperturbed counts.
  python summarize_batch.py
"""
import os
import sys
import glob

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from io_utils import OUTPATH

import numpy as np
import pandas as pd

BB = os.path.join(OUTPATH, 'batch_benchmark')
BATCH = ['asw_batch', 'ilisi', 'kbet', 'graph_conn', 'pcr_comparison', 'batch_score']
BIO = ['isolated_labels', 'nmi_kmeans', 'ari_kmeans', 'asw_label', 'clisi', 'bio_score']
XM = ['one_minus_foscttm', 'modality_ilisi', 'kbet_joint_donor']
GROUP_ORDER = ['reference', 'CLIP', 'KD-CLIP', 'ECLARE', 'baseline', 'batch-aware baseline']
SHORT = {'asw_batch': 'ASW_b', 'ilisi': 'iLISI', 'kbet': 'kBET', 'graph_conn': 'GC', 'pcr_comparison': 'PCR', 'batch_score': 'Batch',
         'isolated_labels': 'Iso', 'nmi_kmeans': 'NMI', 'ari_kmeans': 'ARI', 'asw_label': 'ASW_ct', 'clisi': 'cLISI', 'bio_score': 'Bio',
         'total': 'Total', 'one_minus_foscttm': '1-FOSCTTM', 'modality_ilisi': 'iLISI_mod', 'kbet_joint_donor': 'kBET_pub'}


def load(tag):
    fs = sorted(glob.glob(os.path.join(BB, tag, 'rows', '*.csv')))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def order(df):
    g = df.index.get_level_values('group') if 'group' in df.index.names else df['group']
    key = [GROUP_ORDER.index(x) if x in GROUP_ORDER else 99 for x in g]
    return df.iloc[np.argsort(key, kind='stable')]


def per_target(df, key):
    """rows of one batch key: mean over replicates and sources per (target, method, modality)"""
    d = df[df.batch_key == key]
    cols = [c for c in BATCH + BIO + ['total'] + XM if c in d]
    return d.groupby(['target', 'group', 'method', 'modality'])[cols].mean().reset_index()


def wide(pt, metrics, targets):
    """mean over targets; columns <metric> RNA / ATAC (+ cross-modal metrics once)"""
    d = pt[pt.target.isin(targets)]
    n = d.groupby(['group', 'method']).target.nunique().rename('n_targets')
    m = d.groupby(['group', 'method', 'modality'])[metrics].mean().unstack('modality')
    m.columns = [f'{SHORT[a]} {b.upper()}' for a, b in m.columns]
    cols = [f'{SHORT[a]} {b}' for a in metrics for b in ['RNA', 'ATAC'] if f'{SHORT[a]} {b}' in m.columns]
    out = m[cols]
    x = d[d.modality == 'rna'].groupby(['group', 'method'])[[c for c in XM if c in d]].mean()
    x.columns = [SHORT[c] for c in x.columns]
    return order(out.join(x).join(n))


def md(df, title, note=''):
    return [f'## {title}', '', note, '', df.round(3).to_markdown(), ''] if len(df) else []


def main():
    lines = ['# Theme H: batch effects (scib-metrics, within modality)', '',
             'Batch: ASW_b = silhouette batch, iLISI, kBET (per cell type), GC = graph connectivity, PCR = PCR comparison (vs unintegrated '
             'PCA / LSI), Batch = mean of the 5. Bio: Iso = isolated labels, KMeans NMI / ARI, ASW_ct = silhouette label, cLISI, Bio = mean. '
             'Total = 0.4 Batch + 0.6 Bio (scib). 1-FOSCTTM, iLISI_mod (modality mixing, joint embedding) for reference. No min-max scaling. '
             'Mean over replicates and sources per target, then over targets. Higher is better for every column.', '']
    nat = load('native')
    if len(nat):
        paired = [t for t in nat.target.unique() if t != 'MDD']
        pt = per_target(nat, 'donor')
        t1 = wide(pt, ['batch_score', 'bio_score', 'total', 'kbet', 'ilisi', 'asw_batch', 'pcr_comparison'], paired)
        lines += md(t1, f'Paired targets (n = {len(paired)}), batch = donor')
        t1.to_csv(os.path.join(BB, 'summary_paired_donor.csv'))
        t1b = wide(pt, ['isolated_labels', 'nmi_kmeans', 'ari_kmeans', 'asw_label', 'clisi', 'graph_conn'], paired)
        lines += md(t1b, 'Paired targets, bio-conservation metrics and graph connectivity')
        if (nat.target == 'MDD').any():
            for key in ['techbatch', 'chemistry', 'donor']:
                ptm = per_target(nat, key)
                if len(ptm[ptm.target == 'MDD']):
                    mets = ['batch_score', 'kbet', 'ilisi', 'asw_batch', 'pcr_comparison'] + (['bio_score', 'total'] if key == 'techbatch' else [])
                    t2 = wide(ptm, mets, ['MDD'])
                    lines += md(t2, f'MDD, batch = {key}', {'techbatch': 'sequencing batch (RNA 12, ATAC 11); primary key (bio metrics here)',
                                                             'chemistry': '10x v2 vs v3 (RNA only)', 'donor': 'donor'}[key])
                    t2.to_csv(os.path.join(BB, f'summary_mdd_{key}.csv'))
    syn = []
    for L in range(4):
        d = load(f'synb{L}')
        if len(d):
            d['level'] = L
            syn.append(d)
    if syn:
        s = pd.concat(syn, ignore_index=True)
        s = s[s.batch_key == 'synbatch']
        cols = ['batch_score', 'kbet', 'ilisi', 'asw_batch', 'pcr_comparison', 'bio_score', 'nmi_kmeans', 'ari_kmeans', 'total'] + XM
        cols = [c for c in cols if c in s]
        g = s.groupby(['level', 'target', 'group', 'method', 'modality'])[cols].mean().reset_index()
        g = g.groupby(['level', 'target', 'group', 'method'])[cols].mean().reset_index()  # mean of the two modalities
        out = g.groupby(['group', 'method', 'level'])[cols].mean().unstack('level')
        out.columns = [f'{SHORT[a]} L{b}' for a, b in out.columns]
        for mset, title in [(['batch_score', 'kbet'], 'batch removal (synthetic batch; mean of RNA and ATAC)'),
                            (['bio_score', 'one_minus_foscttm', 'modality_ilisi'], 'bio conservation, pairing and modality mixing')]:
            cc = [c for c in out.columns if any(c.startswith(SHORT[m] + ' ') for m in mset)]
            lines += md(order(out[cc]), f'Synthetic technical batches (L0-L3), {title}',
                        'L1 s 0.3 d 0.7, L2 s 0.6 d 0.5, L3 s 1.0 d 0.3 (capture sd s, depth d of batch B1); targets: '
                        + ', '.join(sorted(s.target.unique())))
        out.to_csv(os.path.join(BB, 'summary_synthetic.csv'))
    open(os.path.join(BB, 'summary.md'), 'w').write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
