"""
batch effects figures (internal report; SI candidates) from scib_eval rows:
  synthetic_dose_response.png  1-FOSCTTM, bio conservation and batch removal (synthetic batch) vs technical-batch strength L0-L3,
                               mean of DLPFC_Anderson and Midbrain_Adams (replicate 0), one line per method
  mdd_technical_batches.png    MDD: kBET with 10x chemistry (RNA), with sequencing batch (RNA, ATAC) and bio conservation, per method
                               (mean over replicates and sources)
Palette: the validated categorical reference palette (dataviz skill, references/palette.md), slots in fixed order.
2026-12-02 (canvas notes batch-metrics / batch-synth): '+ batch overlap' renamed '+ batch MMD loss' (MMD penalty between technical batches
within each modality, weight 3); synthetic panels carry their metric as the y-axis label (no panel titles); synthetic_dose_response =
ECLARE with LOSO teacher weights (the Fig. 2 rule; written once the L1-L3 LOSO rows exist, run_synthetic_loso.sh),
synthetic_dose_response_uniform = the earlier uniform-weight version.
  python plot_batch.py
"""
import os
import sys
import glob

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from io_utils import OUTPATH

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BB = os.path.join(OUTPATH, 'batch_benchmark')
FIG = os.path.join(BB, 'figures')
SLOTS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
TEXT, TEXT2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2, 'ytick.color': TEXT2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': SURF, 'axes.facecolor': SURF,
                     'savefig.facecolor': SURF, 'axes.titlesize': 10, 'axes.titleweight': 'bold', 'legend.frameon': False})

SYN_UNIFORM = [('ECLARE, new regime, consensus OT', 'ECLARE (uniform teacher weights)'),
               ('ECLARE, new regime, consensus OT + batch MMD 3', 'ECLARE (uniform) + batch MMD loss')]
SYN_LOSO = [('ECLARE, new regime, LOSO consensus OT', 'ECLARE'),
            ('ECLARE, new regime, LOSO consensus OT + batch MMD 3', 'ECLARE + batch MMD loss')]
SYN_OTHERS = [('KD-CLIP, new regime', 'KD-CLIP'),
              ('CLIP (teacher, zero-shot)', 'CLIP (zero-shot)'),
              ('GLUE', 'GLUE'),
              ('GLUE + batch (use_batch)', 'GLUE + batch'),
              ('Harmony (RNA + gene activity; modality + batch)', 'Harmony (gene activity)')]
SYN_METHODS = SYN_UNIFORM + SYN_OTHERS


def load(tag):
    fs = sorted(glob.glob(os.path.join(BB, tag, 'rows', '*.csv')))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def synthetic(weights='uniform'):
    methods = (SYN_LOSO if weights == 'loso' else SYN_UNIFORM) + SYN_OTHERS
    parts = []
    for L in range(4):
        d = load(f'synb{L}')
        if len(d):
            d['level'] = L; parts.append(d)
    if not parts:
        return
    s = pd.concat(parts, ignore_index=True)
    s = s[s.batch_key == 'synbatch']
    ## L0 rows of batch-corrected variants do not exist (trained with donor labels): the base method stands in at L0
    m = s.groupby(['level', 'target', 'method', 'modality'])[['batch_score', 'bio_score', 'kbet', 'one_minus_foscttm']].mean().reset_index()
    m = m.groupby(['level', 'target', 'method'])[['batch_score', 'bio_score', 'kbet', 'one_minus_foscttm']].mean().reset_index()
    g = m.groupby(['level', 'method'])[['batch_score', 'bio_score', 'kbet', 'one_minus_foscttm']].mean()
    if weights == 'loso' and not all((L, methods[0][0]) in g.index for L in range(1, 4)):
        print('synthetic: LOSO rows missing for some of L1-L3 (run_synthetic_loso.sh); synthetic_dose_response not written'); return
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True)
    panels = [('one_minus_foscttm', '1-FOSCTTM\n(RNA-ATAC pairing of the same nuclei)', (0.70, 0.95)),
              ('bio_score', 'bio conservation (scib)', (0.50, 0.75)),
              ('kbet', 'kBET acceptance, synthetic batch\n(higher = batches mixed)', (0.0, 1.0))]
    for ax, (col, title, ylim) in zip(axes, panels):
        ax.set_ylim(*ylim)
        for k, (meth, lab) in enumerate(methods):
            ys = []
            for L in range(4):
                key = (L, meth) if (L, meth) in g.index else ((L, meth.split(' + ')[0]) if L == 0 and ' + ' in meth else None)
                ys.append(g.loc[key, col] if key is not None and key in g.index else np.nan)
            ax.plot(range(4), ys, '-o', color=SLOTS[k], lw=2, ms=6, label=lab, mec=SURF, mew=1.5)
        ax.set_ylabel(title, color=TEXT)
        ax.set_xticks(range(4)); ax.set_xticklabels(['L0\nnone', 'L1', 'L2', 'L3\nstrong'])
        ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
    axes[0].set_xlabel('technical batch strength'); axes[1].set_xlabel('technical batch strength'); axes[2].set_xlabel('technical batch strength')
    for ax, s in zip(axes, 'ABC'):   # 2026-12-04 (user): panel letters, uppercase (Cell Press)
        ax.text(-0.22, 1.02, s, transform=ax.transAxes, fontsize=11, fontweight='bold', va='bottom', ha='left', color=TEXT)
    axes[2].legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), labelcolor=TEXT)
    ## no titles (2026-11-28; caption carries the design; metrics on the y axes since 2026-12-02); PNG and PDF
    name = 'synthetic_dose_response' + ('' if weights == 'loso' else '_uniform')
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(FIG, f'{name}.{ext}'), dpi=300)
    g.round(3).to_csv(os.path.join(FIG, f'{name}.csv'))


GROUP_COLOR = {'reference': SLOTS[3], 'CLIP': SLOTS[2], 'KD-CLIP': SLOTS[1], 'ECLARE': SLOTS[0], 'baseline': SLOTS[6], 'batch-aware baseline': SLOTS[4]}
GROUP_LABEL = {'reference': 'unintegrated (+ Harmony)', 'CLIP': 'CLIP', 'KD-CLIP': 'KD-CLIP', 'ECLARE': 'ECLARE', 'baseline': 'baselines',
               'batch-aware baseline': 'baselines with batch correction'}


def mdd():
    d = load('native')
    d = d[d.target == 'MDD']
    if not len(d):
        return
    cols = {'chemistry': ('kbet', 'rna'), 'techbatch_rna': ('kbet', 'rna'), 'techbatch_atac': ('kbet', 'atac')}
    t = {}
    t['kBET\n10x chemistry (RNA)'] = d[(d.batch_key == 'chemistry') & (d.modality == 'rna')].groupby(['group', 'method']).kbet.mean()
    t['kBET\nsequencing batch (RNA)'] = d[(d.batch_key == 'techbatch') & (d.modality == 'rna')].groupby(['group', 'method']).kbet.mean()
    t['kBET\nsequencing batch (ATAC)'] = d[(d.batch_key == 'techbatch') & (d.modality == 'atac')].groupby(['group', 'method']).kbet.mean()
    t['Bio conservation\n(scib; RNA, ATAC mean)'] = d[d.primary_key].groupby(['group', 'method']).bio_score.mean()
    T = pd.DataFrame(t).dropna(subset=['kBET\n10x chemistry (RNA)'])
    T = T[~T.index.get_level_values('method').str.contains('scDART')]
    order = ['reference', 'baseline', 'batch-aware baseline', 'CLIP', 'KD-CLIP', 'ECLARE']
    T = T.reset_index()
    T['g'] = T['group'].map({g: i for i, g in enumerate(order)})
    T = T.sort_values(['g', 'kBET\n10x chemistry (RNA)']).reset_index(drop=True)
    fig, axes = plt.subplots(1, 4, figsize=(13, 0.28 * len(T) + 1.9), sharey=True, constrained_layout=True)
    y = np.arange(len(T))
    post = (T['method'].str.endswith('+ Harmony') | T['method'].str.startswith('raw + Harmony')).values  # post-hoc Harmony: hollow markers
    for ax, col in zip(axes, [c for c in t]):
        cs = [GROUP_COLOR[g] for g in T['group']]
        ax.scatter(T[col][~post], y[~post], s=40, c=[c for c, p in zip(cs, post) if not p], edgecolors=SURF, linewidths=1.2, zorder=3)
        ax.scatter(T[col][post], y[post], s=40, facecolors=SURF, edgecolors=[c for c, p in zip(cs, post) if p], linewidths=1.8, zorder=3)
        ax.set_title(col, loc='left', color=TEXT)
        ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_xlim(0, 1)
    axes[0].set_yticks(y); axes[0].set_yticklabels(T['method'], color=TEXT); axes[0].invert_yaxis()
    handles = [plt.Line2D([], [], marker='o', ls='', color=GROUP_COLOR[g], label=GROUP_LABEL[g], ms=7) for g in order if g in set(T['group'])]
    handles.append(plt.Line2D([], [], marker='o', ls='', markerfacecolor=SURF, markeredgecolor=TEXT2, mew=1.8, label='+ post-hoc Harmony', ms=7))
    fig.legend(handles=handles, loc='outside lower center', ncol=len(handles), labelcolor=TEXT)
    fig.suptitle('MDD: technical batch removal and bio conservation (scib-metrics, within modality; higher is better)', x=0.01, ha='left', color=TEXT, fontsize=10)
    fig.savefig(os.path.join(FIG, 'mdd_technical_batches.png'), dpi=200)
    T.drop(columns='g').round(3).to_csv(os.path.join(FIG, 'mdd_technical_batches.csv'), index=False)


## SI figure (supfig:batch; 2026-11-28): Fig. 2 model rows only, paired targets (donors) and MDD (technical batches); no titles
SI_ROWS = [  # (scib method name, its post-hoc Harmony row, display label, group); scDART omitted (near-chance clustering)
    ('raw (PCA / LSI)', 'raw + Harmony (per modality)', 'unintegrated (PCA / LSI)', 'reference'),
    ('GLUE', 'GLUE + Harmony', 'GLUE', 'baseline'), ('multiVI', 'multiVI + Harmony', 'multiVI', 'baseline'),
    ('Cobolt', 'Cobolt + Harmony', 'Cobolt', 'baseline'), ('Seurat bridge', 'Seurat bridge + Harmony', 'Seurat v5 bridge', 'baseline'),
    ('scJoint (label-supervised)', 'scJoint (label-supervised) + Harmony', 'scJoint', 'baseline'),
    ('scCross', 'scCross + Harmony', 'scCross', 'baseline'),
    ('GLUE + batch (use_batch)', 'GLUE + batch (use_batch) + Harmony', 'GLUE, batch decoders', 'batch-aware baseline'),
    ('multiVI + batch covariate', 'multiVI + batch covariate + Harmony', 'multiVI, batch covariate', 'batch-aware baseline'),
    ('Harmony (RNA + gene activity; modality + batch)', None, 'Harmony (RNA, gene activity)', 'batch-aware baseline'),
    ('CLIP (teacher, zero-shot)', 'CLIP (teacher, zero-shot) + Harmony', 'CLIP', 'CLIP'),
    ('KD-CLIP, new regime', 'KD-CLIP, new regime + Harmony', 'KD-CLIP', 'KD-CLIP'),
    ('KD-CLIP, new regime + batch MMD 3', 'KD-CLIP, new regime + batch MMD 3 + Harmony', 'KD-CLIP + batch MMD loss', 'KD-CLIP'),
    ('ECLARE, new regime, LOSO consensus OT', 'ECLARE, new regime, LOSO consensus OT + Harmony', 'ECLARE', 'ECLARE'),
    ('ECLARE, new regime, LOSO consensus OT + batch MMD 3', 'ECLARE, new regime, LOSO consensus OT + batch MMD 3 + Harmony',
     'ECLARE + batch MMD loss', 'ECLARE')]


def si_batch():
    d = load('native')
    if not len(d):
        return
    paired = d[d.target != 'MDD']; m = d[d.target == 'MDD']
    ## per (target, rep, method): mean over sources first (single-source models), then over targets and replicates
    def col(x, key, mod, metric):
        x = x[(x.batch_key == key) & (x.modality.isin(mod))]
        return x.groupby(['target', 'rep', 'method'])[metric].mean().groupby('method').mean()
    blocks = {
        'a': [('kBET, donor\n(RNA)', col(paired, 'donor', ['rna'], 'kbet')),
              ('kBET, donor\n(ATAC)', col(paired, 'donor', ['atac'], 'kbet')),
              ('batch removal\n(scib, RNA and ATAC)', col(paired, 'donor', ['rna', 'atac'], 'batch_score')),
              ('bio conservation\n(scib, RNA and ATAC)', col(paired, 'donor', ['rna', 'atac'], 'bio_score'))],
        'b': [('kBET, 10x chemistry\n(RNA)', col(m, 'chemistry', ['rna'], 'kbet')),
              ('kBET, sequencing batch\n(RNA)', col(m, 'techbatch', ['rna'], 'kbet')),
              ('kBET, sequencing batch\n(ATAC)', col(m, 'techbatch', ['atac'], 'kbet')),
              ('bio conservation\n(scib, RNA and ATAC)', col(m, 'techbatch', ['rna', 'atac'], 'bio_score'))]}
    rows = [r for r in SI_ROWS if any(r[0] in s.index for b in blocks.values() for _, s in b)]
    n = len(rows); y = np.arange(n)
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 2 * (0.24 * n + 0.9)), sharey=True, constrained_layout=True)
    table = []
    for r_, (letter, cols) in enumerate(blocks.items()):
        for c_, (lab, s) in enumerate(cols):
            ax = axes[r_, c_]
            for i, (meth, hmeth, lab_, g) in enumerate(rows):
                v, h = s.get(meth, np.nan), (s.get(hmeth, np.nan) if hmeth else np.nan)
                if not np.isnan(v) and not np.isnan(h):
                    ax.plot([v, h], [i, i], color=GROUP_COLOR[g], lw=1.0, alpha=0.5, zorder=2)
                if not np.isnan(v):
                    ax.scatter(v, i, s=34, c=GROUP_COLOR[g], edgecolors=SURF, linewidths=1.0, zorder=3)
                if not np.isnan(h):
                    ax.scatter(h, i, s=34, facecolors=SURF, edgecolors=GROUP_COLOR[g], linewidths=1.6, zorder=4)
                table.append(dict(block=letter, metric=lab.replace('\n', ' '), method=lab_, value=v, harmony=h))
            ax.set_xlim(0, 1); ax.set_xlabel(lab, fontsize=8)
            ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True)
            for i in range(1, n):
                if rows[i][3] != rows[i - 1][3]:
                    ax.axhline(i - 0.5, color=GRID, lw=0.6)
        axes[r_, 0].text(-0.02, 1.02, letter.upper(), transform=axes[r_, 0].transAxes, fontsize=11, fontweight='bold', ha='right', va='bottom')
    for r_ in range(2):
        axes[r_, 0].set_yticks(y); axes[r_, 0].set_yticklabels([r[2] for r in rows], color=TEXT)
    axes[0, 0].invert_yaxis()
    order = ['reference', 'baseline', 'batch-aware baseline', 'CLIP', 'KD-CLIP', 'ECLARE']
    lab_g = dict(GROUP_LABEL, reference='unintegrated')
    handles = [plt.Line2D([], [], marker='o', ls='', color=GROUP_COLOR[g], label=lab_g[g], ms=6) for g in order]
    handles.append(plt.Line2D([], [], marker='o', ls='', markerfacecolor=SURF, markeredgecolor=TEXT2, mew=1.6, label='+ post hoc Harmony', ms=6))
    fig.legend(handles=handles, loc='outside lower center', ncol=len(handles), labelcolor=TEXT, fontsize=8)
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(FIG, f'batch_metrics.{ext}'), dpi=300)
    t = pd.DataFrame(table)
    t.pivot_table(index=['block', 'method'], columns='metric', values=['value', 'harmony'], sort=False).round(3).to_csv(
        os.path.join(FIG, 'batch_metrics.csv'))


if __name__ == '__main__':
    os.makedirs(FIG, exist_ok=True)
    synthetic('uniform'); synthetic('loso')
    mdd()
    si_batch()
    print('figures in', FIG)
