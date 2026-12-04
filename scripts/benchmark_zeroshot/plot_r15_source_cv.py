"""
R1.5 (stability across source-target combinations; canvas note clipfamily-si-r4, 2026-12-02): SI figures of the sensitivity of CLIP,
KD-CLIP and ECLARE to the source / teacher dataset, on the paired targets of the native benchmark (pairing hidden; Fig. 2 model,
no dropout, LOSO consensus OT; eval with dropout off).
  CLIP     = the CLIP teacher trained on one source, applied zero-shot to the target (method clip_teacher; 4 x 3 source -> target cells)
  KD-CLIP  = student trained on the target with that one teacher (kdclip_p0; same cells)
  ECLARE   = student trained on the target with the three other datasets as teachers (eclare_p0l; one cell per target, source 'all')
  3 replicates per cell (different evaluation split / seed).
Statistics (paired targets, and MDD for iLISI / NMI / ARI in the CSV):
  mean            mean over the 3 replicates of a cell
  rep_cv          replicate CV of a cell = SD / mean over its 3 replicates (n = 3: a coarse estimate)
  between_cv      per method x target: CV over the 3 source cells of their replicate means (spread due to the source choice; includes
                  the replicate noise of the means, about rep SD / sqrt(3))
  rep_cv_target   per method x target: mean replicate CV of its cells (ECLARE: its single cell)
Figures (no titles / stamps; caption gives the definitions):
  r15_source_cv_heatmaps   rows = metrics; left block = CLIP (source x target), right block = KD-CLIP (teacher x target) with the
                           ECLARE row (all three other datasets as teachers) below a white separator; colour = mean (one sequential map per metric,
                           shared by the three methods), text = mean and replicate CV (%); grey = source = target
  r15_source_cv_summary    rows = metrics, columns = methods; x = target; filled = between-source CV, open = replicate CV
  r15_source_cv_values.csv every cell and target statistic
  python plot_r15_source_cv.py [--id 08111004]
"""
import os
import sys
from argparse import ArgumentParser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from io_utils import OUTPATH, DATASETS

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6, 'pdf.fonttype': 42, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6})
METHODS = [('CLIP', 'clip_teacher'), ('KD-CLIP', 'kdclip_p0'), ('ECLARE', 'eclare_p0l')]
METRICS = {'1-FOSCTTM': '1 - foscttm', 'iLISI': 'ilisis', 'NMI': 'nmi', 'ARI': 'ari'}
CMAPS = {'1-FOSCTTM': 'Blues', 'iLISI': 'Purples', 'NMI': 'Greens', 'ARI': 'Oranges'}  # one hue per metric, light -> dark
SHORT = {'DLPFC_Anderson': 'Anderson', 'Midbrain_Adams': 'Adams', 'DLPFC_Ma': 'Ma', 'PFC_Zhu': 'Zhu', 'MDD': 'MDD'}


def stats(df):
    rows, trows = [], []
    for lab, m in METHODS:
        d = df[df.method == m]
        for (src, tgt), g in d.groupby(['source', 'target']):
            for name, col in METRICS.items():
                v = g[col].dropna().values
                if len(v) == 0:
                    continue
                mu, sd = v.mean(), v.std(ddof=1) if len(v) > 1 else np.nan
                rows.append(dict(method=lab, source=src, target=tgt, metric=name, n_rep=len(v), mean=mu, sd=sd,
                                 rep_cv=sd / mu if mu > 0 else np.nan))
    c = pd.DataFrame(rows)
    for (lab, tgt, name), g in c.groupby(['method', 'target', 'metric']):
        bm = g['mean'].values
        trows.append(dict(method=lab, target=tgt, metric=name, n_sources=len(g),
                          between_sd=bm.std(ddof=1) if len(bm) > 1 else np.nan,
                          between_cv=bm.std(ddof=1) / bm.mean() if len(bm) > 1 and bm.mean() > 0 else np.nan,
                          rep_cv_target=g['rep_cv'].mean(), mean_target=bm.mean()))
    return c, pd.DataFrame(trows)


def heatmaps(c, path):
    """per metric (rows): CLIP block (source x target) and student block (KD-CLIP teacher x target, then the ECLARE row below a gap);
    equal cell sizes; colour = mean (shared scale per metric), text = mean and replicate CV (%)"""
    tg = DATASETS
    nrow, cell = len(METRICS), 0.34
    fig = plt.figure(figsize=(2 * len(tg) * cell + 2.4, nrow * (5 * cell + 0.45) + 0.5))
    gs = GridSpec(nrow, 3, figure=fig, width_ratios=[len(tg), len(tg), 0.22], wspace=0.58, hspace=0.22,
                  left=0.17, right=0.90, top=0.95, bottom=0.03)
    rows_lab = {'CLIP': [SHORT[t] for t in tg], 'KD-CLIP': [SHORT[t] for t in tg] + ['ECLARE']}
    for r, name in enumerate(METRICS):
        cm = c[c.metric == name]
        vmin, vmax = cm['mean'].min(), cm['mean'].max()
        cmap = plt.get_cmap(CMAPS[name])
        for k, blk in enumerate(['CLIP', 'KD-CLIP']):
            ax = fig.add_subplot(gs[r, k])
            M = np.full((5, len(tg)), np.nan); CV = M.copy()
            src_rows = [(i, blk, s_) for i, s_ in enumerate(tg)] + ([(4, 'ECLARE', 'all')] if blk == 'KD-CLIP' else [])
            for i, meth, s_ in src_rows:
                d = cm[(cm.method == meth) & (cm.source == s_)]
                for j, t in enumerate(tg):
                    z = d[d.target == t]
                    if len(z):
                        M[i, j] = z['mean'].iloc[0]; CV[i, j] = z['rep_cv'].iloc[0]
            im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=vmin, vmax=vmax, aspect='equal', interpolation='nearest')
            for i, meth, s_ in src_rows:
                for j, t in enumerate(tg):
                    if np.isfinite(M[i, j]):
                        dark = (M[i, j] - vmin) / max(vmax - vmin, 1e-9) > 0.6
                        ax.text(j, i - 0.13, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=6.8, color='white' if dark else '#1a1a1a')
                        ax.text(j, i + 0.24, f'{100 * CV[i, j]:.0f}%', ha='center', va='center', fontsize=5.6,
                                color='white' if dark else '#4d4d4d')
                    else:   # diagonal: source = target
                        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor='#ededed', edgecolor='none'))
            for s_ in ax.spines.values():
                s_.set_visible(False)
            if blk == 'KD-CLIP':   # separator between the single-teacher rows and the ECLARE row
                ax.axhline(3.5, color='white', lw=4, solid_capstyle='butt')
            ax.set_xlim(-0.5, len(tg) - 0.5); ax.set_ylim(4.5, -0.5)
            ax.set_xticks(range(len(tg))); ax.set_yticks(range(len(rows_lab[blk])))
            ax.xaxis.tick_top(); ax.xaxis.set_label_position('top')   # target names as column headers (same cell size in both blocks)
            ax.set_xticklabels([SHORT[t] for t in tg], rotation=35, ha='left', rotation_mode='anchor', fontsize=7)
            ax.set_yticklabels(rows_lab[blk], fontsize=7); ax.tick_params(length=0, pad=2)
            if r == 0:
                ax.set_title({'CLIP': 'CLIP (zero-shot)\ntarget', 'KD-CLIP': 'KD-CLIP and ECLARE\ntarget'}[blk], fontsize=8.5, pad=4)
            if k == 0:
                ax.set_ylabel(f'{name}\nsource / teacher', fontsize=8)
        cax = fig.add_subplot(gs[r, 2]); cb = fig.colorbar(im, cax=cax); cb.ax.tick_params(labelsize=6.5, length=2)
        cb.set_label(f'mean {name}', fontsize=7); cb.outline.set_linewidth(0.5)
    for ext in ['png', 'pdf']:
        fig.savefig(f'{path}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def summary(t, path):
    tg = DATASETS
    fig, axes = plt.subplots(len(METRICS), len(METHODS), figsize=(6.6, 7.2), sharey='row', constrained_layout=True)
    for r, name in enumerate(METRICS):
        for k, (lab, _) in enumerate(METHODS):
            ax = axes[r, k]; d = t[(t.metric == name) & (t.method == lab)].set_index('target')
            x = np.arange(len(tg))
            rep = [100 * d.loc[g, 'rep_cv_target'] if g in d.index else np.nan for g in tg]
            ax.scatter(x, rep, s=30, facecolors='white', edgecolors='#262626', linewidths=1.0, zorder=3, label='replicate CV (seeds, n = 3)')
            if lab != 'ECLARE':
                btw = [100 * d.loc[g, 'between_cv'] if g in d.index else np.nan for g in tg]
                ax.vlines(x, np.minimum(rep, btw), np.maximum(rep, btw), color='#9e9e9e', lw=0.8, zorder=2)
                ax.scatter(x, btw, s=30, c='#262626', zorder=4, label='between-source CV (3 sources)')
            ax.set_xticks(x); ax.set_xticklabels([SHORT[g] for g in tg] if r == len(METRICS) - 1 else [])
            ax.set_xlim(-0.5, len(tg) - 0.5); ax.set_ylim(bottom=0)
            ax.grid(axis='y', color='#ececec', lw=0.5); ax.set_axisbelow(True)
            for s_ in ['top', 'right']:
                ax.spines[s_].set_visible(False)
            if r == 0:
                ax.set_title(lab, fontsize=9)
            if k == 0:
                ax.set_ylabel(f'{name}\nCV (%)')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8)
    for ext in ['png', 'pdf']:
        fig.savefig(f'{path}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    p = ArgumentParser(); p.add_argument('--id', default='08111004'); a = p.parse_args()
    bench = os.path.join(OUTPATH, f'native_benchmark_{a.id}'); out = os.path.join(bench, 'figures')
    df = pd.read_csv(os.path.join(bench, 'metrics_long.csv'))
    df = df[(df.kind == 'target') & (df.benchmark == 'native') & df.method.isin([m for _, m in METHODS])]
    c, t = stats(df)
    pd.concat([c.assign(level='cell'), t.assign(level='target')]).to_csv(os.path.join(out, 'r15_source_cv_values.csv'), index=False)
    paired_c, paired_t = c[c.target != 'MDD'], t[t.target != 'MDD']
    heatmaps(paired_c, os.path.join(out, 'r15_source_cv_heatmaps'))
    summary(paired_t, os.path.join(out, 'r15_source_cv_summary'))
    pd.set_option('display.width', 200)
    s = paired_t.groupby(['metric', 'method'])[['between_cv', 'rep_cv_target', 'mean_target']].mean()
    s['ratio'] = s.between_cv / s.rep_cv_target
    print((s * [100, 100, 1, 1]).round(2).to_string())
    print('written to', out)
