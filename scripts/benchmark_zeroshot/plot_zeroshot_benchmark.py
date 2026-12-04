"""
Figures of the zero-shot benchmark (eclare_env), in the style of Fig. 2a (light gray boxes, points colored by target dataset with Dark2).
All markers are circles (user, canvas 2026-12-02: colour only, as in the published Fig. 2). Writes into <bench>/figures/:
  fig2a_candidate.{pdf,png}   main benchmark (diagonal methods + CLIP), zero-shot target metrics
  (MOJITOO, a vertical method, is in fig2a_candidate after a dashed separator)
  si_transfer_gap.{pdf,png}   held-out source (in-distribution) vs zero-shot target, per method
  python plot_zeroshot_benchmark.py --id <ID> [--exclude scdart --tag _noscdart]
"""
import os
import sys
from argparse import ArgumentParser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from io_utils import OUTPATH, DATASETS
from summarize_benchmark import MAIN, SI, LABELS, METRICS
LABELS = {**LABELS, 'mojitoo': 'MOJITOO', 'seurat_bridge': 'Seurat'}  # figure ticks (vertical / v5 in the caption)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

COLORS = dict(zip(DATASETS, plt.get_cmap('Dark2').colors[:4]))  # same assignment by position as post_hoc_utils.combined_plot
MARKERS = dict.fromkeys(DATASETS, 'o')  # 2026-12-02: colour only, all circles (was o/s/^/D)
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42})


def panel(ax, d, methods, col, ylabel, sep_after=None):
    rng = np.random.default_rng(0)
    data = [d[(d.method == m)][col].dropna().values for m in methods]
    ax.boxplot(data, positions=range(len(methods)), widths=0.6, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor='#e6e6e6', edgecolor='#8c8c8c', linewidth=0.6), medianprops=dict(color='#202020', linewidth=1.2, zorder=5),
               whiskerprops=dict(color='#8c8c8c', linewidth=0.6), capprops=dict(color='#8c8c8c', linewidth=0.6))
    for i, m in enumerate(methods):
        dm = d[d.method == m]
        for t in DATASETS:
            y = dm[dm.target == t][col].dropna().values
            ax.scatter(i + rng.uniform(-0.22, 0.22, len(y)), y, s=12, c=[COLORS[t]], marker=MARKERS[t], alpha=0.3, linewidths=0, zorder=3)
    if sep_after is not None:
        ax.axvline(sep_after + 0.5, color='#8c8c8c', linestyle='--', linewidth=0.6)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([LABELS[m] for m in methods], rotation=90, ha='center')
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', color='#ececec', linewidth=0.5)
    ax.set_axisbelow(True)


def legend(fig):
    handles = [Line2D([], [], marker=MARKERS[t], color=COLORS[t], linestyle='', markersize=5, label=t) for t in DATASETS]
    fig.legend(handles=handles, title='Target dataset', loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))


def metric_row(d, methods, path, sep_after=None):
    fig, axs = plt.subplots(1, len(METRICS), figsize=(2.0 * len(METRICS), 2.8), constrained_layout=True)
    for ax, (name, col) in zip(axs, METRICS.items()):
        panel(ax, d, methods, col, name, sep_after)
    legend(fig)
    for ext in ['pdf', 'png']:
        fig.savefig(f'{path}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--id', required=True)
    parser.add_argument('--exclude', nargs='*', default=[], help='methods to leave out (e.g. scdart)')
    parser.add_argument('--tag', default='', help='suffix of the figure files (e.g. _noscdart)')
    args = parser.parse_args()
    bench = os.path.join(OUTPATH, f'zeroshot_benchmark_{args.id}')
    outdir = os.path.join(bench, 'figures')
    os.makedirs(outdir, exist_ok=True)
    df = pd.read_csv(os.path.join(bench, 'metrics_long.csv'))
    present = set(df.method)
    main = [m for m in MAIN if m in present and m not in args.exclude]
    si = [m for m in SI if m in present and m not in args.exclude]
    target = df[df.kind == 'target']

    ## Fig. 2a: diagonal / cross-modal methods, then the vertical method (MOJITOO) after a dashed separator (user decision 2026-11-08)
    metric_row(target, main + si, os.path.join(outdir, 'fig2a_candidate' + args.tag), sep_after=len(main) - 1 if si else None)

    ## transfer gap: held-out source (top row) vs zero-shot target (bottom row)
    cols = {'1-FOSCTTM': '1 - foscttm', 'iLISI': 'ilisis', 'NMI': 'nmi'}
    fig, axs = plt.subplots(2, len(cols), figsize=(2.2 * len(cols), 5.0), constrained_layout=True, sharey='col')
    for j, (name, col) in enumerate(cols.items()):
        panel(axs[0, j], df[df.kind == 'source'], main + si, col, f'{name}\n(held-out source)', len(main) - 1 if si else None)
        panel(axs[1, j], target, main + si, col, f'{name}\n(zero-shot target)', len(main) - 1 if si else None)
    legend(fig)
    for ext in ['pdf', 'png']:
        fig.savefig(os.path.join(outdir, f'si_transfer_gap{args.tag}.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'figures written to {outdir}')
