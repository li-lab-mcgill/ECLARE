"""
Figures of the native-protocol benchmarks (eclare_env), in the style of Fig. 2a (light gray boxes; points colored by dataset with Dark2 and
shape-coded as secondary encoding, since two Dark2 colors are close for protanopes). Reads <bench>/metrics_long.csv (summarize_native.py)
and writes into <bench>/figures/:
  native_paired.{pdf,png}   Exp 1: per-leaf target metrics, points colored by target; reused Fig. 2a methods after a dashed separator
  native_mdd.{pdf,png}      Exp 2: MDD metrics; points of single-teacher / single-source methods colored by source dataset, others gray
  native_vs_zeroshot.{pdf,png}  Exp 3: per method and target, Fig. 2a zero-shot mean -> native mean (paired targets)
  python plot_native_benchmark.py --id <ID>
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
from matplotlib.lines import Line2D

COLORS = dict(zip(DATASETS, plt.get_cmap('Dark2').colors[:4]))  # same assignment as Fig. 2a
MARKERS = dict(zip(DATASETS, ['o', 's', '^', 'D']))
GRAY = '#7f7f7f'
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42})
LABELS = {'eclare': 'ECLARE', 'kdclip': 'KD-CLIP', 'glue': 'GLUE', 'multivi': 'multiVI', 'scdart': 'scDART', 'scjoint': 'scJoint†',
          'sccross': 'scCross*', 'cobolt': 'Cobolt*', 'seurat_bridge': 'Seurat v5 bridge*', 'pub_eclare': 'ECLARE', 'pub_kdclip': 'KD-CLIP',
          'pub_clip': 'CLIP (published)', 'clip': 'CLIP', 'scbutterfly': 'scButterfly', 'mojitoo': 'MOJITOO (vertical)'}
NAT_PAIRED = ['eclare', 'kdclip', 'glue', 'multivi', 'scdart', 'scjoint', 'sccross', 'cobolt', 'seurat_bridge']
REUSED = ['clip', 'scbutterfly', 'mojitoo']  # Fig. 2a (zero-shot, source-trained) runs
NAT_MDD = ['pub_eclare', 'pub_kdclip', 'glue', 'multivi', 'scdart', 'scjoint', 'sccross', 'cobolt', 'seurat_bridge', 'clip']
PAIRED_METRICS = {'1-FOSCTTM': '1 - foscttm', 'iLISI': 'ilisis', 'NMI': 'nmi', 'ARI': 'ari', 'ASW': 'clisis'}
MDD_METRICS = {'iLISI': 'ilisis', 'NMI': 'nmi', 'ARI': 'ari', 'ASW': 'clisis'}
NOTE = '* transductive (evaluation nuclei fitted, pairing hidden)   † label-supervised (target RNA labels)'


def panel(ax, groups, col, ylabel, color_by, sep_after=None):
    """groups: list of (label, DataFrame); points colored by the dataset in column color_by (gray if not a brain dataset)"""
    rng = np.random.default_rng(0)
    data = [g[col].dropna().values for _, g in groups]
    ax.boxplot(data, positions=range(len(groups)), widths=0.6, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor='#e6e6e6', edgecolor='#8c8c8c', linewidth=0.6), medianprops=dict(color='#404040', linewidth=1),
               whiskerprops=dict(color='#8c8c8c', linewidth=0.6), capprops=dict(color='#8c8c8c', linewidth=0.6))
    for i, (_, g) in enumerate(groups):
        for key, gg in g.groupby(color_by):
            y = gg[col].dropna().values
            c, mk = (COLORS[key], MARKERS[key]) if key in COLORS else (GRAY, 'o')
            ax.scatter(i + rng.uniform(-0.22, 0.22, len(y)), y, s=12, c=[c], marker=mk, linewidths=0.3, edgecolors='white', zorder=3)
    if sep_after is not None:
        ax.axvline(sep_after + 0.5, color='#8c8c8c', linestyle='--', linewidth=0.6)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([lab for lab, _ in groups], rotation=60, ha='right')
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', color='#ececec', linewidth=0.5)
    ax.set_axisbelow(True)


def legend(fig, title, extra_gray=None):
    handles = [Line2D([], [], marker=MARKERS[t], color=COLORS[t], linestyle='', markersize=5, label=t) for t in DATASETS]
    if extra_gray:
        handles.append(Line2D([], [], marker='o', color=GRAY, linestyle='', markersize=5, label=extra_gray))
    fig.legend(handles=handles, title=title, loc='lower center', ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 1.0))


def save(fig, path):
    for ext in ['pdf', 'png']:
        fig.savefig(f'{path}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--id', required=True)
    args = parser.parse_args()
    bench = os.path.join(OUTPATH, f'native_benchmark_{args.id}')
    outdir = os.path.join(bench, 'figures')
    os.makedirs(outdir, exist_ok=True)
    df = pd.read_csv(os.path.join(bench, 'metrics_long.csv'))
    df = df[df.kind == 'target']
    nat, zs = df[df.benchmark == 'native'], df[df.benchmark == 'zeroshot']

    ## ---------------------------------------------------------------- Exp 1
    p = nat[nat.target != 'MDD']
    groups = [(LABELS[m], p[p.method == m]) for m in NAT_PAIRED if (p.method == m).any()]
    n_native = len(groups)
    groups += [(LABELS[m], zs[zs.method == m]) for m in REUSED if (zs.method == m).any()]
    if n_native:
        fig, axs = plt.subplots(1, len(PAIRED_METRICS), figsize=(2.3 * len(PAIRED_METRICS), 3.0), constrained_layout=True)
        for ax, (name, col) in zip(axs, PAIRED_METRICS.items()):
            panel(ax, groups, col, name, 'target', sep_after=n_native - 1 if len(groups) > n_native else None)
        legend(fig, 'Target dataset')
        fig.text(0.5, -0.02, NOTE + '   right of dashed line: Fig. 2a runs (trained on a source dataset)', ha='center', va='top', fontsize=6.5, color='#404040')
        save(fig, os.path.join(outdir, 'native_paired'))

    ## ---------------------------------------------------------------- Exp 2
    q = nat[nat.target == 'MDD'].copy()
    q['color'] = q['source']
    groups = [(LABELS[m], q[q.method == m]) for m in NAT_MDD if (q.method == m).any()]
    if groups:
        fig, axs = plt.subplots(1, len(MDD_METRICS), figsize=(2.3 * len(MDD_METRICS), 3.0), constrained_layout=True)
        n_main = sum(1 for m in NAT_MDD[:-1] if (q.method == m).any())
        for ax, (name, col) in zip(axs, MDD_METRICS.items()):
            panel(ax, groups, col, name, 'color', sep_after=n_main - 1 if len(groups) > n_main else None)
        legend(fig, 'Teacher / source dataset', extra_gray='no single source')
        fig.text(0.5, -0.02, NOTE + '   ECLARE, KD-CLIP: published Fig. 2c models (inference mode)   right of dashed line: CLIP zero-shot',
                 ha='center', va='top', fontsize=6.5, color='#404040')
        save(fig, os.path.join(outdir, 'native_mdd'))

    ## ---------------------------------------------------------------- Exp 3: zero-shot -> native, per target
    pairs = [('eclare', 'clip'), ('kdclip', 'clip'), ('glue', 'glue'), ('multivi', 'multivi'), ('scdart', 'scdart'),
             ('scjoint', 'scjoint'), ('sccross', 'sccross'), ('seurat_bridge', 'seurat_bridge')]
    pairs = [(m, r) for m, r in pairs if (p.method == m).any() and (zs.method == r).any()]
    if pairs:
        cols = {'1-FOSCTTM': '1 - foscttm', 'iLISI': 'ilisis', 'NMI': 'nmi'}
        fig, axs = plt.subplots(1, len(cols), figsize=(2.6 * len(cols), 3.0), constrained_layout=True)
        for ax, (name, col) in zip(axs, cols.items()):
            for i, (m, r) in enumerate(pairs):
                a = zs[zs.method == r].groupby('target')[col].mean()
                b = p[p.method == m].groupby('target')[col].mean()
                for t in DATASETS:
                    if t in a.index and t in b.index:
                        x0, x1 = i - 0.18, i + 0.18
                        ax.plot([x0, x1], [a[t], b[t]], color=COLORS[t], linewidth=0.8, alpha=0.8)
                        ax.scatter([x0], [a[t]], s=14, facecolors='white', edgecolors=[COLORS[t]], marker=MARKERS[t], linewidths=0.8, zorder=3)
                        ax.scatter([x1], [b[t]], s=14, c=[COLORS[t]], marker=MARKERS[t], linewidths=0.3, edgecolors='white', zorder=3)
            ax.set_xticks(range(len(pairs)))
            ax.set_xticklabels([LABELS[m] for m, _ in pairs], rotation=60, ha='right')
            ax.set_ylabel(name)
            ax.grid(axis='y', color='#ececec', linewidth=0.5)
            ax.set_axisbelow(True)
        legend(fig, 'Target dataset')
        fig.text(0.5, -0.02, 'open: zero-shot (Fig. 2a; ECLARE, KD-CLIP: CLIP)   filled: native protocol (trained on the target)   means per target',
                 ha='center', va='top', fontsize=6.5, color='#404040')
        save(fig, os.path.join(outdir, 'native_vs_zeroshot'))
    print(f'figures written to {outdir}')
