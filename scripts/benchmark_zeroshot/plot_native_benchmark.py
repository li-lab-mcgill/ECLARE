"""
Figures of the native-protocol benchmarks (eclare_env), in the style of Fig. 2a (light gray boxes; semi-transparent points so the median line
stays visible). All markers are circles and identity is coded by colour only (user, canvas 2026-12-02). Paired targets: colour = target
dataset (Dark2). MDD (Fig. 2c): colour = teacher / source dataset with the same Dark2 colours as Figs. 2a-b (single-source points: KD-CLIP,
CLIP); black squares = all four sources (ECLARE's teachers; multiVI / Cobolt / Seurat references), black triangles = fitted on MDD
directly (2026-12-03). Footnotes
(transductive *, label-supervised †, dashed line) are in the captions, not in the figures. Reads <bench>/metrics_long.csv
(summarize_native.py) and writes into <bench>/figures/:
  native_paired<tag>.{pdf,png}   Exp 1: per-leaf target metrics; reused Fig. 2a runs (CLIP, scButterfly, MOJITOO) after a dashed separator
  native_mdd<tag>.{pdf,png}      Exp 2: MDD metrics; CLIP zero-shot after a dashed separator
  native_{paired,mdd}<tag>_armi.{pdf,png}  same, with ARI and NMI averaged into one cell-type clustering panel
  native_vs_zeroshot<tag>.{pdf,png}  Exp 3: per method and target, Fig. 2a zero-shot mean -> native mean (paired targets); the zero-shot
                                     reference of ECLARE and KD-CLIP is CLIP, drawn as a hollow diamond (canvas note 2026-12-02)
  python plot_native_benchmark.py --id <ID> [--eclare eclare_p0l --kdclip kdclip_p0 --tag _nodropout_loso]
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
MARKERS = dict.fromkeys(DATASETS, 'o')  # 2026-12-02: colour only, all circles (was o/s/^/D)
GRAY = '#7f7f7f'
MDD_COLOR = plt.get_cmap('Dark2').colors[6]  # published Fig. 2c gold; no longer used for points (kept for reference)
## 2026-12-02 (canvas note fig2c-r3): the source datasets of Fig. 2c take the Fig. 2a-b dataset colours (circles), so the dataset legend is
## the same in every Fig. 2 panel. The multi-source and no-source points use colours that clear the dataset colours (dataviz validator,
## normal-vision dE >= 18): navy = all four sources, grey = none. A separate 'reference' hue could not clear both the dataset colours and
## navy / grey (dE <= 12.4), so ECLARE (teachers) and multiVI / Cobolt / Seurat (references) share 'all four sources'; the caption says
## which methods use references. (The DLPFC_Anderson / PFC_Zhu pair is the published Dark2 assignment; deutan dE 1.7.)
## 2026-12-03 (canvas note fig2c-r4: navy vs grey hard to tell apart): both black, told apart by shape (square = all four sources,
## triangle = none); the four source datasets keep the Fig. 2a-b colours as circles.
SRC_COLORS = {**COLORS, 'all': '#111111', 'ref': '#111111', 'none': '#111111'}
SRC_MARKERS = {**dict.fromkeys(DATASETS, 'o'), 'all': 's', 'ref': 's', 'none': '^'}
SRC_LABELS = {'all': 'all four sources', 'none': 'none (fitted on MDD)'}  # caption: teachers (ECLARE) or reference (multiVI, Cobolt, Seurat)
SRC_SIZE = {'s': 17, '^': 22}
ALPHA = 0.3
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42})
LABELS = {'eclare': 'ECLARE', 'kdclip': 'KD-CLIP', 'glue': 'GLUE', 'multivi': 'multiVI', 'scdart': 'scDART', 'scjoint': r'scJoint$^{\dagger}$',
          'sccross': r'scCross$^{*}$', 'cobolt': r'Cobolt$^{*}$', 'seurat_bridge': r'Seurat$^{*}$', 'pub_eclare': 'ECLARE', 'pub_kdclip': 'KD-CLIP',
          'pub_clip': 'CLIP (published)', 'clip': 'CLIP', 'scbutterfly': 'scButterfly', 'mojitoo': 'MOJITOO'}
NAT_PAIRED = ['eclare', 'kdclip', 'glue', 'multivi', 'scdart', 'scjoint', 'sccross', 'cobolt', 'seurat_bridge']
REUSED = ['clip', 'scbutterfly', 'mojitoo']  # Fig. 2a (zero-shot, source-trained) runs, after the dashed line
NAT_MDD = ['pub_eclare', 'pub_kdclip', 'glue', 'multivi', 'scdart', 'scjoint', 'sccross', 'cobolt', 'seurat_bridge', 'clip']
PAIRED_METRICS = {'1-FOSCTTM': '1 - foscttm', 'iLISI': 'ilisis', 'NMI': 'nmi', 'ARI': 'ari', 'ASW': 'clisis'}
MDD_METRICS = {'iLISI': 'ilisis', 'NMI': 'nmi', 'ARI': 'ari', 'ASW': 'clisis'}
ARMI = 'Cell-type clustering\n(mean of ARI, NMI)'


def armi(metrics):
    """metrics dict with NMI and ARI replaced by one 'armi' column (added to the frames by add_armi)"""
    out = {}
    for k, v in metrics.items():
        if k == 'NMI':
            out[ARMI] = 'armi'
        elif k != 'ARI':
            out[k] = v
    return out


def add_armi(df):
    return df.assign(armi=(df['ari'] + df['nmi']) / 2)


def style_target(key):
    return (COLORS[key], MARKERS[key], 12) if key in COLORS else (GRAY, 'o', 12)


def style_source(key):
    mk = SRC_MARKERS.get(key, 'o')
    return SRC_COLORS.get(key, MDD_COLOR), mk, SRC_SIZE.get(mk, 20)


def panel(ax, groups, col, ylabel, color_by, sep_after=None, style=style_target):
    """groups: list of (label, DataFrame); points styled by the value of column color_by (style(key) -> color, marker, size)"""
    rng = np.random.default_rng(0)
    data = [g[col].dropna().values for _, g in groups]
    ax.boxplot(data, positions=range(len(groups)), widths=0.6, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor='#e6e6e6', edgecolor='#8c8c8c', linewidth=0.6),
               medianprops=dict(color='#202020', linewidth=1.2, zorder=5),
               whiskerprops=dict(color='#8c8c8c', linewidth=0.6), capprops=dict(color='#8c8c8c', linewidth=0.6))
    for i, (_, g) in enumerate(groups):
        for key, gg in g.groupby(color_by):
            y = gg[col].dropna().values
            c, mk, s = style(key)
            ax.scatter(i + rng.uniform(-0.22, 0.22, len(y)), y, s=s, c=[c], marker=mk, alpha=ALPHA, linewidths=0, zorder=3)
    if sep_after is not None:
        ax.axvline(sep_after + 0.5, color='#8c8c8c', linestyle='--', linewidth=0.6)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([lab for lab, _ in groups], rotation=90, ha='center')
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', color='#ececec', linewidth=0.5)
    ax.set_axisbelow(True)


def legend(fig, title, extra=()):
    handles = [Line2D([], [], marker=MARKERS[t], color=COLORS[t], linestyle='', markersize=5, label=t) for t in DATASETS]
    handles += list(extra)
    fig.legend(handles=handles, title=title, loc='lower center', ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 1.0))


def legend_source(fig, keys):
    keys = [k for k in DATASETS + ['all', 'none'] if k in keys or (k == 'all' and 'ref' in keys)]  # 'ref' shares the 'all' entry
    handles = [Line2D([], [], marker=SRC_MARKERS.get(k, 'o'), color=SRC_COLORS[k], linestyle='', markersize=5, label=SRC_LABELS.get(k, k)) for k in keys]
    fig.legend(handles=handles, title='Teacher / source dataset (target: MDD)', loc='lower center', ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 1.0))


def save(fig, path):
    for ext in ['pdf', 'png']:
        fig.savefig(f'{path}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def metric_figure(groups, metrics, color_by, sep_after, path, style=style_target, legend_fn=None):
    fig, axs = plt.subplots(1, len(metrics), figsize=(2.3 * len(metrics), 3.0), constrained_layout=True)
    for ax, (name, col) in zip(axs, metrics.items()):
        panel(ax, groups, col, name, color_by, sep_after=sep_after, style=style)
    legend_fn(fig)
    save(fig, path)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--id', required=True)
    parser.add_argument('--eclare', default='eclare_p2l', help='ECLARE row: updated candidate code of summarize_native.CANDIDATES (Fig. 2 '
                        'model, dropout off), or eclare (published regime, dropout on)')
    parser.add_argument('--kdclip', default='kdclip_p2', help='KD-CLIP row: kdclip_p0 / kdclip_p2 (updated, dropout off) or kdclip')
    parser.add_argument('--tag', default='', help='suffix of the figure files')
    parser.add_argument('--exclude', nargs='*', default=[], help='methods to leave out (e.g. scdart); combine with a --tag')
    args = parser.parse_args()
    for k in [args.eclare, args.kdclip]:
        LABELS[k] = 'ECLARE' if k.startswith('eclare') else 'KD-CLIP'
    NAT_PAIRED = [args.eclare, args.kdclip] + NAT_PAIRED[2:]
    upd = args.eclare != 'eclare'
    NAT_MDD = ([args.eclare, args.kdclip] if upd else ['pub_eclare', 'pub_kdclip']) + NAT_MDD[2:]
    NAT_PAIRED = [m for m in NAT_PAIRED if m not in args.exclude]
    NAT_MDD = [m for m in NAT_MDD if m not in args.exclude]
    REUSED = [m for m in REUSED if m not in args.exclude]
    bench = os.path.join(OUTPATH, f'native_benchmark_{args.id}')
    outdir = os.path.join(bench, 'figures')
    os.makedirs(outdir, exist_ok=True)
    df = pd.read_csv(os.path.join(bench, 'metrics_long.csv'))
    df = add_armi(df[df.kind == 'target'])
    nat, zs = df[df.benchmark == 'native'], df[df.benchmark == 'zeroshot']

    ## ---------------------------------------------------------------- Exp 1
    p = nat[nat.target != 'MDD']
    groups = [(LABELS[m], p[p.method == m]) for m in NAT_PAIRED if (p.method == m).any()]
    n_native = len(groups)
    groups += [(LABELS[m], zs[zs.method == m]) for m in REUSED if (zs.method == m).any()]
    if n_native:
        sep = n_native - 1 if len(groups) > n_native else None
        lf = lambda fig: legend(fig, 'Target dataset')
        metric_figure(groups, PAIRED_METRICS, 'target', sep, os.path.join(outdir, 'native_paired' + args.tag), legend_fn=lf)
        metric_figure(groups, armi(PAIRED_METRICS), 'target', sep, os.path.join(outdir, 'native_paired' + args.tag + '_armi'), legend_fn=lf)

    ## ---------------------------------------------------------------- Exp 2
    q = nat[nat.target == 'MDD'].copy()
    groups = [(LABELS[m], q[q.method == m]) for m in NAT_MDD if (q.method == m).any()]
    if groups:
        n_main = sum(1 for m in NAT_MDD if m != 'clip' and (q.method == m).any())  # CLIP zero-shot after the separator
        sep = n_main - 1 if len(groups) > n_main else None
        keys = [k for k in SRC_MARKERS if k in set(q[q.method.isin(NAT_MDD)].source)]
        lf = lambda fig: legend_source(fig, keys)
        metric_figure(groups, MDD_METRICS, 'source', sep, os.path.join(outdir, 'native_mdd' + args.tag), style=style_source, legend_fn=lf)
        metric_figure(groups, armi(MDD_METRICS), 'source', sep, os.path.join(outdir, 'native_mdd' + args.tag + '_armi'),
                      style=style_source, legend_fn=lf)

    ## ---------------------------------------------------------------- Exp 3: zero-shot -> native, per target
    pairs = [(args.eclare, 'clip'), (args.kdclip, 'clip'), ('glue', 'glue'), ('multivi', 'multivi'), ('scdart', 'scdart'),
             ('scjoint', 'scjoint'), ('sccross', 'sccross'), ('seurat_bridge', 'seurat_bridge')]
    pairs = [(m, r) for m, r in pairs if m not in args.exclude and (p.method == m).any() and (zs.method == r).any()]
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
                        zs_mk = 'D' if r == 'clip' and m != 'clip' else 'o'  # 2026-12-02: hollow diamond = zero-shot CLIP reference (ECLARE, KD-CLIP)
                        ax.scatter([x0], [a[t]], s=16 if zs_mk == 'D' else 14, facecolors='white', edgecolors=[COLORS[t]], marker=zs_mk, linewidths=0.8, zorder=3)
                        ax.scatter([x1], [b[t]], s=14, c=[COLORS[t]], marker=MARKERS[t], linewidths=0.3, edgecolors='white', zorder=3)
            ax.set_xticks(range(len(pairs)))
            ax.set_xticklabels([LABELS[m] for m, _ in pairs], rotation=90, ha='center')
            ax.set_ylabel(name)
            ax.grid(axis='y', color='#ececec', linewidth=0.5)
            ax.set_axisbelow(True)
        enc = [Line2D([], [], color='none', label='|'),
               Line2D([], [], marker='o', color='#404040', markerfacecolor='white', linestyle='', markersize=5, label='zero-shot (same method)'),
               Line2D([], [], marker='D', color='#404040', markerfacecolor='white', linestyle='', markersize=5, label='zero-shot CLIP'),
               Line2D([], [], marker='o', color='#404040', linestyle='', markersize=5, label='native')]
        fig.legend(handles=[Line2D([], [], marker='o', color=COLORS[t], linestyle='', markersize=5, label=t) for t in DATASETS],
                   title='Target dataset', loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
        fig.legend(handles=enc[1:], loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
        save(fig, os.path.join(outdir, 'native_vs_zeroshot' + args.tag))
    print(f'figures written to {outdir}')
