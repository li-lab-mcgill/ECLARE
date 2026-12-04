"""
Fig. 2b (2026-11-22): ECLARE vs KD-CLIP vs CLIP teacher (zero-shot) on the paired targets (pairing hidden), on a common experimental unit
(R1.5): one point per target x replicate (4 x 3 = 12 per method). ECLARE = its run on that target-rep (all sources); KD-CLIP and CLIP = mean
over the 3 source datasets of that target-rep, with the min-max over sources as a thin vertical range (also written without the ranges: fig2b_<tag>_noerr). Boxes summarise the 12 units. Also writes the per-method spread across units (SD, CV) and the mean within-unit source range.
  python plot_fig2b.py --id 08111004 [--eclare eclare_p0l --kdclip kdclip_p0 --tag nodropout_loso]
    -> <bench>/figures/fig2b_<tag>.{pdf,png}, <bench>/figures/fig2b_<tag>_spread.csv
"""
import os
import sys
from argparse import ArgumentParser
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from io_utils import OUTPATH, DATASETS
from plot_native_benchmark import legend, save, PAIRED_METRICS, COLORS, MARKERS, ALPHA

p = ArgumentParser(); p.add_argument('--id', default='08111004'); p.add_argument('--eclare', default='eclare_p0l'); p.add_argument('--kdclip', default='kdclip_p0')
p.add_argument('--tag', default='nodropout_loso'); a = p.parse_args()
bench = os.path.join(OUTPATH, f'native_benchmark_{a.id}')
df = pd.read_csv(os.path.join(bench, 'metrics_long.csv')); df = df[(df.kind == 'target') & (df.target != 'MDD') & (df.benchmark == 'native')]
METHODS = [('ECLARE', a.eclare), ('KD-CLIP', a.kdclip), ('CLIP', 'clip_teacher')]
cols = list(PAIRED_METRICS.values())
units = {}
for lab, m in METHODS:
    g = df[df.method == m].groupby(['target', 'rep'])[cols]
    units[lab] = (g.mean(), g.min(), g.max(), g.std(), g.size())
rng = np.random.default_rng(0)
jit = {k: rng.uniform(-0.15, 0.15) for k in units['ECLARE'][0].index}

for variant in ['', '_noerr']:  # _noerr: without the per-source min-max ranges (2026-11-23)
    fig, axs = plt.subplots(1, len(PAIRED_METRICS), figsize=(1.6 * len(PAIRED_METRICS) + 1, 2.8), constrained_layout=True)
    rows = []
    for ax, (name, col) in zip(axs, PAIRED_METRICS.items()):
        mean = {lab: units[lab][0][col] for lab, _ in METHODS}
        ax.boxplot([mean[lab].values for lab, _ in METHODS], positions=range(len(METHODS)), widths=0.6, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor='#e6e6e6', edgecolor='#8c8c8c', linewidth=0.6), medianprops=dict(color='#202020', linewidth=1.2, zorder=5),
                   whiskerprops=dict(color='#8c8c8c', linewidth=0.6), capprops=dict(color='#8c8c8c', linewidth=0.6))
        for k in mean['ECLARE'].index:
            xs = [i + jit[k] for i in range(len(METHODS))]
            ys = [mean[lab].get(k, np.nan) for lab, _ in METHODS]
            t = k[0]
            for i, (lab, _) in enumerate(METHODS):
                if not variant and units[lab][4].get(k, 1) > 1:
                    ax.vlines(xs[i], units[lab][1][col][k], units[lab][2][col][k], color=COLORS[t], linewidth=0.7, alpha=0.5, zorder=3)
                ax.scatter(xs[i], ys[i], s=14, c=[COLORS[t]], marker=MARKERS[t], alpha=0.6, linewidths=0, zorder=4)
        ax.set_xticks(range(len(METHODS))); ax.set_xticklabels([lab for lab, _ in METHODS], rotation=90, ha='center')
        ax.set_ylabel(name); ax.grid(axis='y', color='#ececec', linewidth=0.5); ax.set_axisbelow(True)
        for lab, _ in METHODS:
            v = mean[lab]
            rows.append(dict(metric=name, method=lab, n_units=len(v), mean=v.mean(), sd_units=v.std(), cv_units=v.std() / v.mean(),
                             mean_within_unit_source_sd=units[lab][3][col].mean() if units[lab][4].max() > 1 else np.nan,
                             sd_all_leaves=df[df.method == dict(METHODS)[lab]][col].std()))
    legend(fig, 'Target dataset')
    save(fig, os.path.join(bench, 'figures', f'fig2b_{a.tag}{variant}'))
s = pd.DataFrame(rows); s.to_csv(os.path.join(bench, 'figures', f'fig2b_{a.tag}_spread.csv'), index=False)
print(s.round(3).to_string(index=False))
