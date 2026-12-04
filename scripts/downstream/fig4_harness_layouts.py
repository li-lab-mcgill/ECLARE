"""
Fig. 4a-style layouts (published recipe pca50_k15_faw_r1_s0, branch-point DPT root) of the HARNESS 10-epoch students (user request 2026-11-30;
same layout as pi_brief_figures.fig_fig4, which shows the package students): submitted ECLARE (stored layout) | Fig. 4 setting (dropout 0.3 +
clean-pass MMD) seeds 0-2 | Figs 2-3 setting (no dropout + MMD) seeds 0-2. Columns whose students are not finished are skipped (rerun later).
Arms (dev_velmeshev.py --students ...): H10, H10_1, H10_2 (clean-pass, rep 0-2) and H10p0, H10p0_1, H10p0_2 (no dropout).
  python fig4_harness_layouts.py -> $OUTPATH/pi_brief/pi_fig4_layouts_harness.{png,pdf,csv}
"""
import os
import sys
os.environ['MKL_THREADING_LAYER'] = 'GNU'; os.environ.setdefault('MPLBACKEND', 'Agg')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pi_brief_figures as pb
from pi_brief_figures import health, clean_axes, MUTED, RECIPE

ARMS = [('P', 'Submitted ECLARE\n(stored layout)'),
        ('H10', 'Fig. 4 setting, seed 0\n(dropout + clean-pass MMD,\nharness, 10 epochs)'), ('H10_1', 'Fig. 4 setting, seed 1'), ('H10_2', 'Fig. 4 setting, seed 2'),
        ('H10p0', 'Figs 2-3 setting, seed 0\n(no dropout + MMD,\nharness, 10 epochs)'), ('H10p0_1', 'Figs 2-3 setting, seed 1'), ('H10p0_2', 'Figs 2-3 setting, seed 2')]


def main():
    import fig4a_resemblance as fr
    from fig4_sensitivity import trajectory_variant
    from dev_velmeshev import published_nuclei
    base, rout = fr.paths()
    ref = published_nuclei(); pub = np.asarray(ref.obsm['X_draw_graph_fa'])
    met = pd.read_csv(os.path.join(base, 'consensus', 'metrics.csv'))
    met = met[(met.n_neighbors == 15) & (met.root == 'junction')].set_index('arm')
    ages = list(ref.obs['Age_Range'].cat.categories); acol = dict(zip(ages, ref.uns['Age_Range_colors']))
    LIN = {'ExNeu': '#800080', 'IN': '#ffa500'}
    arms = [(a, t) for a, t in ARMS if a == 'P' or (os.path.exists(os.path.join(base, f'{a}_latents.npy')) and a in met.index)]
    print('arms drawn:', [a for a, _ in arms], '| not yet available:', [a for a, _ in ARMS if a not in [x for x, _ in arms]], flush=True)
    fig, axes = plt.subplots(3, len(arms), figsize=(2.55 * len(arms), 7.6))
    rows = []
    for j, (arm, title) in enumerate(arms):
        if arm == 'P':
            X, Y = np.asarray(ref.X, np.float32), pub
            m = met.loc['P']
        else:
            f = os.path.join(rout, 'cache', f'{arm}__{RECIPE}.npy')
            if not os.path.exists(f):
                print('layout', arm, flush=True); fr.task((arm, RECIPE))
            X = np.load(os.path.join(base, f'{arm}_latents.npy')).astype(np.float32); Y = fr.align_to(pub, np.load(f)); m = met.loc[arm]
        ad = trajectory_variant(X, ref.obs, 15, 'junction'); dpt = ad.obs['dpt_pseudotime'].values; root = int(ad.uns['iroot'])
        act, dup = health(X)
        rows.append(dict(arm=arm, embedding=title.replace('\n', ' '), dpt_vs_ordinal=m.spearman_ordinal, dpt_vs_age=m.spearman_age,
                         within_celltype=m.within_celltype_ordinal, ilisi=m.ilisi_modality, nmi_celltype=m.nmi_sub_cell_type,
                         median_active=act, shared_points=dup))
        o = np.random.default_rng(0).permutation(len(Y))
        a = ref.obs['Age_Range'].astype(str).values; l = ref.obs['Lineage'].astype(str).values
        axes[0, j].scatter(Y[o, 0], Y[o, 1], s=1.2, c=[acol[v] for v in a[o]], lw=0, rasterized=True)
        axes[1, j].scatter(Y[o, 0], Y[o, 1], s=1.2, c=[LIN.get(v, '#bbbbbb') for v in l[o]], lw=0, rasterized=True)
        axes[2, j].scatter(Y[o, 0], Y[o, 1], s=1.2, c=dpt[o], cmap='Spectral_r', vmin=0, vmax=1, lw=0, rasterized=True)
        for ax in axes[[0, 2], j]:
            ax.scatter(*Y[root], s=90, marker='*', c='black', edgecolors='white', linewidths=0.8, zorder=5)
        axes[0, j].set_title(title, fontsize=8, loc='left')
        axes[2, j].text(0.0, -0.05, f'DPT-ordinal ρ {m.spearman_ordinal:.2f} (within type {m.within_celltype_ordinal:.2f})\n'
                        f'iLISI {m.ilisi_modality:.2f} · {act:.0f} active units\n{dup:.1%} on shared points',
                        transform=axes[2, j].transAxes, va='top', fontsize=7, color=MUTED)
        for ax in axes[:, j]:
            clean_axes(ax)
    for r, lab in enumerate(['age range', 'lineage', 'DPT (branch-point root)']):
        axes[r, 0].text(-0.08, 0.5, lab, transform=axes[r, 0].transAxes, rotation=90, va='center', ha='right', fontsize=8)
    axes[0, -1].legend(handles=[plt.Line2D([], [], marker='o', ls='', color=acol[v], markersize=4, label=v) for v in ages],
                       frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=7, title='age range', title_fontsize=7)
    axes[1, -1].legend(handles=[plt.Line2D([], [], marker='o', ls='', color=c, markersize=4, label=k) for k, c in LIN.items()],
                       frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=7, title='lineage', title_fontsize=7)
    fig.tight_layout(h_pad=2.6)
    pb.save(fig, 'pi_fig4_layouts_harness')
    pd.DataFrame(rows).to_csv(os.path.join(pb.OUT, 'pi_fig4_layouts_harness.csv'), index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
