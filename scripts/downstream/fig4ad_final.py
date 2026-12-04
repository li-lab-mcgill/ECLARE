"""
Final Fig. 4a / 4d display (revised 2026-11-22) from the stored final layout of the Fig. 4 student (KL seed 0, layout
pca50_k15_faw_r1_s0, DPT = Fig. 4c pseudotime with the IN/ExNeu branch-point root; written by
fig4a_resemblance.py --final KL:pca50_k15_faw_r1_s0:... --root_rule junction, copied to consensus/fig4a_final_KL.h5ad).
Changes vs the first render: no title stamp (numbers go to the caption / text), larger markers, published lineage colours and
open-axes look; 4d: nuclei with an eRegulon cell score >= 1 get a dark ring so the high-score branch stands out.
2026-12-02 (canvas note fig4a-r3, all scatter plots): the scanpy panels are rasterized too (sc.settings._vector_friendly; scanpy 1.10
passes it as rasterized= to every embedding scatter, default False unless set_figure_params is called), so only the points are raster in
the PDFs (axes, text, legends stay vector); PDFs saved at 300 dpi (PNGs unchanged at 200 dpi).
  python fig4ad_final.py -> $OUTPATH/downstream/dev_velmeshev/consensus/{fig4a_final_KL, fig4d_final_KL}.{png,pdf}
"""
import os
import sys
import warnings

os.environ['MKL_THREADING_LAYER'] = 'GNU'; os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import anndata
import scanpy as sc
import matplotlib.pyplot as plt
from common import setup_env
from fig4a_new_regime import PANELS

plt.rcParams.update({'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
sc.settings._vector_friendly = True  # rasterize the points of sc.pl.draw_graph (2026-12-02)
LINEAGE = {'ExNeu': '#800080', 'IN': '#ffa500'}  # published Fig. 4a
SIZE_A = 42      # was 12, then 26
THR = 1.0        # 4d: dark ring on nuclei with cell score >= 1 (the high-score branch; ~2-3% of nuclei)
VMIN, VMAX = -0.75, 3.1
## 2026-12-03 (canvas note fig4a-r4, done by hand in Inkscape before): larger fonts in 4a and 4d; cell-type legend with shortened
## names, closer columns and no 'NA' entry
FS = dict(title=13, axis=11, legend=9.5, cbar=9)
CT_SHORT = {'Glial_progenitors': 'Glial_prog', 'Interneurons': 'Interneur'}


def fig4a(ad, path):
    """Fixed-size axes (inches) so all six embeddings share size and aspect; legends and colourbars sit in their own column."""
    ad.uns['Lineage_colors'] = [LINEAGE[c] for c in ad.obs['Lineage'].cat.categories]
    root = int(ad.uns['iroot'])
    idx = np.random.default_rng(0).permutation(ad.n_obs)
    W, H, GAPX, GAPY, L, B, T = 2.8, 2.8, 0.3, 0.55, 0.35, 0.3, 0.35   # inches (square axes, user request 2026-11-30)
    SIDE = [1.0, 1.0, 2.35]   # per column: short legends / colourbars, then the two-column cell-type legend
    fw = L + 3 * W + sum(SIDE) + 2 * GAPX; fh = B + 2 * H + GAPY + T
    fig = plt.figure(figsize=(fw, fh), facecolor='white')
    for k, (key, label) in enumerate(PANELS):
        r, c = divmod(k, 3)
        x0 = L + c * (W + GAPX) + sum(SIDE[:c]); y0 = B + (1 - r) * (H + GAPY)
        ax = fig.add_axes([x0 / fw, y0 / fh, W / fw, H / fh])
        cont = key.endswith('pseudotime')
        is_ct = key == 'sub_cell_type'
        sc.pl.draw_graph(ad[idx], color=key, ax=ax, show=False, title=label, frameon=True, size=SIZE_A,
                         cmap='Spectral_r' if cont else None, legend_fontsize=FS['legend'], colorbar_loc=None if cont else 'right',
                         legend_loc='none' if is_ct else 'right margin')
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel('FA1', fontsize=FS['axis']); ax.set_ylabel('FA2', fontsize=FS['axis'])
        ax.title.set_fontsize(FS['title'])
        if is_ct:
            from matplotlib.lines import Line2D
            cats = list(ad.obs[key].cat.categories); cols = list(ad.uns[f'{key}_colors'])
            hs = [Line2D([], [], marker='o', ls='', color=col, markersize=6.5, label=CT_SHORT.get(c, c))
                  for c, col in zip(cats, cols) if str(c) not in ('NA', 'nan')]
            ax.legend(handles=hs, loc='center left', bbox_to_anchor=(1.01, 0.5), ncol=2, frameon=False, fontsize=FS['legend'],
                      columnspacing=0.5, handletextpad=0.05, labelspacing=0.32, borderaxespad=0.0)
        for s_ in ['top', 'right']:
            ax.spines[s_].set_visible(False)
        if cont:
            cax = fig.add_axes([(x0 + W + 0.12) / fw, (y0 + 0.15 * H) / fh, 0.1 / fw, 0.7 * H / fh])
            v = ad.obs[key].values.astype(float)
            sm = plt.cm.ScalarMappable(cmap='Spectral_r', norm=plt.Normalize(np.nanmin(v), np.nanmax(v)))
            cb = fig.colorbar(sm, cax=cax); cb.ax.tick_params(labelsize=FS['cbar']); cb.outline.set_linewidth(0.5)
        if key in ('dpt_pseudotime', 'ordinal_pseudotime', 'Age_Range'):
            ax.scatter(*ad.obsm['X_draw_graph_fa'][root], s=170, marker='*', c='black', edgecolors='white', linewidths=1.1, zorder=10)
    for ext in ['png', 'pdf']:
        fig.savefig(f'{path}.{ext}', dpi=300 if ext == 'pdf' else 200, facecolor='white')
    plt.close(fig)


def fig4d(ad, er, path):
    Y = ad.obsm['X_draw_graph_fa']; vip = (ad.obs['sub_cell_type'].astype(str) == 'VIP').values
    dens = ad.obs['draw_graph_fa_density_is_vip'].values
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), facecolor='white')
    for ax in axes:
        ax.set_box_aspect(1)  # square panels
    axes[0].scatter(Y[:, 0], Y[:, 1], s=12, c='#d3d3d3', rasterized=True)
    o = np.argsort(dens[vip]); s = axes[0].scatter(Y[vip][o, 0], Y[vip][o, 1], s=28, c=dens[vip][o], cmap='YlOrRd', vmin=0, vmax=1, rasterized=True)
    axes[0].set_title('VIP neurons density', fontsize=FS['title'])
    cb = fig.colorbar(s, ax=axes[0], fraction=0.04); cb.set_label('density', fontsize=FS['axis']); cb.ax.tick_params(labelsize=FS['cbar'])
    for ax, tf in zip(axes[1:], ['DLX5', 'POU2F1']):
        v = er[tf].reindex(ad.obs.index).values; ok = np.isfinite(v)
        thr = THR; hi = ok & (v >= thr); lo = ok & ~hi
        ax.scatter(Y[~ok, 0], Y[~ok, 1], s=16, c='#d3d3d3', rasterized=True)
        oo = np.argsort(v[lo]); ax.scatter(Y[lo][oo, 0], Y[lo][oo, 1], s=16, c=v[lo][oo], cmap='plasma', vmin=VMIN, vmax=VMAX, rasterized=True)
        oh = np.argsort(v[hi])
        s = ax.scatter(Y[hi][oh, 0], Y[hi][oh, 1], s=30, c=v[hi][oh], cmap='plasma', vmin=VMIN, vmax=VMAX, edgecolors='#1a1a1a',
                       linewidths=0.5, rasterized=True, zorder=3)
        ax.set_title(tf, fontsize=FS['title'])
        cb = fig.colorbar(s, ax=ax, fraction=0.04); cb.set_label('cell score', fontsize=FS['axis']); cb.ax.tick_params(labelsize=FS['cbar'])
        print(tf, f'ring threshold {thr:.2f}; {hi.sum()} nuclei')
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel('FA1', fontsize=FS['axis']); ax.set_ylabel('FA2', fontsize=FS['axis'])
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(f'{path}.{ext}', dpi=300 if ext == 'pdf' else 200, facecolor='white')
    plt.close(fig)


def fig4_si_seeds(ads, er, rhos, path):
    """SI: Fig. 4a/4d-style panels of the three KL training seeds (rows), same layout recipe and DPT root rule as the main figure:
    lineage, DPT pseudotime, age range, VIP neuron density, DLX5 and POU2F1 eRegulon cell scores."""
    cols = [('Lineage', 'lineage'), ('dpt_pseudotime', 'DPT pseudotime'), ('Age_Range', 'age range'), ('vip', 'VIP neurons density'),
            ('DLX5', 'DLX5'), ('POU2F1', 'POU2F1')]
    fig, axes = plt.subplots(len(ads), len(cols), figsize=(3.0 * len(cols), 2.75 * len(ads)), facecolor='white')
    for i, (lab, ad) in enumerate(ads):
        ad.uns['Lineage_colors'] = [LINEAGE[c] for c in ad.obs['Lineage'].cat.categories]
        Y = ad.obsm['X_draw_graph_fa']; root = int(ad.uns['iroot']); idx = np.random.default_rng(0).permutation(ad.n_obs)
        vip = (ad.obs['sub_cell_type'].astype(str) == 'VIP').values; dens = ad.obs['draw_graph_fa_density_is_vip'].values
        for j, (key, title) in enumerate(cols):
            ax = axes[i, j]; ax.set_box_aspect(1)  # square panels
            if key in ('Lineage', 'dpt_pseudotime', 'Age_Range'):
                cont = key == 'dpt_pseudotime'
                sc.pl.draw_graph(ad[idx], color=key, ax=ax, show=False, title=title if i == 0 else '', frameon=True, size=14,
                                 cmap='Spectral_r' if cont else None, legend_loc='none' if (i < len(ads) - 1 and not cont) else 'right margin',
                                 legend_fontsize=6.5, colorbar_loc='right' if cont else None)
                if key != 'Lineage':
                    ax.scatter(*Y[root], s=110, marker='*', c='black', edgecolors='white', linewidths=0.9, zorder=10)
            elif key == 'vip':
                ax.scatter(Y[:, 0], Y[:, 1], s=4, c='#d3d3d3', rasterized=True)
                o = np.argsort(dens[vip]); s = ax.scatter(Y[vip][o, 0], Y[vip][o, 1], s=10, c=dens[vip][o], cmap='YlOrRd', vmin=0, vmax=1, rasterized=True)
                fig.colorbar(s, ax=ax, fraction=0.045, pad=0.02).ax.tick_params(labelsize=6)
                if i == 0: ax.set_title(title, fontsize=10)
            else:
                v = er[key].reindex(ad.obs.index).values; ok = np.isfinite(v); oo = np.argsort(v[ok])
                ax.scatter(Y[~ok, 0], Y[~ok, 1], s=4, c='#d3d3d3', rasterized=True)
                s = ax.scatter(Y[ok][oo, 0], Y[ok][oo, 1], s=4, c=v[ok][oo], cmap='plasma', vmin=VMIN, vmax=VMAX, rasterized=True)
                fig.colorbar(s, ax=ax, fraction=0.045, pad=0.02).ax.tick_params(labelsize=6)
                if i == 0: ax.set_title(title, fontsize=10)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(''); ax.set_ylabel('')
            for s_ in ['top', 'right']:
                ax.spines[s_].set_visible(False)
        axes[i, 0].set_ylabel(f'{lab}\nDPT vs ordinal {rhos[i]:.2f}', fontsize=9)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(f'{path}.{ext}', dpi=300 if ext == 'pdf' else 200, facecolor='white')
    plt.close(fig)


def main():
    """default: the stored final h5ad (fig4a_final_KL.h5ad, seed 0) -> fig4a_final_KL / fig4d_final_KL (unchanged);
    --seed S (user decision 2026-11-30: Fig. 4a/4d = KL training seed 1, Fig. 4b/4c = mean of 3 seeds): the KL seed-S render of
    fig4a_resemblance.py --final (layout pca50_k15_faw_r1_s0, branch-point root) -> fig4a_final_KL_seed<S> / fig4d_final_KL_seed<S>;
    --si: SI figure of the three seeds -> fig4ad_seeds_si"""
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('--seed', type=int, default=None); p.add_argument('--si', action='store_true')
    a = p.parse_args()
    _, outpath, _ = setup_env()
    base = os.path.join(outpath, 'downstream', 'dev_velmeshev'); out = os.path.join(base, 'consensus')
    er = pd.read_csv(os.path.join(base, 'fig4a', 'eregulon_scores.csv'), index_col=0)
    arm_h5 = lambda s: os.path.join(out, 'resemblance', f"fig4a_{['KL', 'KL1', 'KL2'][s]}_pca50_k15_faw_r1_s0_junction.h5ad")
    if a.si:
        from scipy.stats import spearmanr
        ads = [(f'seed {s}', anndata.read_h5ad(arm_h5(s))) for s in range(3)]
        rhos = [spearmanr(ad.obs['dpt_pseudotime'], ad.obs['ordinal_pseudotime'], nan_policy='omit')[0] for _, ad in ads]
        fig4_si_seeds(ads, er, rhos, os.path.join(out, 'fig4ad_seeds_si'))
    elif a.seed is not None:
        ad = anndata.read_h5ad(arm_h5(a.seed))
        fig4a(ad, os.path.join(out, f'fig4a_final_KL_seed{a.seed}'))
        fig4d(ad, er, os.path.join(out, f'fig4d_final_KL_seed{a.seed}'))
        ad.write_h5ad(os.path.join(out, f'fig4a_final_KL_seed{a.seed}.h5ad'))
    else:
        ad = anndata.read_h5ad(os.path.join(out, 'fig4a_final_KL.h5ad'))
        fig4a(ad, os.path.join(out, 'fig4a_final_KL'))
        fig4d(ad, er, os.path.join(out, 'fig4d_final_KL'))
    print('written', out)


if __name__ == '__main__':
    main()
