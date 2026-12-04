"""
Rebuilt SI figures of the developmental analyses (EDIT_GUIDE Part S A7, A9, A12; 2026-12-02), same designs as the submitted files:
  --latents    supfig:dev_latents (submitted dev_figS2.pdf): ECLARE, scJoint, GLUE ForceAtlas2 embeddings (rows a-c) coloured by
               modality, lineage, DPT pseudotime, ordinal pseudotime and age range. ECLARE = the Fig. 4a object (package KL student,
               seed 1, layout pca50_k15_faw_r1_s0, branch-point root; fig4a_final_KL_seed1.h5ad). scJoint / GLUE = stored embeddings
               and their published ForceAtlas2 layouts on the nuclei shared with the published ECLARE embedding, reference labels, DPT
               recomputed with the branch-point root exactly as Fig. 4c (fig4_sensitivity.trajectory_variant(X, obs, 15, 'junction')).
               Root nucleus = black star on the DPT, ordinal pseudotime and age-range panels (as Fig. 4a).
  --ages       supfig:dev_age_densities (draw_graph_fa_density_Age_Range_dev_figS3.pdf): density of Velmeshev nuclei of each age range
               on the Fig. 4a layout (sc.tl.embedding_density, groupby Age_Range; other nuclei grey).
  --devmdd     supfig:devmdd_densities (umap_density_dataset_name_devmdd_figS4.pdf): density of PFC_Zhu and MDD nuclei on the Fig. 5
               co-embedding (fixed graph fig5_final/Lw01e8s0_off/graph.h5ad, X_umap_pub), and the numbers of the K2 sentence
               (composition of the branch clusters of joint9_r0.113) -> k2_branch_shares.csv.
No titles beyond panel labels, points rasterized in the PDFs (sc.settings._vector_friendly), square embedding panels.
  python supfig_dev_rebuild.py [--latents] [--ages] [--devmdd]   (no flag = all three)
    -> $OUTPATH/downstream/si_rebuild/{supfig_dev_latents, supfig_dev_age_densities, supfig_devmdd_densities}.{png,pdf},
       dev_latents_dpt_check.csv, k2_branch_shares.csv
"""
import os
import sys
import argparse
import warnings

os.environ.setdefault('MKL_THREADING_LAYER', 'GNU'); os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import anndata
import scanpy as sc
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from common import setup_env

sc.settings._vector_friendly = True  # scanpy 1.10: rasterized points in every embedding scatter
plt.rcParams.update({'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9})
LINEAGE = {'ExNeu': '#800080', 'IN': '#ffa500'}  # published Fig. 4a (fig4ad_final.LINEAGE)
TITLE_FS, LAB_FS, LEG_FS = 10, 9, 8.5
SAVE_DPI = {'png': 200, 'pdf': 300}


def save(fig, path):
    for ext in ['png', 'pdf']:
        fig.savefig(f'{path}.{ext}', dpi=SAVE_DPI[ext], facecolor='white')
    plt.close(fig)


def clean(ax, xlab='FA1', ylab='FA2'):
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(xlab, fontsize=LAB_FS); ax.set_ylabel(ylab, fontsize=LAB_FS)
    for s_ in ['top', 'right']:
        ax.spines[s_].set_visible(False)


## ------------------------------------------------------------------------------------------------------------ A7
def latent_objects(outpath):
    from dev_velmeshev import published_nuclei, AGE_RANGES
    from fig4_sensitivity import trajectory_variant
    cons = os.path.join(outpath, 'downstream', 'dev_velmeshev', 'consensus')
    e = anndata.read_h5ad(os.path.join(cons, 'fig4a_final_KL_seed1.h5ad'))
    ref = published_nuclei()
    stored = {b: anndata.read_h5ad(os.path.join(outpath, 'dev_post_hoc_results', f'{b}_adata.h5ad')) for b in ['scJoint', 'glue']}
    shared = ref.obs_names.intersection(stored['scJoint'].obs_names).intersection(stored['glue'].obs_names)
    objs = [('ECLARE', e)]
    for b, name in [('scJoint', 'scJoint'), ('glue', 'GLUE')]:
        s = stored[b][shared]; obs = ref.obs.loc[shared].copy()
        t = trajectory_variant(s.X, obs, 15, 'junction')       # Fig. 4c recipe (fig4c_final.compute)
        a = anndata.AnnData(X=np.zeros((len(shared), 1), np.float32), obs=t.obs[['modality', 'Lineage', 'Age_Range', 'sub_cell_type',
                                                                               'ordinal_pseudotime', 'dpt_pseudotime']].copy())
        a.obsm['X_draw_graph_fa'] = np.asarray(s.obsm['X_draw_graph_fa'])  # published layout of that method
        a.uns['iroot'] = int(t.uns['iroot']); a.uns['draw_graph'] = {'params': {'layout': 'fa'}}
        objs.append((name, a))
    rows = []
    for name, a in objs:
        a.obs['Age_Range'] = pd.Categorical(a.obs['Age_Range'].astype(str), categories=AGE_RANGES, ordered=True)
        a.obs['Lineage'] = pd.Categorical(a.obs['Lineage'].astype(str), categories=['ExNeu', 'IN'])
        a.obs['modality'] = pd.Categorical(a.obs['modality'].astype(str), categories=['ATAC', 'RNA'])
        a.uns['Lineage_colors'] = [LINEAGE[c] for c in a.obs['Lineage'].cat.categories]
        a.uns['modality_colors'] = list(e.uns['modality_colors'])
        a.uns['Age_Range_colors'] = list(e.uns['Age_Range_colors'])
        d = a.obs['dpt_pseudotime'].values.astype(float); ok = np.isfinite(d)
        age = a.obs['Age_Range'].cat.codes.values
        rows.append(dict(method=name, n=a.n_obs, spearman_ordinal=spearmanr(d[ok], a.obs['ordinal_pseudotime'].values[ok])[0],
                         spearman_age=spearmanr(d[ok], age[ok])[0],
                         root_age=str(a.obs['Age_Range'].iloc[a.uns['iroot']]), root_lineage=str(a.obs['Lineage'].iloc[a.uns['iroot']])))
    return objs, pd.DataFrame(rows)


def fig_latents(objs, path):
    cols = [('modality', 'modality'), ('Lineage', 'lineage'), ('dpt_pseudotime', 'DPT pseudotime'),
            ('ordinal_pseudotime', 'ordinal pseudotime'), ('Age_Range', 'age range')]
    W, GX, GY, L, R, T, B = 1.9, 0.18, 0.42, 1.05, 0.45, 0.32, 1.45   # inches; legends / colourbars under the bottom row
    fw = L + len(cols) * W + (len(cols) - 1) * GX + R; fh = T + len(objs) * W + (len(objs) - 1) * GY + B
    fig = plt.figure(figsize=(fw, fh), facecolor='white')
    for i, (name, a) in enumerate(objs):
        idx = np.random.default_rng(0).permutation(a.n_obs)
        Y = a.obsm['X_draw_graph_fa']; root = int(a.uns['iroot'])
        for j, (key, title) in enumerate(cols):
            x0 = L + j * (W + GX); y0 = B + (len(objs) - 1 - i) * (W + GY)
            ax = fig.add_axes([x0 / fw, y0 / fh, W / fw, W / fh])
            cont = key.endswith('pseudotime')
            sc.pl.draw_graph(a[idx], color=key, ax=ax, show=False, title=title if i == 0 else '', frameon=True, size=18,
                             cmap='Spectral_r' if cont else None, legend_loc='none', colorbar_loc=None)
            ax.title.set_fontsize(TITLE_FS)
            clean(ax, ylab='FA2')
            if key in ('dpt_pseudotime', 'ordinal_pseudotime', 'Age_Range'):
                ax.scatter(*Y[root], s=90, marker='*', c='black', edgecolors='white', linewidths=0.8, zorder=10)
            if j == 0:
                ax.text(-0.3, 0.5, name, transform=ax.transAxes, rotation=90, ha='center', va='center', fontsize=TITLE_FS, fontweight='bold')
                ax.text(-0.45, 1.02, 'ABC'[i], transform=ax.transAxes, ha='left', va='bottom', fontsize=12, fontweight='bold')
            if i == len(objs) - 1:   # shared legend / colour bar under each column
                if cont:
                    v = a.obs[key].values.astype(float)
                    cax = fig.add_axes([(x0 + 0.15 * W) / fw, (B - 0.62) / fh, 0.7 * W / fw, 0.09 / fh])
                    sm = plt.cm.ScalarMappable(cmap='Spectral_r', norm=plt.Normalize(0, 1 if key == 'dpt_pseudotime' else np.nanmax(v)))
                    cb = fig.colorbar(sm, cax=cax, orientation='horizontal'); cb.ax.tick_params(labelsize=7.5); cb.outline.set_linewidth(0.5)
                else:
                    cats = list(a.obs[key].cat.categories); colours = a.uns[f'{key}_colors']
                    h = [plt.Line2D([], [], ls='', marker='o', ms=6, color=c, label=k) for k, c in zip(cats, colours)]
                    fig.legend(handles=h, loc='upper center', bbox_to_anchor=((x0 + W / 2) / fw, (B - 0.3) / fh), ncol=2 if len(cats) > 4 else 1,
                               fontsize=LEG_FS, frameon=False, handletextpad=0.2, columnspacing=0.6, labelspacing=0.3)
    save(fig, path)


## ------------------------------------------------------------------------------------------------------------ densities
def density_panels(ad, basis, key, groups, labels, path, ncol, xlab, ylab, s_bg, s_fg):
    """scanpy embedding_density look (group nuclei coloured by their density scaled to [0, 1] within the group, other nuclei grey),
    drawn by hand for a fixed square layout and one shared colour bar"""
    dkey = f'{basis}_density_{key}'
    Y = ad.obsm[f'X_{basis}']; dens = ad.obs[dkey].values
    nrow = int(np.ceil(len(groups) / ncol))
    W, G, L, R, T, B = 1.9, 0.3, 0.3, 0.75, 0.35, 0.3
    fw = L + ncol * W + (ncol - 1) * G + R; fh = T + nrow * W + (nrow - 1) * (G + 0.3) + B
    fig = plt.figure(figsize=(fw, fh), facecolor='white')
    for k, (g, lab) in enumerate(zip(groups, labels)):
        r, c = divmod(k, ncol)
        x0 = L + c * (W + G); y0 = B + (nrow - 1 - r) * (W + G + 0.3)
        ax = fig.add_axes([x0 / fw, y0 / fh, W / fw, W / fh])
        m = (ad.obs[key].astype(str) == g).values; o = np.argsort(dens[m])
        ax.scatter(Y[~m, 0], Y[~m, 1], s=s_bg, c='#d3d3d3', lw=0, rasterized=True)
        sca = ax.scatter(Y[m][o, 0], Y[m][o, 1], s=s_fg, c=dens[m][o], cmap='YlOrRd', vmin=0, vmax=1, lw=0, rasterized=True)
        ax.set_title(lab, fontsize=TITLE_FS); clean(ax, xlab, ylab)
    cax = fig.add_axes([(fw - R + 0.2) / fw, (B + 0.15 * W) / fh, 0.1 / fw, 0.7 * W / fh])
    cb = fig.colorbar(sca, cax=cax); cb.ax.tick_params(labelsize=7.5); cb.outline.set_linewidth(0.5)
    cb.set_label('density (scaled)', fontsize=LAB_FS)
    save(fig, path)


def fig_ages(outpath, path):
    from dev_velmeshev import AGE_RANGES
    a = anndata.read_h5ad(os.path.join(outpath, 'downstream', 'dev_velmeshev', 'consensus', 'fig4a_final_KL_seed1.h5ad'))
    a.obs['Age_Range'] = pd.Categorical(a.obs['Age_Range'].astype(str), categories=AGE_RANGES, ordered=True)
    sc.tl.embedding_density(a, basis='draw_graph_fa', groupby='Age_Range')
    groups = [g for g in AGE_RANGES if (a.obs['Age_Range'] == g).any()]
    print('nuclei per age range:', a.obs['Age_Range'].value_counts().reindex(groups).to_dict())
    density_panels(a, 'draw_graph_fa', 'Age_Range', groups, groups, path, 4, 'FA1', 'FA2', 6, 14)


def fig_devmdd(outpath, path, out):
    F = os.path.join(outpath, 'downstream', 'dev_mdd', 'branch', 'fig5_final', 'Lw01e8s0_off')
    g = anndata.read_h5ad(os.path.join(F, 'graph.h5ad'))
    a = anndata.AnnData(X=np.zeros((g.n_obs, 1), np.float32), obs=g.obs[['source_or_target']].copy())
    a.obsm['X_umap_pub'] = g.obsm['X_umap_pub']
    a.obs['dataset'] = a.obs['source_or_target'].map({'source': 'PFC_Zhu', 'target': 'MDD'}).astype('category')
    sc.tl.embedding_density(a, basis='umap_pub', groupby='dataset')
    density_panels(a, 'umap_pub', 'dataset', ['PFC_Zhu', 'MDD'], ['PFC_Zhu', 'MDD'], path, 2, 'UMAP1', 'UMAP2', 3, 3)
    ## K2: composition of the branch clusters (joint Leiden, 9 clusters; paths of joint9_r0.113)
    cl = pd.read_csv(os.path.join(F, 'joint9_r0.113', 'clusters.csv.gz'), index_col=0)
    p = pd.read_csv(os.path.join(F, 'joint9_r0.113', 'paths.csv'))
    assert len(cl) == g.n_obs
    step = p.set_index(p.leiden.astype(str))['step'].astype(str)
    lab = cl['cluster'].astype(str).map(step).fillna('').values
    br = np.where(pd.Series(lab).str.endswith('_L23'), 'L23', np.where(pd.Series(lab).str.endswith('_L46'), 'L46', np.where(lab == '0', 'root', 'off')))
    ds = a.obs['dataset'].astype(str).values
    rows = []
    for b in ['root', 'L23', 'L46']:
        m = br == b
        rows.append(dict(part=b, n_PFC_Zhu=int((m & (ds == 'PFC_Zhu')).sum()), n_MDD=int((m & (ds == 'MDD')).sum()),
                         PFC_Zhu_share_of_part=float((ds[m] == 'PFC_Zhu').mean()),
                         share_of_all_PFC_Zhu=float(m[ds == 'PFC_Zhu'].mean()), share_of_all_MDD=float(m[ds == 'MDD'].mean())))
    t = pd.DataFrame(rows); t.to_csv(os.path.join(out, 'k2_branch_shares.csv'), index=False)
    print(t.round(3).to_string(index=False))


def main():
    p = argparse.ArgumentParser(); p.add_argument('--latents', action='store_true'); p.add_argument('--ages', action='store_true')
    p.add_argument('--devmdd', action='store_true'); a = p.parse_args()
    allf = not (a.latents or a.ages or a.devmdd)
    _, outpath, _ = setup_env()
    out = os.path.join(outpath, 'downstream', 'si_rebuild'); os.makedirs(out, exist_ok=True)
    if a.latents or allf:
        objs, chk = latent_objects(outpath)
        chk.to_csv(os.path.join(out, 'dev_latents_dpt_check.csv'), index=False); print(chk.round(3).to_string(index=False))
        fig_latents(objs, os.path.join(out, 'supfig_dev_latents'))
    if a.ages or allf:
        fig_ages(outpath, os.path.join(out, 'supfig_dev_age_densities'))
    if a.devmdd or allf:
        fig_devmdd(outpath, os.path.join(out, 'supfig_devmdd_densities'), out)
    print('written', out)


if __name__ == '__main__':
    main()
