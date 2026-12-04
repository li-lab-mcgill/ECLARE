"""
Fig. 5e / 5g in their published design (case vs control along the branch-specific Leiden clusters, per sex) for any embedding of the
Fig. 5 branch search (fig5_branch.py arms), with the branch paths set by an objective rule that reproduces the hand-set published paths
(L4-6: 5 1 6 4 7 0; L2/3: 5 3 11 10 9 8) exactly on the stored published graph:
  1  DPT on the joint PFC_Zhu + MDD graph as published (developmental_post_hoc.paga_analysis): root cell group = Leiden cluster with the
     lowest mean ordinal pseudotime, root nucleus = the nucleus nearest its centroid (PCA space), diffusion map 20 components, dpt;
  2  PAGA connectivities of the MDD Leiden clusters (MDD subgraph) and their maximum spanning tree (clusters with >= --min_n MDD nuclei);
  3  root = MDD cluster with the lowest mean DPT; tips = the cluster farthest from the root along the tree (ties: higher mean DPT) among
     upper-layer clusters (share of upper-layer subclusters, L2/3 and L2/4, among the layered MDD nuclei >= 0.6) and among deep-layer
     clusters (L4/6, L5/6 share >= 0.6); on the published graph the highest-DPT clusters are the same tips;
  4  each branch = the tree path from the root to its tip; steps labelled as published (0 = root, 1_L23, 2_L23, ...).
Panels (layout of the published panels and fig5eg_panels.py): 5e mean ordinal pseudotime per cluster along each branch, case vs control
(mean +- s.e.m. over nuclei), RNA and ATAC rows; 5g EGR1 eRegulon cell score (published per-nucleus scores; RNA gene-based, ATAC
region-based in the SI version). Female = main, male = SI. Marks: donor-level per-cluster LMM y ~ case + age + PMI + pH (z), donor
random intercept: '*' nominal p < 0.05, '**' BH q < 0.05 within the panel file (as fig5eg_panels.py). Caption numbers: tier-3 joint LMM
over the branch clusters (tiered_inference.tier3). Ordinal pseudotime and EGR1 scores do not depend on the embedding; clusters and paths do.
Leiden: published resolution 0.6 by default; --n_clusters N matches the resolution to N joint clusters (the published graph has 12 at
0.6; the early-stopped students have ~24 at 0.6, hence branches of 10-13 clusters), outputs then in fig5eg/<arm>_k<N>/.
  python fig5eg_branch.py --arms STORED Lw01e6s0_off ...   (STORED = stored published graph, clusters and DPT, recomputed DPT checked)
  -> $OUTPATH/downstream/dev_mdd/branch/fig5eg/<arm>/{fig5e_female, fig5e_male, fig5g_female, fig5g_male, fig5g_atac_female,
     fig5g_atac_male}.png, paths.png, paths.csv, cluster_tests.csv, tier3.csv;  sheets fig5eg/sheet_<fig>_<sex>.png over the arms
"""
import os
import sys
import argparse
import warnings
os.environ.setdefault('MKL_THREADING_LAYER', 'GNU'); os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4'); os.environ.setdefault('OMP_NUM_THREADS', '4')
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import anndata
import scanpy as sc
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dev_mdd import load_reference, build_graph, label_transfer
from dev_mdd_stats import target_obs, egr1_obs, bh
from tiered_inference import tier3
import fig5_candidates as fc
from fig5eg_panels import per_cluster, draw, cluster_tests, COL
from fig5_branch import OUT, ARMS_DIR, GROUP

plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
FIG = os.path.join(OUT, 'fig5eg')
BR_NAME = {'L23': 'L2/3', 'L46': 'L4-6'}


## ------------------------------------------------------------------------------------------------------------ paths
def dpt(ad):
    """DPT as developmental_post_hoc.paga_analysis (needs X_pca, the neighbour graph, leiden, ordinal_pseudotime)."""
    root_cl = ad.obs.groupby('leiden', observed=True)['ordinal_pseudotime'].mean().idxmin()
    m = (ad.obs['leiden'] == root_cl).values
    X = ad.obsm['X_pca']; c = X[m].mean(0); d = np.linalg.norm(X - c, axis=1)
    ad.uns['iroot'] = int(np.argmin(np.where(m, d, np.inf)))
    sc.tl.diffmap(ad, n_comps=20); sc.tl.dpt(ad, n_dcs=20)
    return ad.obs['dpt_pseudotime'].values.astype(float)


def branch_paths(lei, dpt_v, grp, keys, P, min_n=30, thr=0.6):
    """lei, dpt_v, grp: MDD nuclei; keys, P: PAGA connectivities of the MDD clusters. Returns (paths, cluster table, tree edges)."""
    d = pd.DataFrame({'leiden': lei, 'dpt': dpt_v, 'grp': grp})
    t = d.groupby('leiden').agg(n=('dpt', 'size'), dpt=('dpt', 'mean'), n_upper=('grp', lambda x: int((x == 'upper').sum())),
                                n_deep=('grp', lambda x: int((x == 'deep').sum())))
    t['upper_share'] = t.n_upper / (t.n_upper + t.n_deep).clip(lower=1)
    keep = [k for k in keys if t.loc[k, 'n'] >= min_n]
    idx = [keys.index(k) for k in keep]
    W = np.maximum(P, P.T)[np.ix_(idx, idx)]
    T = minimum_spanning_tree(csr_matrix(np.where(W > 0, 2.0 - W, 0.0)))   # maximum spanning tree of the connectivities
    T = ((T + T.T) > 0).astype(float)
    tk = t.loc[keep].copy()
    root = tk.dpt.idxmin()
    hops, pred = shortest_path(T, directed=False, unweighted=True, indices=keep.index(root), return_predecessors=True)
    tk['hops'] = hops
    tk = tk[np.isfinite(tk.hops) & (tk.index != root)]
    tips = {'L23': tk[tk.upper_share >= thr].sort_values(['hops', 'dpt']).index[-1],      # farthest along the tree (ties: higher DPT)
            'L46': tk[tk.upper_share <= 1 - thr].sort_values(['hops', 'dpt']).index[-1]}
    t['hops'] = pd.Series(hops, index=keep)
    paths = {}
    for br, tip in tips.items():
        j, path = keep.index(tip), []
        while j >= 0:
            path.append(keep[j]); j = pred[j]
        paths[br] = path[::-1]
        assert paths[br][0] == root, f'{br}: tip {tip} not connected to the root {root} in the PAGA tree'
    edges = [(keep[i], keep[j], float(W[i, j])) for i, j in zip(*np.triu(T.toarray()).nonzero())]
    t['in_tree'] = t.index.isin(keep)
    return paths, t, edges


def step_labels(paths):
    """as the published naming (developmental_post_hoc.py): '<step>_<branch>', or '<step>' for clusters on both paths (the root)"""
    lab = {}
    for br, p in paths.items():
        for i, cl in enumerate(p):
            lab[cl] = str(i) if sum(cl in q for q in paths.values()) > 1 else f'{i}_{br}'
    return lab


def match_resolution(ad, n_target, seed=0):
    """Leiden resolution (bisection on [0.02, 2]) giving n_target clusters on the joint graph (published graph: 12 at 0.6)"""
    lo, hi, best = 0.02, 2.0, None
    for _ in range(25):
        r = (lo + hi) / 2
        sc.tl.leiden(ad, resolution=r, random_state=seed, key_added='leiden_m')
        k = ad.obs['leiden_m'].nunique()
        if best is None or abs(k - n_target) < abs(best[1] - n_target):
            best = (r, k)
        if k == n_target:
            break
        lo, hi = (r, hi) if k < n_target else (lo, r)
    sc.tl.leiden(ad, resolution=best[0], random_state=seed)
    print(f'  Leiden resolution {best[0]:.4f} -> {best[1]} clusters (target {n_target})', flush=True)
    return best[0]


## ------------------------------------------------------------------------------------------------------------ arm data
def arm_graph(name, ref, R, n_clusters=None):
    """joint graph (published recipe), Leiden, DPT and MDD PAGA of an arm; STORED = the stored published graph and clusters."""
    o = ref.obs
    if name == 'STORED':
        ad = anndata.AnnData(X=np.zeros((ref.n_obs, 1), np.float32), obs=o[['leiden', 'ordinal_pseudotime']].copy())
        ad.obsm['X_pca'] = ref.obsm['X_pca']; ad.obsp['connectivities'] = ref.obsp['connectivities']; ad.obsp['distances'] = ref.obsp['distances']
        ad.uns['neighbors'] = {'connectivities_key': 'connectivities', 'distances_key': 'distances', 'params': ref.uns['neighbors']['params']}
        ad.obs['leiden'] = ad.obs['leiden'].astype(str)
        U = ref.obsm['X_umap']
    else:
        ## graph, Leiden, UMAP, DPT and PAGA all from one build (the approximate 200-NN graph is not bit-reproducible across processes,
        ## so the Leiden ids of the fig5_branch.py sheets can differ from these); saved in graph.csv.gz
        X = np.load(os.path.join(ARMS_DIR, f'{name}.npy'))
        ad = anndata.AnnData(X=X.astype(np.float32), obs=o[['ordinal_pseudotime', 'ClustersMapped', 'source_or_target']].copy())
        build_graph(ad); sc.tl.umap(ad, random_state=0)
        if n_clusters:
            match_resolution(ad, n_clusters)
        ad.obs['leiden'] = ad.obs['leiden'].astype(str)
        U = ad.obsm['X_umap']
    ad.obs['ordinal_pseudotime'] = o['ordinal_pseudotime'].values.astype(float)
    if name == 'STORED':
        imp = R.imputed
    else:
        labs, _ = label_transfer(ad)
        imp = labs.reindex(ad.obs_names).values.astype(object)
        imp = np.array([x if isinstance(x, str) else None for x in imp], dtype=object)
    dv = dpt(ad)
    if name == 'STORED':
        from scipy.stats import spearmanr
        print('STORED: recomputed DPT vs stored dpt_pseudotime, Spearman', round(spearmanr(dv, o['dpt_pseudotime'].values)[0], 4), flush=True)
    tgt = ~R.src
    keys, P = fc.paga_conn(ad[tgt], ad.obs['leiden'].values[tgt])
    tag = name + (f'_k{n_clusters}' if n_clusters and name != 'STORED' else '')
    os.makedirs(os.path.join(FIG, tag), exist_ok=True)
    pd.DataFrame({'leiden': ad.obs['leiden'].values, 'dpt': dv, 'umap1': U[:, 0], 'umap2': U[:, 1]}, index=ref.obs_names).to_csv(
        os.path.join(FIG, tag, 'graph.csv.gz'))
    return ad.obs['leiden'].values.astype(str), dv, U, keys, P, imp


## ------------------------------------------------------------------------------------------------------------ figures
def paths_figure(U, lei, tgt, paths, edges, t, path, title):
    lab = step_labels(paths)
    fig, ax = plt.subplots(figsize=(5.2, 4.6), constrained_layout=True)
    ax.scatter(U[~tgt, 0], U[~tgt, 1], s=0.4, c='#dedcd6', lw=0, rasterized=True)
    on = np.isin(lei, list(lab)) & tgt
    ax.scatter(U[tgt & ~on, 0], U[tgt & ~on, 1], s=0.5, c='#a9a69e', lw=0, rasterized=True)
    cols = {paths['L23'][0]: '#3b3a36'}
    cmaps = {'L23': plt.cm.Greens, 'L46': plt.cm.Oranges}
    for br, p in paths.items():
        for i, cl in enumerate(p[1:], 1):
            cols[cl] = cmaps[br](0.35 + 0.6 * i / max(len(p) - 1, 1))
    for cl, c in cols.items():
        m = tgt & (lei == cl)
        ax.scatter(U[m, 0], U[m, 1], s=0.7, c=[c], lw=0, rasterized=True)
    cen = {cl: np.median(U[tgt & (lei == cl)], 0) for cl in set(lei[tgt])}
    for a, b, w in edges:
        if a in cen and b in cen:
            on_path = any(a in p and b in p for p in paths.values())
            ax.plot([cen[a][0], cen[b][0]], [cen[a][1], cen[b][1]], color='k' if on_path else '#8a877f', lw=0.6 + 2.5 * w, alpha=0.8 if on_path else 0.4, zorder=3)
    for cl, xy in cen.items():
        s = lab.get(cl, '')
        ax.text(xy[0], xy[1], f'{s}\n({cl})' if s else cl, fontsize=6 if s else 5, ha='center', va='center', zorder=4,
                color='k' if s else '#6b685f', fontweight='bold' if s else 'normal')
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=8, loc='left')
    fig.savefig(path, dpi=200); plt.close(fig)


def paga_figure(U, lei, imp, R, tgt, keys, P, paths, path, title):
    """Fig. 5b layout (fig5_candidates.panel): developmental data, MDD imputed, MDD PAGA graph (pies = imputed labels); branch steps
    labelled on the PAGA nodes (root outlined)"""
    fig, ax3 = plt.subplots(1, 3, figsize=(13, 4.6), layout='constrained')
    fc.panel(ax3, U, lei, imp, R, tgt, (keys, P))
    lab = step_labels(paths); t = np.where(tgt)[0]
    for cl, s in lab.items():
        c = U[t][lei[t] == cl].mean(0)
        ax3[2].annotate(s, c, xytext=(6, 6), textcoords='offset points', fontsize=7, fontweight='bold', zorder=5,
                        color='k' if s == '0' else ('#1a7a3a' if 'L23' in s else ('#b5520f' if 'L46' in s else 'k')))
    c = U[t][lei[t] == paths['L23'][0]].mean(0)
    ax3[2].add_patch(plt.matplotlib.patches.Circle(c, np.ptp(U[t], axis=0).max() * 0.075, fill=False, lw=1.2, ls='--', ec='k', zorder=4))
    for a in ax3:
        a.set_aspect('auto')
    from fig5_candidates import COL, DEV
    ax3[0].legend(handles=[plt.Line2D([], [], ls='', marker='o', color=COL[d], label=d) for d in DEV], fontsize=6.5, frameon=False, loc='best')
    fig.suptitle(title + '  |  PAGA: MDD subgraph, edges > 0.05; labels = branch steps (0 = root, dashed circle)', x=0.01, ha='left', fontsize=9)
    fig.savefig(path, dpi=180); plt.close(fig)


def panel_5e(axes, o, paths, lab, ct=None, sex='female'):
    for j, br in enumerate(['L23', 'L46']):
        path = paths[br]
        for i, mod in enumerate(['RNA', 'ATAC']):
            ax = axes[i, j]
            t = per_cluster(o[(o.Sex == sex) & (o.modality == mod)], 'pt', path); draw(ax, t, ls='-' if mod == 'RNA' else '--')
            if ct is not None:
                marks(ax, t, path, ct[(ct.figure == 'fig5e') & (ct.sex == sex) & (ct.modality == mod)])
            ax.set_xticks(range(len(path))); ax.set_xticklabels([lab[c] for c in path], rotation=45, fontsize=6.5)
            ax.set_title(f'{br}\n{mod}' if i == 0 else mod, fontsize=8)
            if j == 0:
                ax.set_ylabel('ordinal pseudotime')
            if i == 1:
                ax.set_xlabel('leiden')


def panel_5g(axes, e, paths, lab, ct=None, sex='female', mod='RNA'):
    dd = e[(e.Sex == sex) & (e.modality == mod)]
    for j, br in enumerate(['L23', 'L46']):
        path = paths[br]
        t = per_cluster(dd, 'score', path); draw(axes[j], t)
        if ct is not None:
            marks(axes[j], t, path, ct[(ct.figure == 'fig5g') & (ct.sex == sex) & (ct.modality == mod)])
        axes[j].set_xticks(range(len(path))); axes[j].set_xticklabels([lab[c] for c in path], rotation=45, fontsize=6.5)
        axes[j].set_title(br, fontsize=8); axes[j].set_xlabel('leiden')
    axes[0].set_ylabel('EGR1 cell score')


def marks(ax, t, path, ct):
    for i, cl in enumerate(path):
        z = t[t.step == i]; r = ct[ct.leiden == cl]
        if len(z) and len(r) and r.p.iloc[0] < 0.05:
            ax.text(i, float((z['mean'] + z['sem']).max()), '**' if r.bh_within_panel.iloc[0] < 0.05 else '*', ha='center', va='bottom', fontsize=10)


def save(fig, path):
    for ext in ['png', 'pdf']:
        fig.savefig(f'{path}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


## ------------------------------------------------------------------------------------------------------------ main
def run_arm(name, ref, R, o0, e0, grp, a):
    tag = name + (f'_k{a.n_clusters}' if a.n_clusters and name != 'STORED' else '')
    out = os.path.join(FIG, tag); os.makedirs(out, exist_ok=True)
    tgt = ~R.src
    lei, dv, U, keys, P, imp = arm_graph(name, ref, R, a.n_clusters)
    paths, t, edges = branch_paths(list(lei[tgt]), dv[tgt], grp[tgt], keys, P, min_n=a.min_n)
    lab = step_labels(paths)
    print(name, 'paths', paths, flush=True)
    t['pt'] = pd.Series(ref.obs['ordinal_pseudotime'].values[tgt].astype(float)).groupby(lei[tgt]).mean()
    t['step'] = t.index.map(lambda c: lab.get(c, ''))
    t.reset_index().to_csv(os.path.join(out, 'paths.csv'), index=False)
    paths_figure(U, lei, tgt, paths, edges, t, os.path.join(out, 'paths.png'),
                 f'{name}: MDD branch paths (PAGA maximum spanning tree; root = lowest mean DPT; tips = farthest layer-dominated leaves)\n'
                 f'L2/3: {" ".join(paths["L23"])}   L4-6: {" ".join(paths["L46"])}  (Leiden ids)')
    paga_figure(U, lei, imp, R, tgt, keys, P, paths, os.path.join(out, 'fig5b_paga.png'), a.titles_d.get(name, name))
    root = paths['L23'][0]; m = tgt & (lei == root); mj = lei == root
    print(f"{tag} root cluster {root}: {int(m.sum())} MDD nuclei ({m.sum() / tgt.sum():.1%}), imputed fetal (RG/IPC/EN-fetal) "
          f"{np.isin(imp[m], ['RG', 'IPC', 'EN-fetal-early', 'EN-fetal-late']).mean():.2f}, imputed RG {np.mean(imp[m] == 'RG'):.2f}; PFC_Zhu nuclei in "
          f"the joint cluster {int((mj & R.src).sum())}, of which RG/IPC {np.isin(R.lab[mj & R.src], ['RG', 'IPC']).mean():.2f}", flush=True)
    if a.paga_only:
        return None
    cl_of = pd.Series(lei[tgt], index=ref.obs_names[tgt])
    on = sorted(set(paths['L23']) | set(paths['L46']))
    o = o0.copy(); o['leiden'] = cl_of.reindex(o.index).values; o = o[o.leiden.isin(on)]
    e = e0.copy(); e['leiden'] = cl_of.reindex(e.index).values; e = e[e.leiden.isin(on)]
    ## donor-level per-cluster tests (marks)
    rows = []
    for sex in ['female', 'male']:
        for mod in ['RNA', 'ATAC']:
            rows.append(cluster_tests(o[(o.Sex == sex) & (o.modality == mod)], 'pt', on).assign(figure='fig5e', sex=sex, modality=mod))
            rows.append(cluster_tests(e[(e.Sex == sex) & (e.modality == mod)], 'score', on).assign(figure='fig5g', sex=sex, modality=mod))
    ct = pd.concat(rows)
    ct['panel'] = np.where(ct.figure == 'fig5e', ct.figure + '_' + ct.sex, ct.figure + '_' + ct.sex + '_' + ct.modality)
    ct['bh_within_panel'] = ct.groupby('panel')['p'].transform(lambda x: bh(x.values))
    ct['step'] = ct.leiden.map(lab)
    ct.to_csv(os.path.join(out, 'cluster_tests.csv'), index=False)
    ## tier 3 (caption numbers)
    t3 = pd.concat([tier3(o, 'pt', 'fig5e_pseudotime'), tier3(e, 'score_z', 'fig5g_egr1', rna_only=True)]).assign(arm=tag)
    t3.to_csv(os.path.join(out, 'tier3.csv'), index=False)
    for sex in ['female', 'male']:
        fig, axes = plt.subplots(2, 2, figsize=(4.6, 4.4), constrained_layout=True)
        panel_5e(axes, o, paths, lab, ct, sex); axes[0, 1].legend(fontsize=6.5, frameon=False); save(fig, os.path.join(out, f'fig5e_{sex}'))
        for mod, fn in [('RNA', f'fig5g_{sex}'), ('ATAC', f'fig5g_atac_{sex}')]:
            fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.3), sharey=True, constrained_layout=True)
            panel_5g(axes, e, paths, lab, ct, sex, mod); axes[1].legend(fontsize=6.5, frameon=False, loc='best'); save(fig, os.path.join(out, fn))
    return dict(name=name, tag=tag, paths=paths, lab=lab, o=o, e=e, ct=ct, t3=t3)


def sheets(res, titles, suffix=''):
    """one sheet per figure x sex, rows = arms (5e: L23 RNA, L46 RNA, L23 ATAC, L46 ATAC; 5g: L23, L46 RNA)"""
    for sex in ['female', 'male']:
        fig = plt.figure(figsize=(12, 2.9 * len(res)), layout='constrained')
        for sf, x in zip(np.atleast_1d(fig.subfigures(len(res), 1)), res):
            ax = sf.subplots(1, 4); ax2 = np.array([[ax[0], ax[1]], [ax[2], ax[3]]])
            panel_5e(ax2, x['o'], x['paths'], x['lab'], x['ct'], sex)
            f = x['t3'][(x['t3'].outcome == 'fig5e_pseudotime') & (x['t3'].sex == sex) & (x['t3'].model == 'joint LMM + age + PMI + pH')]
            sf.suptitle(f"{titles.get(x['name'], x['name'])}   (tier-3 joint LMM, case - control {f.effect.iloc[0]:+.2f}, p = {f.p.iloc[0]:.2g})",
                        x=0.01, ha='left', fontsize=8.5, fontweight='bold')
            ax[1].legend(fontsize=6.5, frameon=False)
        fig.savefig(os.path.join(FIG, f'sheet_fig5e_{sex}{suffix}.png'), dpi=160); plt.close(fig)
        fig = plt.figure(figsize=(7, 2.6 * len(res)), layout='constrained')
        for sf, x in zip(np.atleast_1d(fig.subfigures(len(res), 1)), res):
            ax = sf.subplots(1, 2, sharey=True)
            panel_5g(ax, x['e'], x['paths'], x['lab'], x['ct'], sex, 'RNA')
            f = x['t3'][(x['t3'].outcome == 'fig5g_egr1') & (x['t3'].sex == sex) & (x['t3'].model == 'RNA-only LMM + age + PMI + pH')]
            sf.suptitle(f"{titles.get(x['name'], x['name'])}  (RNA LMM {f.effect.iloc[0]:+.2f} SD, p = {f.p.iloc[0]:.2g})", x=0.01, ha='left',
                        fontsize=8, fontweight='bold')
            ax[1].legend(fontsize=6.5, frameon=False)
        fig.savefig(os.path.join(FIG, f'sheet_fig5g_{sex}{suffix}.png'), dpi=160); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arms', nargs='+', required=True); p.add_argument('--titles', nargs='*', default=[])
    p.add_argument('--min_n', type=int, default=30); p.add_argument('--no_sheets', action='store_true')
    p.add_argument('--n_clusters', type=int, default=None, help='Leiden resolution matched to this number of joint clusters (published '
                   'graph: 12) instead of the published resolution 0.6; outputs fig5eg/<arm>_k<N>/')
    p.add_argument('--sheet_suffix', default='')
    p.add_argument('--paga_only', action='store_true', help='paths and Fig. 5b PAGA panels only (no tests, no 5e/g panels)')
    a = p.parse_args()
    titles = dict(t.split('=', 1) for t in a.titles); a.titles_d = titles
    os.makedirs(FIG, exist_ok=True)
    ref = load_reference(); R = fc.Reference(ref)
    layer = ref.obs.SubClusters.astype(str).str.extract(r'_(L\d\d)_')[0].fillna('none').values
    grp = np.array([GROUP.get(l, '') for l in layer])
    o0 = target_obs(); o0['modality'] = o0['modality'].astype(str)
    e0 = egr1_obs()
    res = [run_arm(n, ref, R, o0, e0, grp, a) for n in a.arms]
    if a.paga_only:
        return
    t3 = pd.concat([x['t3'] for x in res])
    keep = t3.model.isin(['joint LMM + age + PMI + pH', 'RNA-only LMM + age + PMI + pH'])
    pd.set_option('display.width', 220)
    print(t3[keep][['arm', 'outcome', 'model', 'sex', 'n_nuclei', 'n_donors', 'effect', 'p']].round(4).to_string(index=False))
    for x in res:
        c = x['ct']; print(x['tag'], 'nominal marks:', c[c.p < 0.05][['figure', 'sex', 'modality', 'step', 'effect', 'p', 'bh_within_panel']].round(4).to_string(index=False))
    if not a.no_sheets and len(res) > 1:
        sheets(res, titles, a.sheet_suffix)
    print('outputs in', FIG)


if __name__ == '__main__':
    main()
