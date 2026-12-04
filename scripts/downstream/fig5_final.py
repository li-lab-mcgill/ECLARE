"""
Final Fig. 5 panels from ONE fixed graph of one embedding (2026-12-01; arm Lw01e8s0_off = KD-CLIP student MMD 0.1 clean-pass, 8 epochs,
seed 0, original teacher, dropout off at inference).

Graph (published recipe, dev_mdd.build_graph: PCA 30, PCs to 66% variance, 200-NN, UMAP connectivities) is built once and cached in
fig5_final/<arm>/graph.h5ad; every later call loads it (the approximate kNN is not bit-reproducible across processes).
Drawings: UMAP as published (spectral init) and UMAP initialised at the first two PCs with min_dist 1.0 ('pcinit').
Labels: developmental label of each MDD nucleus = majority of its 10 nearest PFC_Zhu nuclei (dev_mdd.label_transfer).
DPT: joint graph, root cell group = joint Leiden cluster (resolution --joint_res, published rule) with the lowest mean ordinal pseudotime.
Branch clusters (Fig. 5d/e/g):
  --cluster joint   Leiden on the joint PFC_Zhu + MDD graph (published), resolution matched to --n_clusters joint clusters
  --cluster mdd     Leiden on the MDD subgraph of the same joint graph (the developmental nuclei, which make up most of the diffuse
                    fetal root area, then do not take part in the partition of MDD nuclei), resolution matched to --n_clusters MDD clusters
  then PAGA of the MDD clusters and the branch rule of fig5eg_branch.py (maximum spanning tree, root = lowest mean DPT, tips = farthest
  upper / deep layer-dominated clusters).
--scan: table of root / branch metrics over cluster counts for both clusterings (no figures).
Figures (fig5_final/<arm>/<tag>/): fig5b[_pcinit] (developmental data | MDD imputed | MDD PAGA, larger markers), fig5d[_pcinit] (MDD nuclei
by branch cluster with step labels), fig5e_{female,male}, fig5g_{female,male}, fig5g_atac_{female,male} (as fig5eg_branch.py: case vs
control mean +- s.e.m. per cluster along each branch, donor-level per-cluster LMM marks), tier3.csv, cluster_tests.csv, paths.csv.
2026-12-02 (canvas notes fig5b/5d/5e/5g-j9): Fig. 5b panel titles 12 pt and centred, cell-type legend 10 pt, PAGA step labels 11 pt
with a white outline, markers 10 (was 4), branch paths drawn on the PAGA graph as arrows coloured by branch (L2/3 green, L4-6 orange;
width = PAGA connectivity as before) so the branch composition reads without Fig. 5d; Fig. 5d title as 5b; Fig. 5e / 5g without the
per-cluster marks (cluster_tests.csv still written, nominal p there), integer y ticks, Fig. 5e taller (4.3 x 5.4 in).
  python fig5_final.py --arm Lw01e8s0_off --scan
  python fig5_final.py --arm Lw01e8s0_off --cluster mdd --n_clusters 11
"""
import os, sys, argparse, warnings
os.environ.setdefault('MKL_THREADING_LAYER', 'GNU'); os.environ.setdefault('MPLBACKEND', 'Agg'); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, anndata, scanpy as sc, matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import MaxNLocator
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dev_mdd import load_reference, build_graph, label_transfer
from dev_mdd_stats import target_obs, egr1_obs, bh
from tiered_inference import tier3
import fig5_candidates as fc
from fig5_candidates import COL, DEV
from fig5_branch import OUT, ARMS_DIR, GROUP
from fig5eg_branch import branch_paths, step_labels, panel_5e, panel_5g, save
from fig5eg_panels import cluster_tests

plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
FINAL = os.path.join(OUT, 'fig5_final')
EARLY = ['RG', 'IPC']
BRANCH_COL = {'L23': '#1a7a3a', 'L46': '#b5520f'}  # step-label colours of the PAGA panel
TITLE_FS, LEGEND_FS, STEP_FS = 17, 15, 15   # 2026-12-04 canvas note fig5b-r4 (12-03: 14, 12, 13; before: 12, 10, 11)


## ------------------------------------------------------------------------------------------------------------ fixed graph
def fixed_graph(arm, ref):
    d = os.path.join(FINAL, arm); os.makedirs(d, exist_ok=True); f = os.path.join(d, 'graph.h5ad')
    if os.path.exists(f):
        ad = anndata.read_h5ad(f); print('loaded fixed graph', f, flush=True); return ad
    X = np.load(os.path.join(ARMS_DIR, f'{arm}.npy')).astype(np.float32)
    ad = anndata.AnnData(X=X, obs=ref.obs[['ordinal_pseudotime', 'ClustersMapped', 'source_or_target', 'Condition', 'modality']].copy())
    ad.obs_names = np.arange(ad.n_obs).astype(str)
    for c in ['ClustersMapped', 'source_or_target', 'Condition', 'modality']:
        ad.obs[c] = ad.obs[c].astype(str)
    n_pcs = build_graph(ad); ad.uns['n_pcs_66'] = n_pcs
    sc.tl.umap(ad, random_state=0); ad.obsm['X_umap_pub'] = ad.obsm['X_umap'].copy()
    pc = ad.obsm['X_pca'][:, :2]; ad.obsm['X_pc2'] = (pc - pc.mean(0)) / pc.std(0)
    sc.tl.umap(ad, init_pos='X_pc2', min_dist=1.0, random_state=0); ad.obsm['X_umap_pcinit'] = ad.obsm['X_umap'].copy()
    labs, means = label_transfer(ad)
    ad.obs['imputed'] = labs.reindex(ad.obs_names).fillna('').astype(str).values   # '' = PFC_Zhu nuclei (no imputation)
    ad.obs['neighbour_pt'] = means.reindex(ad.obs_names).values
    ad.obs['leiden'] = ad.obs['leiden'].astype(str)
    ad.write_h5ad(f); print('built and saved fixed graph', f, 'n_pcs', n_pcs, flush=True)
    return ad


def merge_small(ad, key, min_size):
    """merge clusters with < min_size nuclei into the cluster holding most of their graph (connectivity) weight"""
    lab = ad.obs[key].astype(str).values.copy(); C = ad.obsp['connectivities'].tocsr()
    while True:
        cnt = pd.Series(lab).value_counts(); small = cnt[cnt < min_size].index.tolist()
        if not small or len(cnt) == 1:
            break
        cl = small[0]; m = np.where(lab == cl)[0]
        w = pd.Series(np.asarray(C[m].sum(0)).ravel()).groupby(lab).sum().drop(cl, errors='ignore')
        lab[m] = w.idxmax()
    ad.obs[key] = lab


def leiden_matched(ad, n_target, key, lo=0.01, hi=3.0, min_size=0):
    best = None
    for _ in range(30):
        r = (lo + hi) / 2
        sc.tl.leiden(ad, resolution=r, random_state=0, key_added=key)
        if min_size:
            merge_small(ad, key, min_size)
        k = ad.obs[key].nunique()
        if best is None or abs(k - n_target) < abs(best[1] - n_target):
            best = (r, k)
        if k == n_target:
            break
        lo, hi = (r, hi) if k < n_target else (lo, r)
    sc.tl.leiden(ad, resolution=best[0], random_state=0, key_added=key)
    if min_size:
        merge_small(ad, key, min_size)
    ad.obs[key] = ad.obs[key].astype(str)
    return best


def dpt_joint(ad, joint_res):
    sc.tl.leiden(ad, resolution=joint_res, random_state=0, key_added='leiden_dpt')
    root_cl = ad.obs.groupby('leiden_dpt', observed=True)['ordinal_pseudotime'].mean().idxmin()
    m = (ad.obs['leiden_dpt'] == root_cl).values
    X = ad.obsm['X_pca']; c = X[m].mean(0); d = np.linalg.norm(X - c, axis=1)
    ad.uns['iroot'] = int(np.argmin(np.where(m, d, np.inf)))
    if 'X_diffmap' not in ad.obsm:
        sc.tl.diffmap(ad, n_comps=20)
    sc.tl.dpt(ad, n_dcs=20)
    return ad.obs['dpt_pseudotime'].values.astype(float)


def clusters_two_level(ad, dv, grp, joint_res, n_branch, res=None):
    """root = root cluster of the joint Leiden partition at joint_res (published recipe; branch rule of fig5eg_branch.py); the other MDD
    nuclei are re-clustered (Leiden on their MDD subgraph) at a resolution matched to n_branch clusters, so the diffuse root area does not
    take part in the finer partition. Returns labels (root = 'R'), (resolution, k)"""
    tgt = (ad.obs.source_or_target == 'target').values
    sc.tl.leiden(ad, resolution=joint_res, random_state=0, key_added='leiden_j')
    lab_j = ad.obs['leiden_j'].astype(str).values.astype(object)
    _, paths_j, *_ = analyse(ad, lab_j, dv, grp, 'dpt')
    root = paths_j['L23'][0]
    rest = tgt & (lab_j != root)
    sub = ad[rest].copy()
    if res is None:
        r = leiden_matched(sub, n_branch, 'leiden_b')
    else:
        sc.tl.leiden(sub, resolution=res, random_state=0, key_added='leiden_b'); sub.obs['leiden_b'] = sub.obs['leiden_b'].astype(str)
        r = (res, sub.obs['leiden_b'].nunique())
    lab = np.full(ad.n_obs, None, dtype=object)
    lab[tgt & (lab_j == root)] = 'R'; lab[rest] = sub.obs['leiden_b'].values
    print(f'two-level: root = joint cluster {root} at resolution {joint_res} ({int((tgt & (lab_j == root)).sum())} MDD nuclei); '
          f'{int(rest.sum())} other MDD nuclei -> {r[1]} clusters at resolution {r[0]:.4f}', flush=True)
    return lab, r


def clusters_per_branch(ad, dv, grp, joint_res, n_per_branch):
    """root and branch membership from the joint Leiden partition at joint_res (published recipe, branch rule of fig5eg_branch.py);
    the MDD nuclei of each branch (its clusters after the root) are then divided into n_per_branch clusters by Leiden on that branch's
    subgraph (resolution matched per branch). MDD clusters on neither branch keep their joint cluster. Returns labels, (resolutions, k)"""
    tgt = (ad.obs.source_or_target == 'target').values
    sc.tl.leiden(ad, resolution=joint_res, random_state=0, key_added='leiden_j')
    lab_j = ad.obs['leiden_j'].astype(str).values.astype(object)
    _, paths_j, *_ = analyse(ad, lab_j, dv, grp, 'dpt')
    root = paths_j['L23'][0]
    lab = np.full(ad.n_obs, None, dtype=object)
    lab[tgt] = np.array(['J' + x for x in lab_j[tgt]], dtype=object); lab[tgt & (lab_j == root)] = 'R'
    res = {}
    for br, path in paths_j.items():
        m = tgt & np.isin(lab_j, path[1:])
        sub = ad[m].copy()
        r = leiden_matched(sub, n_per_branch, 'leiden_b', min_size=50); res[br] = r   # fragments < 50 nuclei merged into a neighbour
        lab[m] = np.array([f'{br}_{x}' for x in sub.obs['leiden_b'].values], dtype=object)
        print(f'per-branch: {br} clusters {path[1:]} ({int(m.sum())} MDD nuclei) -> {r[1]} clusters at resolution {r[0]:.4f}', flush=True)
    print(f'per-branch: root = joint cluster {root} ({int((tgt & (lab_j == root)).sum())} MDD nuclei)', flush=True)
    return lab, (np.mean([v[0] for v in res.values()]), sum(v[1] for v in res.values()))


def clusters(ad, mode, n, res=None):
    """returns MDD cluster labels for all nuclei (None for PFC_Zhu with mode mdd) and (resolution, k)"""
    tgt = (ad.obs.source_or_target == 'target').values
    sub = ad if mode == 'joint' else ad[tgt].copy()
    if res is None:
        r = leiden_matched(sub, n, 'leiden_b')
    else:
        sc.tl.leiden(sub, resolution=res, random_state=0, key_added='leiden_b'); sub.obs['leiden_b'] = sub.obs['leiden_b'].astype(str)
        r = (res, sub.obs['leiden_b'].nunique())
    if mode == 'joint':
        lab = sub.obs['leiden_b'].values.astype(object)
    else:
        lab = np.full(ad.n_obs, None, dtype=object); lab[tgt] = sub.obs['leiden_b'].values
    return lab, r


def analyse(ad, lab, dv, grp, root_rule='dpt'):
    """root_rule 'dpt': root = lowest-DPT cluster (fig5eg_branch.py); 'junction': root = the cluster where the two branch paths diverge,
    clusters on both paths before it become side clusters of the root (as published cluster 2, attached to root 5 and on neither branch)"""
    tgt = (ad.obs.source_or_target == 'target').values
    lt = lab[tgt].astype(str)
    keys, P = fc.paga_conn(ad[tgt], lt)
    paths, t, edges = branch_paths(list(lt), dv[tgt], grp[tgt], keys, P)
    L, D = paths['L23'], paths['L46']; trunk = 0
    while trunk + 1 < min(len(L), len(D)) and L[trunk + 1] == D[trunk + 1]:
        trunk += 1
    side = []
    if root_rule == 'junction' and trunk > 0:
        side = L[:trunk]; L, D = L[trunk:], D[trunk:]; paths = {'L23': L, 'L46': D}
    imp = ad.obs['imputed'].values[tgt]; early = np.isin(imp, EARLY)
    root = L[0]; sh = lambda cl: float(early[lt == cl].mean())
    t['early'] = [sh(c) for c in t.index]
    t['fetal'] = [float(np.isin(imp[lt == c], ['RG', 'IPC', 'EN-fetal-early', 'EN-fetal-late']).mean()) for c in t.index]
    row = dict(n_mdd_clusters=len(keys), trunk=trunk, len_L23=len(L) - 1, len_L46=len(D) - 1, root_mdd_share=float((lt == root).mean()),
               root_early=sh(root), first_early_L23=sh(L[1]) if len(L) > 1 else np.nan, first_early_L46=sh(D[1]) if len(D) > 1 else np.nan,
               path_early_max=max(sh(c) for c in set(L + D) - {root}), early_in_root=float(early[lt == root].sum() / max(early.sum(), 1)),
               n_off_path=len(set(keys) - set(L + D)), side=' '.join(side), paths=f"L23 {'-'.join(L)} | L46 {'-'.join(D)}")
    return row, paths, t, edges, keys, P


## ------------------------------------------------------------------------------------------------------------ figures
def type_order(idx, labels, rank):
    """Indices sorted so that cell types with a later median pseudotime are drawn first (background) and RG last (foreground); random
    order within a cell type (2026-12-03 canvas note fig5b-r4, replaces the global shuffle)."""
    r = np.random.default_rng(0).permutation(idx)
    key = np.array([rank.get(l, -1) if isinstance(l, str) else 10 ** 6 for l in labels[r]])
    return r[np.argsort(-key, kind='stable')]


def scatter_panels(ax3, U, lab, imp, src_lab, tgt, keys, P, paths, s, rank):
    src = ~tgt
    r0 = type_order(np.where(src)[0], src_lab, rank); r1 = type_order(np.where(tgt)[0], imp, rank)
    ax3[0].scatter(U[r0, 0], U[r0, 1], c=[COL.get(l, '#bbbbbb') for l in src_lab[r0]], s=s, lw=0, rasterized=True)
    ax3[0].set_title('developmental data', fontsize=TITLE_FS, loc='center')
    ax3[1].scatter(U[r1, 0], U[r1, 1], c=[COL.get(l, '#bbbbbb') if isinstance(l, str) else '#bbbbbb' for l in imp[r1]], s=s, lw=0, rasterized=True)
    ax3[1].set_title('MDD data (imputed)', fontsize=TITLE_FS, loc='center')
    ax = ax3[2]; t = np.where(tgt)[0]; lt = lab[t].astype(str)
    cents = {k: U[t][lt == k].mean(0) for k in keys}; span = np.ptp(U[t], axis=0).max()
    n = {k: (lt == k).sum() for k in keys}
    rad = {k: span * (0.03 + 0.03 * np.sqrt(n[k] / max(n.values()))) for k in keys}
    on_path = {}; segs = []
    for br, path in paths.items():
        for a_, b_ in zip(path[:-1], path[1:]):
            on_path[frozenset((a_, b_))] = (br, a_, b_)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            w = max(P[i, j], P[j, i])
            lw = 0.4 + 3.6 * w / P.max()
            e = on_path.get(frozenset((keys[i], keys[j])))
            ## 2026-12-03 (canvas note fig5b-r4): plain black PAGA edges, thicker (as the submitted panel); the branch arrows live in Fig. 5d
            if e is not None or w > 0.05:
                a, b = cents[keys[i]], cents[keys[j]]
                ax.plot([a[0], b[0]], [a[1], b[1]], color='black', lw=1.2 + 5.3 * w / P.max(), zorder=1, solid_capstyle='round')
                segs.append((a, b))
    for k in keys:
        c = Counter([l for l in imp[t][lt == k] if isinstance(l, str)]); fr = np.array([c.get(d, 0) for d in DEV], float)
        if fr.sum() == 0:
            continue
        start = 90.0
        for d, f in zip(DEV, fr / fr.sum()):
            if f > 0:
                ax.add_patch(plt.matplotlib.patches.Wedge(cents[k], rad[k], start, start + 360 * f, facecolor=COL[d], edgecolor='white', lw=0.3, zorder=2))
                start += 360 * f
    lab_s = step_labels(paths)
    ## 2026-12-04 canvas note fig5b-r4: black step labels placed just outside each pie, on the side facing away from the graph centre
    ## (no overlap with the pie charts); the branch colour key is dropped (the labels name the branch)
    ax.set_xlim(*ax3[1].get_xlim()); ax.set_ylim(*ax3[1].get_ylim())
    place_labels(ax, lab_s, cents, rad, segs, keys)
    ax.set_xlim(*ax3[1].get_xlim()); ax.set_ylim(*ax3[1].get_ylim()); ax.set_title('MDD data - PAGA graph', fontsize=TITLE_FS, loc='center')
    for a in ax3:
        a.set_xticks([]); a.set_yticks([])
    ax3[0].legend(handles=[plt.Line2D([], [], ls='', marker='o', ms=10, color=COL[d], label=d) for d in DEV], fontsize=LEGEND_FS, frameon=False,
                  loc='lower right', bbox_to_anchor=(1.03, -0.02), handletextpad=0.2, borderaxespad=0.1)


def place_labels(ax, lab_s, cents, rad, segs, keys):
    """Step labels of the PAGA panel (2026-12-04 canvas note fig5b-r4): black, outside the pie charts. For each label, 8 positions around
    its pie are scored (overlap with any pie, edge segments, labels already placed, the axes frame; small preference for pointing away
    from the graph centre) and the best is kept."""
    fig = ax.figure; fig.canvas.draw(); rend = fig.canvas.get_renderer(); inv = ax.transData.inverted()
    xl, yl = ax.get_xlim(), ax.get_ylim(); g = np.mean([cents[k] for k in keys], 0); placed = []
    def rect_circle(cx, cy, w, h, c, r):
        dx = max(abs(c[0] - cx) - w / 2, 0); dy = max(abs(c[1] - cy) - h / 2, 0); return dx * dx + dy * dy < r * r
    for cl, st in sorted(lab_s.items(), key=lambda kv: -rad[kv[0]]):
        t = ax.text(0, 0, st, fontsize=STEP_FS, fontweight='bold'); bb = t.get_window_extent(rend); t.remove()
        p0, p1 = inv.transform((0, 0)), inv.transform((bb.width, bb.height)); w, h = abs(p1[0] - p0[0]) * 1.08, abs(p1[1] - p0[1]) * 1.15
        c = cents[cl]; away = c - g; away = away / (np.linalg.norm(away) + 1e-12)
        best = None
        for ang in np.deg2rad(np.arange(0, 360, 45)):
            u = np.array([np.cos(ang), np.sin(ang)])
            cx = c[0] + u[0] * (rad[cl] * 1.08 + w / 2); cy = c[1] + u[1] * (rad[cl] * 1.08 + h / 2)
            pen = 0.0
            for k in keys:
                if rect_circle(cx, cy, w, h, cents[k], rad[k] * 1.03):
                    pen += 10
            for a_, b_ in segs:
                for f in np.linspace(0, 1, 40):
                    q = a_ + f * (b_ - a_)
                    pen += 0.5 * (abs(q[0] - cx) < w / 2 and abs(q[1] - cy) < h / 2)
            for (px, py, pw, ph) in placed:
                pen += 10 * (abs(px - cx) < (pw + w) / 2 and abs(py - cy) < (ph + h) / 2)
            lo_x, hi_x = sorted(xl); lo_y, hi_y = sorted(yl)
            pen += 5 * (cx - w / 2 < lo_x or cx + w / 2 > hi_x or cy - h / 2 < lo_y or cy + h / 2 > hi_y)
            pen += 0.5 * (1 - float(u @ away))
            if best is None or pen < best[0]:
                best = (pen, cx, cy)
        placed.append((best[1], best[2], w, h))
        ax.text(best[1], best[2], st, fontsize=STEP_FS, fontweight='bold', zorder=5, color='k', ha='center', va='center',
                path_effects=[patheffects.withStroke(linewidth=3, foreground='white')])


def fig5d(ax, U, lab, tgt, paths, s):
    t = np.where(tgt)[0]; lt = lab[t].astype(str)
    lab_s = step_labels(paths); root = paths['L23'][0]
    cmaps = {'L23': plt.cm.Greens, 'L46': plt.cm.Oranges}; cols = {root: '#3b3a36'}
    for br, p in paths.items():
        for i, cl in enumerate(p[1:], 1):
            if cl not in cols:
                cols[cl] = cmaps[br](0.35 + 0.6 * i / max(len(p) - 1, 1))
    order = np.random.default_rng(2).permutation(len(t))
    ax.scatter(U[t][order, 0], U[t][order, 1], c=[cols.get(c, '#c9c6bd') for c in lt[order]], s=s, lw=0, rasterized=True)
    for cl, st in lab_s.items():
        c = np.median(U[t][lt == cl], 0)
        ax.text(c[0], c[1], st, fontsize=8, fontweight='bold', ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.75))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title('MDD data - Leiden clusters along the two branches', fontsize=TITLE_FS, loc='center')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', default='Lw01e8s0_off'); p.add_argument('--scan', action='store_true')
    p.add_argument('--cluster', choices=['joint', 'mdd', 'two_level', 'per_branch'], default='per_branch'); p.add_argument('--n_clusters', type=int, default=11)
    p.add_argument('--joint_res', type=float, default=0.1128, help='joint Leiden resolution of the DPT root cell group (9 clusters)')
    p.add_argument('--marker', type=float, default=16.0, help='marker size of the Fig. 5b / 5d scatter plots (4 until 2026-12-02, 10 until 12-03)')
    p.add_argument('--no_tests', action='store_true')
    p.add_argument('--eg_only', action='store_true', help='only redraw Fig. 5e / 5g (no 5b / 5d figures, no tests; CSVs untouched)')
    p.add_argument('--no_stamp', action='store_true', help='omit the model / clustering suptitle of Fig. 5b (no-stamps rule, 2026-12-02)')
    p.add_argument('--root', choices=['dpt', 'junction'], default='junction')
    p.add_argument('--res', type=float, default=None, help='Leiden resolution for the branch clusters (instead of matching --n_clusters)')
    a = p.parse_args()
    ref = load_reference()
    ad = fixed_graph(a.arm, ref)
    tgt = (ad.obs.source_or_target == 'target').values
    layer = ref.obs.SubClusters.astype(str).str.extract(r'_(L\d\d)_')[0].fillna('none').values
    grp = np.array([GROUP.get(l, '') for l in layer])
    dv = dpt_joint(ad, a.joint_res)
    if a.scan:
        rows = []
        grids = {'joint': [0.09, 0.1128, 0.13, 0.15, 0.17, 0.19, 0.22], 'mdd': [0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.23, 0.26, 0.3]}
        for mode, grid in grids.items():
            sub = ad if mode == 'joint' else ad[tgt].copy()
            for r in grid:
                sc.tl.leiden(sub, resolution=r, random_state=0, key_added='leiden_b')
                if mode == 'joint':
                    lab = sub.obs['leiden_b'].astype(str).values.astype(object)
                else:
                    lab = np.full(ad.n_obs, None, dtype=object); lab[tgt] = sub.obs['leiden_b'].astype(str).values
                try:
                    row, *_ = analyse(ad, lab, dv, grp)
                except Exception as e:
                    row = dict(error=str(e)[:80])
                rows.append(dict(cluster=mode, resolution=r, k=sub.obs['leiden_b'].nunique(), **row))
                print(rows[-1], flush=True)
        s = pd.DataFrame(rows); s.to_csv(os.path.join(FINAL, a.arm, 'scan.csv'), index=False)
        pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 80)
        print(s.drop(columns=['paths'], errors='ignore').round(3).to_string(index=False))
        print(s[['cluster', 'resolution', 'paths']].to_string(index=False))
        return
    if a.cluster == 'per_branch':
        lab, (r, k) = clusters_per_branch(ad, dv, grp, a.joint_res, a.n_clusters)
    elif a.cluster == 'two_level':
        lab, (r, k) = clusters_two_level(ad, dv, grp, a.joint_res, a.n_clusters, a.res)
    else:
        lab, (r, k) = clusters(ad, a.cluster, a.n_clusters, a.res)
    row, paths, t, edges, keys, P = analyse(ad, lab, dv, grp, a.root)
    tag = f'{a.cluster}{k}_r{r:.3f}'; out = os.path.join(FINAL, a.arm, tag); os.makedirs(out, exist_ok=True)
    print(tag, f'resolution {r:.4f} -> {k}', row, flush=True)
    lab_s = step_labels(paths)
    t['step'] = t.index.map(lambda c: lab_s.get(c, '')); t.reset_index().to_csv(os.path.join(out, 'paths.csv'), index=False)
    pd.DataFrame({'cluster': lab, 'dpt': dv}, index=ref.obs_names).to_csv(os.path.join(out, 'clusters.csv.gz'))
    imp = ad.obs['imputed'].values.astype(object); src_lab = ad.obs['ClustersMapped'].values.astype(str)
    desc = {'mdd': f'MDD-only Leiden, {k} MDD clusters (resolution {r:.3f})', 'joint': f'joint Leiden, {k} joint clusters (resolution {r:.3f})',
            'per_branch': f'root and branches from the joint Leiden partition (resolution {a.joint_res}); each branch divided into {a.n_clusters} Leiden clusters (>= 50 nuclei)',
            'two_level': f'root = root cluster of the joint Leiden partition (resolution {a.joint_res}); other MDD nuclei re-clustered: {k} clusters (resolution {r:.3f})'}[a.cluster]
    import re
    cmd = open(os.path.join(os.environ['OUTPATH'], f"kd_clip_mdd_dm{a.arm.rsplit('_', 1)[0]}", 'command.txt')).read().split()
    ep = cmd[6]; mmd = cmd[cmd.index('--mmd_weight') + 1] if '--mmd_weight' in cmd else '0'; seed = cmd[cmd.index('--seed') + 1] if '--seed' in cmd else '?'
    title = f"{a.arm}: KD-CLIP student, MMD {mmd}, {ep} epochs, seed {seed}, dropout off | {desc}"
    med = pd.Series(ad.obs['ordinal_pseudotime'].values[~tgt]).groupby(src_lab[~tgt]).median().sort_values()
    rank = {c: i for i, c in enumerate(med.index)}   # 0 = earliest median pseudotime, drawn last
    if 'RG' in rank:   # 2026-12-04 canvas note fig5b-r4: RG pulled to the front (IPC has an earlier median than RG)
        rank['RG'] = min(rank.values()) - 1
    print('drawing order (back to front):', list(med.index[::-1]))
    for lay, key in ([] if a.eg_only else [('', 'X_umap_pub'), ('_pcinit', 'X_umap_pcinit')]):
        U = ad.obsm[key]
        fig, ax3 = plt.subplots(1, 3, figsize=(15, 5), layout='constrained')
        scatter_panels(ax3, U, lab, imp, src_lab, tgt, keys, P, paths, a.marker, rank)
        if not a.no_stamp:
            fig.suptitle(title + ('' if not lay else ' | UMAP initialised at PC1-PC2, min_dist 1'), x=0.01, ha='left', fontsize=8.5)
        save(fig, os.path.join(out, f'fig5b{lay}'))
        fig, ax = plt.subplots(figsize=(5.2, 5), layout='constrained'); fig5d(ax, U, lab, tgt, paths, a.marker)
        save(fig, os.path.join(out, f'fig5d{lay}'))
    if a.no_tests:
        return
    ## Fig. 5e / 5g on these branch clusters
    cl_of = pd.Series(lab[tgt].astype(str), index=ref.obs_names[tgt])
    on = sorted(set(paths['L23']) | set(paths['L46']))
    o = target_obs(); o['modality'] = o['modality'].astype(str); o['leiden'] = cl_of.reindex(o.index).values; o = o[o.leiden.isin(on)]
    e = egr1_obs(); e['leiden'] = cl_of.reindex(e.index).values; e = e[e.leiden.isin(on)]
    if a.eg_only:
        draw_eg(o, e, paths, lab_s, out)
        return
    rows = []
    for sex in ['female', 'male']:
        for mod in ['RNA', 'ATAC']:
            rows.append(cluster_tests(o[(o.Sex == sex) & (o.modality == mod)], 'pt', on).assign(figure='fig5e', sex=sex, modality=mod))
            rows.append(cluster_tests(e[(e.Sex == sex) & (e.modality == mod)], 'score', on).assign(figure='fig5g', sex=sex, modality=mod))
    ct = pd.concat(rows)
    ct['panel'] = np.where(ct.figure == 'fig5e', ct.figure + '_' + ct.sex, ct.figure + '_' + ct.sex + '_' + ct.modality)
    ct['bh_within_panel'] = ct.groupby('panel')['p'].transform(lambda x: bh(x.values)); ct['step'] = ct.leiden.map(lab_s)
    ct.to_csv(os.path.join(out, 'cluster_tests.csv'), index=False)
    t3 = pd.concat([tier3(o, 'pt', 'fig5e_pseudotime'), tier3(e, 'score_z', 'fig5g_egr1', rna_only=True)]); t3.to_csv(os.path.join(out, 'tier3.csv'), index=False)
    draw_eg(o, e, paths, lab_s, out)
    k3 = t3.model.isin(['joint LMM + age + PMI + pH', 'RNA-only LMM + age + PMI + pH'])
    pd.set_option('display.width', 220)
    print(t3[k3][['outcome', 'model', 'sex', 'n_nuclei', 'n_donors', 'effect', 'p']].round(4).to_string(index=False))
    print(ct[ct.p < 0.05][['figure', 'sex', 'modality', 'step', 'effect', 'p', 'bh_within_panel']].round(4).to_string(index=False))
    print('outputs in', out)



def draw_eg(o, e, paths, lab_s, out):
    """Fig. 5e (2 x 2) and 5g (1 x 2) panels. 2026-12-04 canvas note fig5g-r4: 5g axes get exactly the width, height and column gap of
    the 5e axes (measured on the constrained-layout 5e figure), so the panels line up in the composite."""
    for sex in ['female', 'male']:
        ## no per-cluster marks (user 2026-12-02): ct=None; the donor-level per-cluster tests stay in cluster_tests.csv
        fig, axes = plt.subplots(2, 2, figsize=(4.3, 5.4), constrained_layout=True)
        panel_5e(axes, o, paths, lab_s, None, sex); axes[0, 1].legend(fontsize=6.5, frameon=False)
        for ax in axes.ravel():
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        fig.canvas.draw()
        W, H = fig.get_size_inches(); p0, p1 = axes[1, 0].get_position(), axes[1, 1].get_position()
        aw, ah, gap = p0.width * W, p0.height * H, (p1.x0 - p0.x1) * W
        save(fig, os.path.join(out, f'fig5e_{sex}'))
        L, R, B, T = 0.6, 0.1, 0.62, 0.3   # margins (in); cropped by bbox_inches='tight', the axes keep their size
        for mod, fn in [('RNA', f'fig5g_{sex}'), ('ATAC', f'fig5g_atac_{sex}')]:
            fig = plt.figure(figsize=(L + 2 * aw + gap + R, B + ah + T)); FW, FH = fig.get_size_inches()
            a0 = fig.add_axes([L / FW, B / FH, aw / FW, ah / FH])
            a1 = fig.add_axes([(L + aw + gap) / FW, B / FH, aw / FW, ah / FH], sharey=a0)
            a1.tick_params(labelleft=False)
            panel_5g([a0, a1], e, paths, lab_s, None, sex, mod); a1.legend(fontsize=6.5, frameon=False, loc='best'); save(fig, os.path.join(out, fn))
        print(f'{sex}: 5e/5g axes {aw:.3f} x {ah:.3f} in, column gap {gap:.3f} in', flush=True)

if __name__ == '__main__':
    main()
