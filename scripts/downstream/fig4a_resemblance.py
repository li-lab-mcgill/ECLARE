"""
Fig. 4a/4d display search for the consensus-OT students (display only; the Fig. 4c metrics stay those of fig4_consensus.py):
which graph / layout recipe gives the layout that most resembles the published Fig. 4a (stored ForceAtlas2 layout of the
published ECLARE embedding), using the same 6,643 nuclei?

Recipe = representation for the kNN graph x n_neighbors x layout (x Leiden resolution of the PAGA initialisation x layout seed):
  pca50 / pca20 / pca10   PCA of the latents (published: pca50), first n PCs
  dm10 / dm15             diffusion-map denoised graph (15-NN PCA graph -> diffusion map -> kNN graph on X_diffmap; scanpy PAGA
                          tutorial recipe)
  smooth15                latents averaged over their 15 nearest neighbours (PCA space) before the graph
  faw                     ForceAtlas2 from PAGA, edge weights on (published, = sc.tl.draw_graph defaults); faunw: unweighted edges
  umap                    UMAP initialised from PAGA; phate: exact PHATE (knn = k, no landmarks) on the representation
  pubinit                 ForceAtlas2 initialised from the published 2-D coordinates instead of PAGA (flagged: inherits the arrangement)
Scores against the published layout (same nuclei):
  proc_cell   Procrustes R^2 (rotation / reflection / scale) of the nucleus coordinates
  proc_cent   Procrustes R^2 of the centroids of sub cell type x age range groups (>= 10 nuclei): broad arrangement
  root_periph percentile of the DPT root's distance from the layout median (1 = outermost: root at a tip)
  vip_compact median pairwise distance among VIP nuclei / among IN nuclei (low = VIP aggregated)
  dlx5_path   median distance of the top-10% DLX5 nuclei to the root -> VIP-median segment / median distance to the layout median
              (low = DLX5-high nuclei connect the root to the VIP aggregate)
  lin_purity  share of the 15 nearest 2-D neighbours from the same lineage (two clean branches)
  composite   mean rank over the six scores (within the arm)
The DPT root is the 2nd-trimester tip (fig4_sensitivity.pick_root 'tip'; PCA of the latents, same nucleus for every recipe of an arm).

  python fig4a_resemblance.py --stage 1     -> consensus/resemblance/{cache/, scores_stage1.csv}
  python fig4a_resemblance.py --stage 2 --recipes R [R ...]  (layout seeds 0-4, Leiden 0.5 / 1 / 2, pubinit)
  python fig4a_resemblance.py --sheet scores_stage1.csv      -> contact sheets of the top recipes per arm
"""
import os
import sys
import argparse
import warnings

for v in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
    os.environ[v] = '2'
os.environ['MKL_THREADING_LAYER'] = 'GNU'; os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ARMS = ['C0', 'C1', 'C2', 'L0', 'L1', 'L2']
REPS = ['pca50', 'pca20', 'pca10', 'dm10', 'dm15', 'smooth15']
KS = [15, 30, 50, 100]


def paths():
    from common import setup_env
    _, outpath, _ = setup_env()
    base = os.path.join(outpath, 'downstream', 'dev_velmeshev')
    out = os.path.join(base, 'consensus', 'resemblance'); os.makedirs(os.path.join(out, 'cache'), exist_ok=True)
    return base, out


def recipe_name(rep, k, layout, res=1.0, lseed=0):
    return f'{rep}_k{k}_{layout}_r{res:g}_s{lseed}'


def parse_recipe(name):
    rep, k, layout, res, lseed = name.split('_')
    return rep, int(k[1:]), layout, float(res[1:]), int(lseed[1:])


def load_inputs(arm):
    from dev_velmeshev import published_nuclei, OBS_KEEP
    base, _ = paths()
    ref = published_nuclei()
    X = np.asarray(ref.X, np.float32) if arm == 'P' else np.load(os.path.join(base, f'{arm}_latents.npy')).astype(np.float32)
    return X, ref.obs[OBS_KEEP].copy(), np.asarray(ref.obsm['X_draw_graph_fa'])


def base_adata(X, obs):
    import anndata, scanpy as sc
    ad = anndata.AnnData(X=X, obs=obs.copy())
    sc.pp.pca(ad, n_comps=50, random_state=0)
    return ad


def build_graph(ad, rep, k):
    import scanpy as sc
    from sklearn.neighbors import NearestNeighbors
    if rep.startswith('pca'):
        n = int(rep[3:]); sc.pp.neighbors(ad, n_neighbors=k, n_pcs=n, random_state=0); return ad.obsm['X_pca'][:, :n]
    if rep.startswith('dm'):
        n = int(rep[2:]); sc.pp.neighbors(ad, n_neighbors=15, random_state=0); sc.tl.diffmap(ad, n_comps=n)
        sc.pp.neighbors(ad, n_neighbors=k, use_rep='X_diffmap', random_state=0); return ad.obsm['X_diffmap']
    if rep.startswith('smooth'):
        m = int(rep[6:]); P = ad.obsm['X_pca']
        nn = NearestNeighbors(n_neighbors=m).fit(P).kneighbors(P, return_distance=False)
        ad.obsm['X_s'] = P[nn].mean(1); sc.pp.neighbors(ad, n_neighbors=k, use_rep='X_s', random_state=0); return ad.obsm['X_s']
    raise ValueError(rep)


def run_layout(X, obs, pub, name):
    import scanpy as sc
    import matplotlib.pyplot as plt
    from scanpy.tools._utils import get_init_pos_from_paga
    from fa2_modified import ForceAtlas2
    rep, k, layout, res, lseed = parse_recipe(name)
    ad = base_adata(X, obs)
    if layout == 'phate':
        import phate
        R = build_graph(ad, rep, 15) if not rep.startswith('pca') else ad.obsm['X_pca'][:, :int(rep[3:])]
        return np.asarray(phate.PHATE(n_components=2, knn=k, decay=40, n_pca=None, n_landmark=None, random_state=lseed, n_jobs=2, verbose=0).fit_transform(R))
    build_graph(ad, rep, k)
    adj = ad.obsp['connectivities']
    if layout == 'pubinit':
        init = pub.astype(np.float64).copy()
    else:
        sc.tl.leiden(ad, resolution=res, random_state=0); sc.tl.paga(ad, groups='leiden')
        sc.pl.paga(ad, show=False, random_state=lseed); plt.close('all')
        init = get_init_pos_from_paga(ad, adj, random_state=lseed)
    if layout == 'umap':
        sc.tl.umap(ad, init_pos=init.astype(np.float32), random_state=lseed); return ad.obsm['X_umap']
    w = 0.0 if layout == 'faunw' else 1.0
    fa = ForceAtlas2(outboundAttractionDistribution=False, linLogMode=False, adjustSizes=False, jitterTolerance=1.0, barnesHutOptimize=True,
                     barnesHutTheta=1.2, multiThreaded=False, verbose=False, scalingRatio=2.0, strongGravityMode=False, gravity=1.0,
                     edgeWeightInfluence=w)
    np.random.seed(lseed)
    return np.array(fa.forceatlas2(adj, pos=init.copy(), iterations=500))


def task(args):
    arm, name = args
    _, out = paths()
    f = os.path.join(out, 'cache', f'{arm}__{name}.npy')
    if not os.path.exists(f):
        X, obs, pub = load_inputs(arm)
        Y = run_layout(X, obs, pub, name)
        np.save(f, Y)
    return arm, name


## ---------- scores ----------
def procrustes_r2(A, B):
    from scipy.spatial import procrustes
    return 1.0 - procrustes(A, B)[2]


def align_to(pub, Y):
    """Rotate / reflect / scale Y onto pub (display orientation only; shape unchanged)."""
    from scipy.linalg import orthogonal_procrustes
    a = pub - pub.mean(0); b = Y - Y.mean(0)
    R, s = orthogonal_procrustes(b, a)
    Z = b @ R
    return Z * (np.linalg.norm(a) / np.linalg.norm(Z)) + pub.mean(0)


class Scorer:
    def __init__(self, obs, pub, dlx5, roots):
        self.obs, self.pub, self.roots = obs, pub, roots
        self.lin = obs['Lineage'].astype(str).values
        self.vip = (obs['sub_cell_type'].astype(str) == 'VIP').values
        self.cge = obs['sub_cell_type'].astype(str).isin(['VIP', 'CALB2', 'CCK']).values
        g = obs['sub_cell_type'].astype(str) + '|' + obs['Age_Range'].astype(str)
        vc = g.value_counts(); self.groups = [np.where(g.values == x)[0] for x in vc[vc >= 10].index]
        ok = np.isfinite(dlx5); thr = np.quantile(dlx5[ok], 0.9); self.dlx_hi = np.where(ok & (dlx5 >= thr))[0]
        rng = np.random.default_rng(0)
        self.in_sub = rng.choice(np.where(self.lin == 'IN')[0], 1500, replace=False)

    def __call__(self, Y, arm):
        from scipy.spatial.distance import pdist
        from sklearn.neighbors import NearestNeighbors
        cent = lambda Z: np.stack([Z[i].mean(0) for i in self.groups])
        med = np.median(Y, 0); dc = np.linalg.norm(Y - med, axis=1); scale = np.median(dc)
        root = self.roots[arm]
        a = Y[root]; b = np.median(Y[self.vip], 0); ab = b - a
        t = np.clip(((Y[self.dlx_hi] - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        dseg = np.linalg.norm(Y[self.dlx_hi] - (a + t[:, None] * ab), axis=1)
        nn = NearestNeighbors(n_neighbors=16).fit(Y).kneighbors(Y, return_distance=False)[:, 1:]
        ## VIP terminal: R = 2 x median distance of the VIP nuclei from their median; vip_nbhd_other = share of nuclei within R of the
        ## VIP median that are not VIP / CALB2 / CCK (the types VIP is intermingled with in latent space; low = VIP-specific region);
        ## vip_terminal = mean resultant length of the directions from the VIP median to the non-VIP nuclei within 3R (1 = all on one
        ## side, i.e. VIP at a terminal; 0 = surrounded)
        dv = np.linalg.norm(Y - b, axis=1); R = 2 * np.median(dv[self.vip])
        near = dv <= R; ring = (dv <= 3 * R) & ~self.vip
        u = (Y[ring] - b) / np.maximum(dv[ring, None], 1e-12)
        extra = dict(vip_nbhd_other=float((~self.cge[near]).mean()), vip_terminal=float(np.linalg.norm(u.mean(0))) if ring.sum() else np.nan,
                     vip_purity=float(self.vip[nn[self.vip]].mean()))
        return dict(**extra, proc_cell=procrustes_r2(self.pub, Y), proc_cent=procrustes_r2(cent(self.pub), cent(Y)),
                    root_periph=float((dc < dc[root]).mean()),
                    vip_compact=float(np.median(pdist(Y[self.vip])) / np.median(pdist(Y[self.in_sub]))),
                    dlx5_path=float(np.median(dseg) / scale), lin_purity=float((self.lin[nn] == self.lin[:, None]).mean()))


def make_scorer(arms=None):
    from fig4_sensitivity import pick_root
    base, _ = paths()
    X, obs, pub = load_inputs('P')
    er = pd.read_csv(os.path.join(base, 'fig4a', 'eregulon_scores.csv'), index_col=0)
    dlx5 = er['DLX5'].reindex(obs.index).values
    roots = {}
    for arm in sorted(set((arms or ARMS) + ['P'])):
        Xa = X if arm == 'P' else load_inputs(arm)[0]
        roots[arm] = pick_root(base_adata(Xa, obs), 'tip')
    return Scorer(obs, pub, dlx5, roots), pub


def score_all(tasks, label):
    _, out = paths()
    scorer, pub = make_scorer(sorted(set(t[0] for t in tasks)))
    rows = [dict(arm='published (stored)', recipe='stored', **scorer(pub, 'P'))]
    for arm, name in tasks:
        Y = np.load(os.path.join(out, 'cache', f'{arm}__{name}.npy'))
        rows.append(dict(arm=arm, recipe=name, **scorer(Y, arm)))
    df = pd.DataFrame(rows)
    up = ['proc_cell', 'proc_cent', 'root_periph', 'lin_purity']; down = ['vip_compact', 'dlx5_path']
    m = ~df.arm.isin(['P', 'published (stored)'])
    r = pd.concat([df[m].groupby('arm')[c].rank(ascending=False) for c in up] + [df[m].groupby('arm')[c].rank(ascending=True) for c in down], axis=1)
    df.loc[m, 'composite'] = r.mean(1)
    df.to_csv(os.path.join(out, f'scores_{label}.csv'), index=False)
    return df


def m_all(df):
    return ~df.arm.isin(['P', 'published (stored)'])


## ---------- contact sheets ----------
def sheet(df, label, top=8):
    import matplotlib.pyplot as plt
    base, out = paths()
    X, obs, pub = load_inputs('P')
    scorer, _ = make_scorer()
    er = pd.read_csv(os.path.join(base, 'fig4a', 'eregulon_scores.csv'), index_col=0)
    dlx5 = er['DLX5'].reindex(obs.index).values; ok = np.isfinite(dlx5); o = np.argsort(dlx5[ok])
    lin = scorer.lin; vip = scorer.vip
    for arm in ARMS:
        d = df[df.arm == arm].sort_values('composite').head(top)
        cands = [('published (stored)', pub, 'P', None)] + [(r.recipe, np.load(os.path.join(out, 'cache', f'{arm}__{r.recipe}.npy')), arm, r) for r in d.itertuples()]
        fig, axes = plt.subplots(len(cands), 3, figsize=(10.5, 3.4 * len(cands)), facecolor='white')
        for i, (name, Y, a, r) in enumerate(cands):
            Y = align_to(pub, Y) if a != 'P' else Y
            rt = scorer.roots[a]
            ax1, ax2, ax3 = axes[i]
            for l, c in [('ExNeu', '#7b2d8b'), ('IN', '#f0a020')]:
                m = lin == l; ax1.scatter(Y[m, 0], Y[m, 1], s=0.6, c=c, rasterized=True)
            ax2.scatter(Y[:, 0], Y[:, 1], s=0.6, c='#d0d0d0', rasterized=True); ax2.scatter(Y[vip, 0], Y[vip, 1], s=2, c='#b2182b', rasterized=True)
            ax3.scatter(Y[~ok, 0], Y[~ok, 1], s=0.6, c='#eeeeee', rasterized=True)
            ax3.scatter(Y[ok][o, 0], Y[ok][o, 1], s=1, c=dlx5[ok][o], cmap='plasma', vmin=-0.75, vmax=3.1, rasterized=True)
            for ax in (ax1, ax2, ax3):
                ax.scatter(*Y[rt], s=90, marker='*', c='black', edgecolors='white', linewidths=0.8, zorder=10); ax.set_xticks([]); ax.set_yticks([])
            t = name if r is None else f'{name}  [comp {r.composite:.1f}]'
            ax1.set_title(t, fontsize=7.5, loc='left')
            if r is not None:
                ax2.set_title(f'procR2 cell {r.proc_cell:.2f} cent {r.proc_cent:.2f}; VIP {r.vip_compact:.2f}', fontsize=7.5, loc='left')
                ax3.set_title(f'DLX5 path {r.dlx5_path:.2f}; root {r.root_periph:.2f}; purity {r.lin_purity:.2f}', fontsize=7.5, loc='left')
        fig.tight_layout(); fig.savefig(os.path.join(out, f'sheet_{label}_{arm}.png'), dpi=80, facecolor='white'); plt.close(fig)
        print('sheet', arm, flush=True)


## ---------- final panels ----------
def final_panels(arm, recipe, tag, root_rule='tip'):
    """4a / 4d panels of one cached layout, rotated / reflected onto the published orientation. DPT = the Fig. 4c pseudotime
    (15-NN PCA graph, 2nd-trimester tip root: fig4_sensitivity.trajectory_variant), shown on the display layout."""
    import scanpy as sc
    import matplotlib.pyplot as plt
    from fig4_sensitivity import trajectory_variant
    from fig4a_new_regime import plot_panels
    from dev_velmeshev import published_nuclei
    base, out = paths()
    ref = published_nuclei(); colours = {k: v for k, v in ref.uns.items() if k.endswith('_colors')}
    X, obs, pub = load_inputs(arm)
    ad = trajectory_variant(X, obs, 15, root_rule)
    ad.obsm['X_draw_graph_fa'] = align_to(pub, np.load(os.path.join(out, 'cache', f'{arm}__{recipe}.npy')))
    ad.uns['draw_graph'] = {'params': {'layout': 'fa'}}; ad.uns.update(colours)
    root = ad.uns['iroot']
    rho = ad.obs[['dpt_pseudotime', 'ordinal_pseudotime']].corr('spearman').iloc[0, 1]
    title = f'{tag}: {arm}, layout {recipe}; DPT = Fig. 4c pseudotime (15-NN, root rule {root_rule}; Spearman vs ordinal {rho:.2f})'
    sfx = '' if root_rule == 'tip' else f'_{root_rule}'
    plot_panels(ad, os.path.join(out, f'fig4a_{arm}_{recipe}{sfx}.png'), title, root=root)
    ## 4d: VIP density (Gaussian KDE of the VIP nuclei, as sc.tl.embedding_density) + eRegulon scores
    ad.obs['is_vip'] = pd.Categorical(np.where(ad.obs['sub_cell_type'].astype(str) == 'VIP', 'VIP', 'other'))
    sc.tl.embedding_density(ad, basis='draw_graph_fa', groupby='is_vip')
    dens = ad.obs['draw_graph_fa_density_is_vip'].values
    er = pd.read_csv(os.path.join(base, 'fig4a', 'eregulon_scores.csv'), index_col=0)
    Y = ad.obsm['X_draw_graph_fa']; vip = (ad.obs['sub_cell_type'].astype(str) == 'VIP').values
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), facecolor='white')
    axes[0].scatter(Y[:, 0], Y[:, 1], s=8, c='#d3d3d3', rasterized=True)
    o = np.argsort(dens[vip]); s = axes[0].scatter(Y[vip][o, 0], Y[vip][o, 1], s=22, c=dens[vip][o], cmap='YlOrRd', vmin=0, vmax=1, rasterized=True)
    axes[0].set_title('VIP neurons density', fontsize=10); fig.colorbar(s, ax=axes[0], fraction=0.04, label='density')
    for ax, tf in zip(axes[1:], ['DLX5', 'POU2F1']):
        v = er[tf].reindex(ad.obs.index).values; ok = np.isfinite(v); oo = np.argsort(v[ok])
        ax.scatter(Y[~ok, 0], Y[~ok, 1], s=8, c='#d3d3d3', rasterized=True)
        s = ax.scatter(Y[ok][oo, 0], Y[ok][oo, 1], s=8, c=v[ok][oo], cmap='plasma', vmin=-0.75, vmax=3.1, rasterized=True)
        ax.set_title(tf, fontsize=10); fig.colorbar(s, ax=ax, fraction=0.04, label='cell score')
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel('FA1'); ax.set_ylabel('FA2')
    fig.tight_layout(); fig.savefig(os.path.join(out, f'fig4d_{arm}_{recipe}{sfx}.png'), dpi=200, facecolor='white'); plt.close(fig)
    ad.write_h5ad(os.path.join(out, f'fig4a_{arm}_{recipe}{sfx}.h5ad'))
    print('final panels', arm, recipe, f'rho {rho:.3f}', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--final', nargs='*', default=[], help='ARM:RECIPE:TAG')
    p.add_argument('--root_rule', default='tip', help='fig4_sensitivity.pick_root rule for the --final panels')
    p.add_argument('--stage', type=int, default=0)
    p.add_argument('--recipes', nargs='*', default=[])
    p.add_argument('--arms', nargs='*', default=ARMS)
    p.add_argument('--workers', type=int, default=20)
    p.add_argument('--sheet', default=None)
    a = p.parse_args()
    _, out = paths()
    if a.final:
        for spec in a.final:
            arm, recipe, tag = spec.split(':', 2); final_panels(arm, recipe, tag, a.root_rule)
        return
    if a.sheet:
        sheet(pd.read_csv(os.path.join(out, a.sheet)), a.sheet.replace('scores_', '').replace('.csv', '')); return
    if a.stage == 1:
        names = [recipe_name(r, k, l) for r in REPS for k in KS for l in ['faw', 'faunw', 'umap']]
        names += [recipe_name(r, k, 'phate') for r in ['pca50', 'smooth15'] for k in [5, 15]]
        tasks = [(arm, n) for arm in a.arms for n in names] + [('P', recipe_name('pca50', 15, 'faw', 1, s)) for s in range(3)]
        label = 'stage1'
    elif a.stage == 3:  # fine grid around the published recipe (VIP-terminal search), for --arms
        names = [recipe_name(r, k, l, res, s) for r in ['pca50', 'pca30', 'pca20', 'pca10'] for k in [10, 15, 20, 30, 50]
                 for l in ['faw', 'faunw'] for res in [0.5, 1, 2] for s in range(3)]
        names += [recipe_name(r, k, l, 1, s) for r in ['smooth15', 'dm15'] for k in [15, 30] for l in ['faw', 'faunw'] for s in range(3)]
        tasks = [(arm, n) for arm in a.arms for n in names]; label = 'stage3_' + '_'.join(a.arms)
    else:
        tasks = []
        for rcp in a.recipes:
            rep, k, layout, _, _ = parse_recipe(rcp)
            for arm in a.arms:
                tasks += [(arm, recipe_name(rep, k, layout, res, s)) for res in [0.5, 1, 2] for s in range(5)]
                if layout.startswith('fa'):
                    tasks.append((arm, recipe_name(rep, k, 'pubinit', 1, 0)))
        tasks = list(dict.fromkeys(tasks)); label = 'stage2'
    from multiprocessing import get_context
    todo = [t for t in tasks if not os.path.exists(os.path.join(out, 'cache', f'{t[0]}__{t[1]}.npy'))]
    print(f'{len(tasks)} layouts, {len(todo)} to compute', flush=True)
    with get_context('spawn').Pool(a.workers) as pool:
        for i, (arm, name) in enumerate(pool.imap_unordered(task, todo)):
            print(f'{i + 1}/{len(todo)} {arm} {name}', flush=True)
    calib = [t for t in tasks if t[0] == 'P']
    df = score_all([t for t in tasks if t[0] != 'P'] + calib, label)
    pd.set_option('display.width', 250)
    print(df[df.arm == 'P'].round(3).to_string())
    g = df[m_all(df)].groupby('recipe')[['proc_cell', 'proc_cent', 'root_periph', 'vip_compact', 'dlx5_path', 'lin_purity', 'composite']].mean()
    print(g.sort_values('composite').head(25).round(3).to_string())
    print(df[df.arm == 'published (stored)'].round(3).to_string())


if __name__ == '__main__':
    main()
