"""
Screen Fig. 5 embeddings (fig5_branch.py arms, saved latents) for a clean PAGA root: one MDD Leiden cluster at the root from which both
branches emanate, as in the published Fig. 5b (root cluster 5). Per arm: joint graph by the published recipe (dev_mdd.build_graph), labels
imputed from the 10 nearest PFC_Zhu nuclei, diffusion map; then for each Leiden resolution of a scan: DPT (root cell group = cluster with
the lowest mean ordinal pseudotime), PAGA of the MDD clusters, branch paths by the rule of fig5eg_branch.py (maximum spanning tree, root =
lowest mean DPT, tips = farthest upper / deep layer-dominated clusters). Metrics per (arm, resolution):
  trunk           clusters shared by both paths after the root (0 = the branches leave the root directly)
  root_early      share of the root's MDD nuclei imputed RG or IPC;  root_fetal: imputed RG / IPC / EN-fetal-early / EN-fetal-late
  path_early_max  highest RG / IPC share among the other path clusters (a clean root holds the early-imputed nuclei; the paths do not)
  early_in_root   share of all RG / IPC-imputed MDD nuclei that sit in the root cluster or in leaves attached only to the root (side
                  clusters off the paths, e.g. published cluster 2)
  root_mdd_share  root cluster size / all MDD nuclei;   en_trend_<br>: Spearman of step vs EN-imputed share along each path
  first_up_L23 / first_up_L46: upper-layer share of the first cluster after the root on each path
  clean           trunk == 0, root_early >= 0.4, path_early_max <= root_early / 2, en_trend > 0 on both paths
Screening speed (default): exact 200-NN (sklearn; the graph is built on 2-8 PCs, where exact search is fast) and igraph Leiden instead of
pynndescent / leidenalg of the published recipe (~200 s per Leiden run here); --exact_recipe uses the published recipe. Finalists are
re-rendered with the published recipe (fig5eg_branch.py) and re-checked.
  python fig5_root_screen.py [--arms NAME ...] [--workers 12]  -> $OUTPATH/downstream/dev_mdd/branch/root_screen/screen.csv (appends)
"""
import os
import sys
import argparse
import warnings
os.environ['OPENBLAS_NUM_THREADS'] = '2'; os.environ['OMP_NUM_THREADS'] = '2'; os.environ['MKL_NUM_THREADS'] = '2'
os.environ['NUMBA_NUM_THREADS'] = '2'; os.environ['MKL_THREADING_LAYER'] = 'GNU'; os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import anndata
import scanpy as sc
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dev_mdd import load_reference, build_graph, label_transfer
from fig5_candidates import paga_conn
from fig5eg_branch import branch_paths
from fig5_branch import OUT, ARMS_DIR, GROUP

SCREEN = os.path.join(OUT, 'root_screen')
COLS = ['arm', 'resolution', 'n_pcs', 'n_leiden', 'n_mdd_clusters', 'root', 'trunk', 'len_L23', 'len_L46', 'root_early', 'root_fetal',
        'root_mdd_share', 'path_early_max', 'early_in_root', 'n_side_leaves', 'first_up_L23', 'first_up_L46', 'mdd_early_share',
        'mdd_fetal_share', 'en_trend_L23', 'en_trend_L46', 'clean', 'paths', 'error']
RES = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
EARLY = ['RG', 'IPC']
FETAL = ['RG', 'IPC', 'EN-fetal-early', 'EN-fetal-late']
G = {'fast': True}


def build_graph_fast(ad, n_neighbors=200, seed=0):
    """dev_mdd.build_graph with exact neighbours (same PCA, same 66% rule, same UMAP connectivities)"""
    sc.pp.pca(ad, n_comps=30, random_state=seed)
    n_pcs = int(np.abs(ad.uns['pca']['variance_ratio'].cumsum() - 0.66).argmin()); n_pcs = max(n_pcs, 2)
    sc.pp.neighbors(ad, n_neighbors=n_neighbors, n_pcs=n_pcs, use_rep='X_pca', method='umap', transformer='sklearn', random_state=seed)
    return n_pcs


def leiden(ad, r):
    if G['fast']:
        sc.tl.leiden(ad, resolution=r, random_state=0, flavor='igraph', n_iterations=2, directed=False)
    else:
        sc.tl.leiden(ad, resolution=r, random_state=0)
    ad.obs['leiden'] = ad.obs['leiden'].astype(str)


def init():
    ref = load_reference()
    G['obs'] = ref.obs[['ordinal_pseudotime', 'ClustersMapped', 'source_or_target']].copy()
    G['src'] = (ref.obs.source_or_target == 'source').values
    layer = ref.obs.SubClusters.astype(str).str.extract(r'_(L\d\d)_')[0].fillna('none').values
    G['grp'] = np.array([GROUP.get(l, '') for l in layer])
    if 'stored' not in G:
        G['stored'] = ref


def metrics(lei, dv, imp, keys, P):
    src, grp = G['src'], G['grp']; tgt = ~src
    paths, t, edges = branch_paths(list(lei[tgt]), dv[tgt], grp[tgt], keys, P)
    root = paths['L23'][0]
    L, D = paths['L23'], paths['L46']
    trunk = 0
    while trunk + 1 < min(len(L), len(D)) and L[trunk + 1] == D[trunk + 1]:
        trunk += 1
    li, ii = lei[tgt], imp[tgt]
    early = np.isin(ii, EARLY); fetal = np.isin(ii, FETAL); en = ii == 'EN'
    share = lambda m, cl: float(m[li == cl].mean()) if (li == cl).any() else np.nan
    on = set(L) | set(D)
    ## side leaves attached only to the root in the tree
    adj = {}
    for a, b, _ in edges:
        adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
    side = [c for c in adj.get(root, set()) if c not in on and adj.get(c, set()) == {root}]
    row = dict(n_leiden=len(set(lei)), n_mdd_clusters=len(keys), root=root, trunk=trunk, len_L23=len(L), len_L46=len(D),
               root_early=share(early, root), root_fetal=share(fetal, root), root_mdd_share=float((li == root).mean()),
               path_early_max=max([share(early, c) for c in on if c != root] or [np.nan]),
               early_in_root=float(early[np.isin(li, [root] + side)].sum() / max(early.sum(), 1)),
               n_side_leaves=len(side),
               first_up_L23=float(t.loc[L[1], 'upper_share']) if len(L) > 1 else np.nan,
               first_up_L46=float(t.loc[D[1], 'upper_share']) if len(D) > 1 else np.nan,
               mdd_early_share=float(early.mean()), mdd_fetal_share=float(fetal.mean()))
    for br, p in paths.items():
        en_sh = [share(en, c) for c in p]
        row[f'en_trend_{br}'] = float(spearmanr(range(len(p)), en_sh)[0]) if len(p) > 2 else np.nan
    row['clean'] = bool(row['trunk'] == 0 and row['root_early'] >= 0.4 and row['path_early_max'] <= row['root_early'] / 2
                        and row['en_trend_L23'] > 0 and row['en_trend_L46'] > 0)
    row['paths'] = f"L23:{'-'.join(L)} L46:{'-'.join(D)}"
    return row


def dpt_from(ad):
    root_cl = ad.obs.groupby('leiden', observed=True)['ordinal_pseudotime'].mean().idxmin()
    m = (ad.obs['leiden'] == root_cl).values
    X = ad.obsm['X_pca']; c = X[m].mean(0); d = np.linalg.norm(X - c, axis=1)
    ad.uns['iroot'] = int(np.argmin(np.where(m, d, np.inf)))
    sc.tl.dpt(ad, n_dcs=20)
    return ad.obs['dpt_pseudotime'].values.astype(float)


def screen_arm(name):
    if 'obs' not in G:
        init()
    tgt = ~G['src']
    try:
        if name == 'STORED':
            ref = G['stored']
            ad = anndata.AnnData(X=np.zeros((ref.n_obs, 1), np.float32), obs=G['obs'].copy())
            ad.obsm['X_pca'] = ref.obsm['X_pca']; ad.obsp['connectivities'] = ref.obsp['connectivities']; ad.obsp['distances'] = ref.obsp['distances']
            ad.uns['neighbors'] = {'connectivities_key': 'connectivities', 'distances_key': 'distances', 'params': ref.uns['neighbors']['params']}
            n_pcs = ref.uns['neighbors']['params'].get('n_pcs')
            imp = np.array([x if isinstance(x, str) else None for x in ref.obs.most_common_cluster.astype(object).values], dtype=object)
        else:
            X = np.load(os.path.join(ARMS_DIR, f'{name}.npy')).astype(np.float32)
            ad = anndata.AnnData(X=X, obs=G['obs'].copy())
            n_pcs = build_graph_fast(ad) if G['fast'] else build_graph(ad)
            labs, _ = label_transfer(ad)
            imp = np.array([x if isinstance(x, str) else None for x in labs.reindex(ad.obs_names).values], dtype=object)
        sc.tl.diffmap(ad, n_comps=20)
        rows = []
        res_list = RES + (['stored'] if name == 'STORED' else [])
        for r in res_list:
            try:
                if r == 'stored':
                    ad.obs['leiden'] = G['stored'].obs['leiden'].astype(str).values
                else:
                    leiden(ad, r)
                dv = dpt_from(ad)
                lei = ad.obs['leiden'].values.astype(str)
                keys, P = paga_conn(ad[tgt], lei[tgt])
                rows.append(dict(arm=name, resolution=r, n_pcs=n_pcs, **metrics(lei, dv, imp, keys, P)))
            except Exception as e:
                rows.append(dict(arm=name, resolution=r, n_pcs=n_pcs, error=str(e)[:120]))
        print(name, 'done', flush=True)
        return rows
    except Exception as e:
        print(name, 'FAILED', e, flush=True)
        return [dict(arm=name, error=str(e)[:200])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arms', nargs='*', default=None, help='default: every saved arm latent not yet screened, plus STORED')
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--out', default='screen.csv')
    p.add_argument('--exact_recipe', action='store_true')
    a = p.parse_args()
    os.makedirs(SCREEN, exist_ok=True)
    G['fast'] = not a.exact_recipe
    out = os.path.join(SCREEN, a.out)
    done = set(pd.read_csv(out).arm) if os.path.exists(out) else set()
    arms = a.arms if a.arms else ['STORED'] + sorted(f[:-4] for f in os.listdir(ARMS_DIR)
                                                    if f.endswith('.npy') and not f.endswith('_umap.npy'))
    arms = [x for x in arms if x not in done]
    print(len(arms), 'arms to screen', flush=True)
    from multiprocessing import get_context
    with get_context('fork').Pool(a.workers, initializer=init) as pool:
        for rows in pool.imap_unordered(screen_arm, arms):
            df = pd.DataFrame(rows).reindex(columns=COLS)
            df.to_csv(out, mode='a', header=not os.path.exists(out), index=False)


if __name__ == '__main__':
    main()
