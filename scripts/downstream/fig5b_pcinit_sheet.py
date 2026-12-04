"""
Fig. 5b-style rows for many arms with the straightened layout (2026-12-01): published graph recipe (dev_mdd.build_graph), Leiden at a fixed
resolution (default 0.1128 = 9 joint clusters for Lw01e8s0_off), DPT / PAGA / branch paths as fig5eg_branch.py, and the drawing = UMAP
initialised at the first two PCs (standardised), min_dist 1.0, random_state 0. Row: developmental data | MDD imputed | MDD layer | PAGA
(pies = imputed labels, branch steps, root circled), title with root statistics and the shared trunk length.
  python fig5b_pcinit_sheet.py --arms Lw01e6s0_off ... [--workers 8] -> $OUTPATH/downstream/dev_mdd/branch/fig5eg/pcinit/{<arm>.npz, sheet*.png, summary.csv}
"""
import os, sys, argparse, warnings
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
    os.environ[k] = '2'
os.environ['MKL_THREADING_LAYER'] = 'GNU'; os.environ.setdefault('MPLBACKEND', 'Agg'); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, anndata, scanpy as sc, matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dev_mdd import load_reference, build_graph, label_transfer
import fig5_candidates as fc
from fig5_branch import ARMS_DIR, GROUP, LCOL
from fig5eg_branch import FIG, dpt, branch_paths, step_labels

OUTD = os.path.join(FIG, 'pcinit')
G = {}


def init():
    ref = load_reference(); G['ref'] = ref
    layer = ref.obs.SubClusters.astype(str).str.extract(r'_(L\d\d)_')[0].fillna('none').values
    G['layer'] = layer; G['grp'] = np.array([GROUP.get(l, '') for l in layer])


def run(args):
    name, res = args
    f = os.path.join(OUTD, f'{name}.npz')
    if os.path.exists(f):
        return name
    if 'ref' not in G:
        init()
    ref = G['ref']; o = ref.obs; src = (o.source_or_target == 'source').values; tgt = ~src
    try:
        X = np.load(os.path.join(ARMS_DIR, f'{name}.npy')).astype(np.float32)
        ad = anndata.AnnData(X=X, obs=o[['ordinal_pseudotime', 'ClustersMapped', 'source_or_target']].copy())
        build_graph(ad)
        sc.tl.leiden(ad, resolution=res, random_state=0); ad.obs['leiden'] = ad.obs['leiden'].astype(str)
        labs, _ = label_transfer(ad)
        imp = np.array([x if isinstance(x, str) else None for x in labs.reindex(ad.obs_names).values], dtype=object)
        pc = ad.obsm['X_pca'][:, :2]; ad.obsm['X_pc2'] = (pc - pc.mean(0)) / pc.std(0)
        sc.tl.umap(ad, init_pos='X_pc2', min_dist=1.0, random_state=0); U = ad.obsm['X_umap'].copy()
        dv = dpt(ad)
        lei = ad.obs['leiden'].values.astype(str)
        keys, P = fc.paga_conn(ad[tgt], lei[tgt])
        paths, t, edges = branch_paths(list(lei[tgt]), dv[tgt], G['grp'][tgt], keys, P)
        np.savez(f, U=U, lei=lei, imp=imp.astype(str), dpt=dv, keys=np.array(keys), P=P,
                 L23=np.array(paths['L23']), L46=np.array(paths['L46']))
        print(name, 'done', flush=True)
    except Exception as e:
        print(name, 'FAILED', e, flush=True)
    return name


def row(axs, name, ref, layer, title):
    z = np.load(os.path.join(OUTD, f'{name}.npz'), allow_pickle=True)
    U, lei = z['U'], z['lei'].astype(str); imp = np.array([None if x == 'None' else x for x in z['imp']], dtype=object)
    keys = list(z['keys'].astype(str)); P = z['P']; paths = {'L23': list(z['L23'].astype(str)), 'L46': list(z['L46'].astype(str))}
    o = ref.obs; src = (o.source_or_target == 'source').values; tgt = ~src
    R = type('R', (), {})(); R.lab = o.ClustersMapped.astype(str).values
    fc.panel([axs[0], axs[1], axs[3]], U, lei, imp, R, tgt, (keys, P))
    r1 = np.random.default_rng(1).permutation(np.where(tgt)[0])
    axs[2].scatter(U[r1, 0], U[r1, 1], c=[LCOL[x] for x in layer[r1]], s=0.5, lw=0, rasterized=True)
    axs[2].set_title('MDD: layer', fontsize=9, loc='left'); axs[2].set_xticks([]); axs[2].set_yticks([])
    lab = step_labels(paths); t = np.where(tgt)[0]
    for cl, s in lab.items():
        c = U[t][lei[t] == cl].mean(0)
        axs[3].annotate(s, c, xytext=(5, 5), textcoords='offset points', fontsize=6.5, fontweight='bold')
    root = paths['L23'][0]; c = U[t][lei[t] == root].mean(0)
    axs[3].add_patch(plt.matplotlib.patches.Circle(c, np.ptp(U[t], axis=0).max() * 0.07, fill=False, lw=1.1, ls='--', ec='k', zorder=4))
    for a in axs:
        a.set_aspect('auto')
    L, D = paths['L23'], paths['L46']; trunk = 0
    while trunk + 1 < min(len(L), len(D)) and L[trunk + 1] == D[trunk + 1]:
        trunk += 1
    m = tgt & (lei == root)
    s = dict(arm=name, n_leiden=len(set(lei)), trunk=trunk, root_mdd_share=float(m.sum() / tgt.sum()), root_rg=float(np.mean(imp[m] == 'RG')),
             root_fetal=float(np.isin(imp[m], ['RG', 'IPC', 'EN-fetal-early', 'EN-fetal-late']).mean()), len_L23=len(L), len_L46=len(D))
    axs[0].text(0, 1.13, f"{title}  |  {s['n_leiden']} clusters, root {s['root_mdd_share']:.1%} of MDD (imputed RG {s['root_rg']:.2f}), "
                f"shared trunk {trunk}, branch lengths {len(L) - 1}/{len(D) - 1}", transform=axs[0].transAxes, fontsize=8.5, fontweight='bold')
    return s


def main():
    p = argparse.ArgumentParser(); p.add_argument('--arms', nargs='+', required=True); p.add_argument('--res', type=float, default=0.1128)
    p.add_argument('--workers', type=int, default=8); p.add_argument('--per_sheet', type=int, default=6); a = p.parse_args()
    os.makedirs(OUTD, exist_ok=True)
    from multiprocessing import get_context
    with get_context('fork').Pool(a.workers, initializer=init) as pool:
        list(pool.imap_unordered(run, [(n, a.res) for n in a.arms]))
    init(); ref = G['ref']; rows = []
    arms = [n for n in a.arms if os.path.exists(os.path.join(OUTD, f'{n}.npz'))]
    for k in range(0, len(arms), a.per_sheet):
        chunk = arms[k:k + a.per_sheet]
        fig, axes = plt.subplots(len(chunk), 4, figsize=(17, 4.4 * len(chunk)), squeeze=False, layout='constrained')
        for axs, n in zip(axes, chunk):
            rows.append(row(axs, n, ref, G['layer'], n))
        out = os.path.join(OUTD, f'sheet{k // a.per_sheet + 1}.png'); fig.savefig(out, dpi=80); plt.close(fig); print('saved', out)
    s = pd.DataFrame(rows); s.to_csv(os.path.join(OUTD, 'summary.csv'), index=False); print(s.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
