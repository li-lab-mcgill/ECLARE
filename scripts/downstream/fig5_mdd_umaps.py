"""
MDD ExN nuclei in the Fig. 5 embeddings, teacher vs students (2026-11-27); companion of fig5_pfczhu_umaps.py (PFC_Zhu nuclei).
Per arm:
  joint      the MDD half of the PFC_Zhu + MDD co-embedding UMAP (published recipe; the arm's joint UMAP), imputed developmental label
             (majority of the 10 nearest PFC_Zhu nuclei in that arm's graph, as Fig. 5b)
  MDD only   UMAP of the MDD latents alone (same recipe: PCA 30, PCs to 66% variance, 200-NN, UMAP random_state 0), coloured by the
             imputed label, the cortical layer of the original MDD subcluster (ExN<k>_L<ab>_<modality>; none = no layer in the name),
             modality, ordinal pseudotime
Arms: T_off / T_on (PFC_Zhu CLIP teacher clip_mdd_04163347, eval / one draw), PUB (published student), dmLw003s0_on (fig5_candidates.py).
  python fig5_mdd_umaps.py [--arms ...] [--recompute] -> $OUTPATH/downstream/dev_mdd/look/mdd_umaps.png (+ printed neighbourhood stats)
"""
import os, sys, argparse, warnings
os.environ.setdefault('MKL_THREADING_LAYER', 'GNU'); os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, anndata, scanpy as sc, matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dev_mdd import load_reference, build_graph
from fig5_pfczhu_umaps import scatter, COL, MODCOL, DEV, ARMS, OUT, TITLE

LAYERS = ['L23', 'L24', 'L35', 'L46', 'L56', 'none']
LCOL = dict(zip(LAYERS, ['#1b9e77', '#66c2a5', '#e6ab02', '#d95f02', '#7570b3', '#bbbbbb']))


def main():
    p = argparse.ArgumentParser(); p.add_argument('--arms', nargs='+', default=['T_off', 'T_on', 'PUB', 'P_off', 'dmLw003s0_on', 'dmLw003s0'])
    p.add_argument('--recompute', action='store_true', help='recompute saved UMAPs'); p.add_argument('--out', default='mdd_umaps.png'); a = p.parse_args()
    ref = load_reference(); o = ref.obs; tgt = (o.source_or_target == 'target').values
    mod = o.modality.astype(str).values[tgt]; pt = o.ordinal_pseudotime.values.astype(float)[tgt]
    layer = o.SubClusters.astype(str).str.extract(r'_(L\d\d)_')[0].fillna('none').values[tgt]
    fig = plt.figure(figsize=(22, 4.8 * len(a.arms)), layout='constrained')
    subf = np.atleast_1d(fig.subfigures(len(a.arms), 1))
    for sf, arm in zip(subf, a.arms):
        ax = sf.subplots(1, 5)
        X = np.load(os.path.join(ARMS, f'{arm}.npy'))[tgt]
        Uj = (ref.obsm['X_umap'] if arm == 'PUB' else np.load(os.path.join(ARMS, f'{arm}_umap.npy')))[tgt]
        imp = pd.read_csv(os.path.join(ARMS, f'{arm}_labels.csv.gz')).imputed.astype(str).values[tgt]
        f = os.path.join(OUT, f'mdd_only_umap_{arm}.npy')
        if os.path.exists(f) and not a.recompute:
            U = np.load(f)
        else:
            ad = anndata.AnnData(X=X.astype(np.float32)); build_graph(ad); sc.tl.umap(ad, random_state=0); U = ad.obsm['X_umap']; np.save(f, U)
        icol = np.array([COL.get(l, '#bbbbbb') for l in imp])
        scatter(ax[0], Uj, icol, 'joint with PFC_Zhu: MDD nuclei, imputed label')
        scatter(ax[1], U, icol, 'MDD only: imputed label (from joint)')
        scatter(ax[2], U, np.array([LCOL[l] for l in layer]), 'MDD only: layer of original subcluster')
        scatter(ax[3], U, np.array([MODCOL[m] for m in mod]), 'MDD only: modality')
        sca = scatter(ax[4], U, pt, 'MDD only: ordinal pseudotime', cmap='viridis')
        sf.colorbar(sca, ax=ax[4], fraction=0.04, pad=0.01)
        sf.suptitle(TITLE.get(arm, arm), x=0.005, ha='left', fontsize=11, fontweight='bold')
        nn = NearestNeighbors(n_neighbors=31).fit(X).kneighbors(X, return_distance=False)[:, 1:]
        has = layer != 'none'
        print(f"{arm:14s} MDD: other-modality 30-NN {np.mean(mod[nn] != mod[:, None]):.3f}  same-layer (layered nuclei) "
              f"{np.mean((layer[nn] == layer[:, None])[has]):.3f}  same imputed label {np.mean(imp[nn] == imp[:, None]):.3f}  "
              f"pt smooth {spearmanr(pt, pt[nn].mean(1)).correlation:.3f}  imputed EN {np.mean(imp == 'EN'):.2f}")
    h = [plt.Line2D([], [], ls='', marker='o', color=COL[d], label=d) for d in DEV] + \
        [plt.Line2D([], [], ls='', marker='o', color=LCOL[l], label=l if l != 'none' else 'no layer') for l in LAYERS] + \
        [plt.Line2D([], [], ls='', marker='o', color=c, label=m) for m, c in MODCOL.items()]
    fig.legend(handles=h, loc='outside lower center', ncol=len(h), fontsize=9, frameon=False)
    out = a.out if os.path.isabs(a.out) else os.path.join(OUT, a.out)
    fig.savefig(out, dpi=110)
    print('saved', out)


if __name__ == '__main__':
    main()
