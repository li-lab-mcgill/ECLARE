"""
PFC_Zhu (developmental) nuclei in the Fig. 5 KD-CLIP embeddings (2026-11-27), per model:
  joint      the PFC_Zhu half of the PFC_Zhu + MDD co-embedding UMAP (published recipe, computed on both datasets; as Fig. 5b)
  PFC only   UMAP of the PFC_Zhu latents alone (same recipe: PCA 30, PCs to 66% variance, 200-NN, UMAP random_state 0)
Models: published Fig. 5 (stored embedding, dropout on; its stored UMAP) and dmLw003s0 (dropout 0.3 + clean-pass MMD 0.03, learned
temperatures; one dropout draw, seed 0). Latents / joint UMAPs from fig5_candidates.py (arms PUB, dmLw003s0_on).
  python fig5_pfczhu_umaps.py [--arms PUB dmLw003s0_on] -> $OUTPATH/downstream/dev_mdd/look/pfczhu_umaps.png
"""
import os, sys, argparse, warnings
os.environ.setdefault('MKL_THREADING_LAYER', 'GNU'); os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')
import numpy as np, anndata, scanpy as sc, matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import setup_env
from dev_mdd import load_reference, build_graph

_, OUTPATH, _ = setup_env()
ARMS = os.path.join(OUTPATH, 'downstream', 'dev_mdd', 'collapse', 'arms')
OUT = os.path.join(OUTPATH, 'downstream', 'dev_mdd', 'look')
DEV = ['RG', 'IPC', 'EN-fetal-early', 'EN-fetal-late', 'EN']
COL = dict(zip(DEV, ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']))
MODCOL = {'RNA': '#4c72b0', 'ATAC': '#dd8452'}
TITLE = {'P_off': 'Student: published Fig. 5 KD-CLIP (dropout off, eval mode)', 'dmLw003s0': 'Student dmLw003s0: dropout 0.3 + clean-pass MMD 0.03 (dropout off, eval mode)', 'T_off': 'Teacher: PFC_Zhu CLIP clip_mdd_04163347 (eval mode, as used in distillation)', 'T_on': 'Teacher: PFC_Zhu CLIP clip_mdd_04163347 (one dropout draw)', 'PUB': 'Student: published Fig. 5 KD-CLIP (stored embedding, dropout on)', 'dmLw003s0_on': 'Student dmLw003s0: dropout 0.3 + clean-pass MMD 0.03 (one dropout draw)'}

TITLE.update({f'T_{t}': f'Teacher {t}: ' + d for t, d in [('f5Tpub', 'published regime retrained (eval mode)'), ('f5Tp0m10', 'dropout 0 + MMD 10 (eval mode)'),
    ('f5Tcm10', 'dropout 0.3 + clean-pass MMD 10 (eval mode)'), ('f5Tp0m100', 'dropout 0 + MMD 100 (eval mode)'), ('f5Tcm100', 'dropout 0.3 + clean-pass MMD 100 (eval mode)')]})


def scatter(ax, U, c, title, cmap=None):
    o = np.random.default_rng(0).permutation(len(U))
    sca = ax.scatter(U[o, 0], U[o, 1], c=c[o] if cmap is None else c[o], cmap=cmap, s=3, lw=0, rasterized=True)
    ax.set_title(title, fontsize=9, loc='left'); ax.set_xticks([]); ax.set_yticks([])
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    return sca


def main():
    p = argparse.ArgumentParser(); p.add_argument('--arms', nargs='+', default=['T_off', 'T_on', 'PUB', 'P_off', 'dmLw003s0_on', 'dmLw003s0']); p.add_argument('--recompute', action='store_true', help='recompute saved UMAPs'); a = p.parse_args()
    ref = load_reference()
    src = (ref.obs.source_or_target == 'source').values
    lab = ref.obs.ClustersMapped.astype(str).values[src]; mod = ref.obs.modality.astype(str).values[src]
    pt = ref.obs.ordinal_pseudotime.values.astype(float)[src]
    fig = plt.figure(figsize=(18, 4.8 * len(a.arms)), layout='constrained')
    axes = np.array([sf.subplots(1, 4) for sf in np.atleast_1d(fig.subfigures(len(a.arms), 1))])
    for r, arm in enumerate(a.arms):
        X = np.load(os.path.join(ARMS, f'{arm}.npy'))[src]
        Uj = (ref.obsm['X_umap'] if arm == 'PUB' else np.load(os.path.join(ARMS, f'{arm}_umap.npy')))[src]
        f = os.path.join(OUT, f'pfczhu_only_umap_{arm}.npy')
        if os.path.exists(f) and not a.recompute:  # saved layout (redraw only)
            U = np.load(f)
        else:
            ad = anndata.AnnData(X=X.astype(np.float32)); build_graph(ad); sc.tl.umap(ad, random_state=0); U = ad.obsm['X_umap']
            np.save(f, U)
        ax = axes[r]
        scatter(ax[0], Uj, np.array([COL.get(l, '#bbbbbb') for l in lab]), 'joint with MDD: PFC_Zhu nuclei, cell type')
        scatter(ax[1], U, np.array([COL.get(l, '#bbbbbb') for l in lab]), 'PFC_Zhu only: cell type')
        scatter(ax[2], U, np.array([MODCOL[m] for m in mod]), 'PFC_Zhu only: modality')
        sca = scatter(ax[3], U, pt, 'PFC_Zhu only: ordinal pseudotime', cmap='viridis')
        fig.colorbar(sca, ax=ax[3], fraction=0.04, pad=0.01)
        ax[0].figure.suptitle(TITLE.get(arm, arm), x=0.005, ha='left', fontsize=11, fontweight='bold')
    h = [plt.Line2D([], [], ls='', marker='o', color=COL[d], label=d) for d in DEV] + \
        [plt.Line2D([], [], ls='', marker='o', color=c, label=m) for m, c in MODCOL.items()]
    fig.legend(handles=h, loc='outside lower center', ncol=len(h), fontsize=9, frameon=False)
    fig.savefig(os.path.join(OUT, 'pfczhu_umaps.png'), dpi=130)
    print('saved', os.path.join(OUT, 'pfczhu_umaps.png'))


if __name__ == '__main__':
    main()
