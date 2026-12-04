"""
Fig. 5 embeddings without the published model's dead nuclei (2026-11-27). Dead = nuclei whose first (any) hidden ReLU layer is all zero
in the published KD-CLIP model kd_clip_mdd_07185908 in eval mode (fig5_dead_units.dead_masks): 16% of MDD RNA and 23% of PFC_Zhu RNA
nuclei; in the published embedding they form the compact low-pseudotime RNA blob. The same nuclei are removed from every arm, then:
  joint      PFC_Zhu + MDD co-embedding re-laid out with the published recipe (PCA 30, PCs to 66% variance, 200-NN, UMAP seed 0)
  PFC only   PFC_Zhu latents alone, same recipe
Panel 0 checks the mask: published PFC_Zhu-only UMAP (all nuclei) coloured dead / alive.
  python fig5_drop_dead.py [--arms PUB dmLw003s0_on] -> $OUTPATH/downstream/dev_mdd/look/{published_dead_mask.npy, drop_dead_umaps.png}
"""
import os, sys, argparse, warnings
os.environ.setdefault('MKL_THREADING_LAYER', 'GNU'); os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')
import numpy as np, anndata, scanpy as sc, matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import setup_env, load_student
from dev_mdd import load_reference, raw_features, build_graph
from fig5_dead_units import dead_masks
from fig5_pfczhu_umaps import scatter, COL, MODCOL, DEV, ARMS, OUT, TITLE

_, OUTPATH, _ = setup_env()


def dead_mask(ref):
    f = os.path.join(OUT, 'published_dead_mask.npy')
    if not os.path.exists(f):
        model, _ = load_student('kd_clip_mdd_07185908:MDD/PFC_Zhu:0')
        np.save(f, np.any(dead_masks(model, raw_features(ref), ref.n_obs), axis=0))
    return np.load(f)


def umap(X):
    ad = anndata.AnnData(X=X.astype(np.float32)); build_graph(ad); sc.tl.umap(ad, random_state=0)
    return ad.obsm['X_umap']


def main():
    p = argparse.ArgumentParser(); p.add_argument('--arms', nargs='+', default=['PUB', 'dmLw003s0_on']); p.add_argument('--recompute', action='store_true', help='recompute saved UMAPs'); a = p.parse_args()
    ref = load_reference(); o = ref.obs
    src = (o.source_or_target == 'source').values; mod = o.modality.astype(str).values
    lab = o.ClustersMapped.astype(str).values; pt = o.ordinal_pseudotime.values.astype(float)
    dead = dead_mask(ref)
    for st in [True, False]:
        for m in ['RNA', 'ATAC']:
            g = (src == st) & (mod == m)
            print(f"{'PFC_Zhu' if st else 'MDD'} {m}: dead {dead[g].mean():.3f} (n {dead[g].sum()}), median pseudotime dead "
                  f"{np.nanmedian(pt[g & dead]) if (g & dead).any() else np.nan:.1f} vs alive {np.nanmedian(pt[g & ~dead]):.1f}")
    keep = ~dead
    fig = plt.figure(figsize=(18, 4.8 * (len(a.arms) + 1)), layout='constrained')
    axes = np.array([sf.subplots(1, 4) for sf in fig.subfigures(len(a.arms) + 1, 1)])
    ## check row: published PFC_Zhu-only UMAP of all nuclei (from fig5_pfczhu_umaps.py), dead highlighted
    U0 = np.load(os.path.join(OUT, 'pfczhu_only_umap_PUB.npy'))
    d0 = dead[src]
    scatter(axes[0, 0], U0, np.where(d0, '#d62728', '#cccccc'), 'published, PFC_Zhu only, all nuclei: dead (red)')
    scatter(axes[0, 1], U0, np.array([MODCOL[x] for x in mod[src]]), 'published, PFC_Zhu only, all nuclei: modality')
    scatter(axes[0, 2], U0, pt[src], 'published, PFC_Zhu only, all nuclei: ordinal pseudotime', cmap='viridis')
    axes[0, 3].axis('off')
    axes[0, 0].figure.suptitle('Check: which nuclei are dead in the published model', x=0.005, ha='left', fontsize=11, fontweight='bold')
    for r, arm in enumerate(a.arms, start=1):
        X = np.load(os.path.join(ARMS, f'{arm}.npy'))
        js = src[keep]; s = keep & src
        fj, fp = os.path.join(OUT, f'drop_dead_joint_umap_{arm}.npy'), os.path.join(OUT, f'drop_dead_pfczhu_umap_{arm}.npy')
        if os.path.exists(fj) and os.path.exists(fp) and not a.recompute:  # saved layouts (redraw only)
            Uj, Up = np.load(fj), np.load(fp)
        else:
            Uj = umap(X[keep]); Up = umap(X[s]); np.save(fj, Uj); np.save(fp, Up)
        ax = axes[r]
        scatter(ax[0], Uj[js], np.array([COL.get(l, '#bbbbbb') for l in lab[keep][js]]), 'joint with MDD (re-laid out): PFC_Zhu nuclei, cell type')
        scatter(ax[1], Up, np.array([COL.get(l, '#bbbbbb') for l in lab[s]]), 'PFC_Zhu only: cell type')
        scatter(ax[2], Up, np.array([MODCOL[x] for x in mod[s]]), 'PFC_Zhu only: modality')
        sca = scatter(ax[3], Up, pt[s], 'PFC_Zhu only: ordinal pseudotime', cmap='viridis')
        fig.colorbar(sca, ax=ax[3], fraction=0.04, pad=0.01)
        ax[0].figure.suptitle(TITLE.get(arm, arm) + ', dead nuclei removed', x=0.005, ha='left', fontsize=11, fontweight='bold')
    h = [plt.Line2D([], [], ls='', marker='o', color=COL[d], label=d) for d in DEV] + \
        [plt.Line2D([], [], ls='', marker='o', color=c, label=m) for m, c in MODCOL.items()]
    fig.legend(handles=h, loc='outside lower center', ncol=len(h), fontsize=9, frameon=False)
    fig.savefig(os.path.join(OUT, 'drop_dead_umaps.png'), dpi=110)
    print('saved', os.path.join(OUT, 'drop_dead_umaps.png'))


if __name__ == '__main__':
    main()
