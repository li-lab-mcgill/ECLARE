"""
Fig. 5b-style panels (developmental data / MDD imputed / MDD PAGA with label pies, as fig5_candidates.py) for arms of the branch search
(fig5_branch.py), next to the published Fig. 5b redrawn. Uses each arm's saved joint UMAP, Leiden clusters and imputed labels; the joint
graph (published recipe) is rebuilt from the saved latents for the PAGA connectivities of the MDD subgraph.
  python fig5b_branch_panels.py --rows NAME ... [--titles NAME="..." ...] --out fig5b_sheet.png
  -> $OUTPATH/downstream/dev_mdd/branch/<out>
"""
import os, sys, argparse, warnings
os.environ.setdefault('MKL_THREADING_LAYER', 'GNU'); os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, anndata, matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dev_mdd import load_reference, build_graph
import fig5_candidates as fc
from fig5_branch import OUT, ARMS_DIR


def main():
    p = argparse.ArgumentParser(); p.add_argument('--rows', nargs='+', required=True); p.add_argument('--titles', nargs='*', default=[])
    p.add_argument('--out', default='fig5b_sheet.png'); a = p.parse_args()
    titles = dict(t.split('=', 1) for t in a.titles)
    ref = load_reference(); R = fc.Reference(ref); tgt = ~R.src
    rows = ['__published__'] + a.rows
    fig, axes = plt.subplots(len(rows), 3, figsize=(11, 3.7 * len(rows)))
    for ax3, name in zip(np.atleast_2d(axes), rows):
        if name == '__published__':
            fc.panel(ax3, R.umap, R.leiden, R.imputed, R, tgt, (R.paga_keys, R.paga))
            ax3[0].text(0, 1.12, 'Published Fig. 5b (stored embedding, one dropout draw), redrawn', transform=ax3[0].transAxes, fontsize=9, fontweight='bold')
            continue
        X = np.load(os.path.join(ARMS_DIR, f'{name}.npy'))
        Ua = np.load(os.path.join(ARMS_DIR, f'{name}_umap.npy'))
        lab = pd.read_csv(os.path.join(ARMS_DIR, f'{name}_labels.csv.gz'), dtype=str)
        lei = lab.leiden.values.astype(str); imp = lab.imputed.where(lab.imputed.notna(), None).values.astype(object)
        ad = anndata.AnnData(X=X.astype(np.float32)); ad.obs_names = np.arange(ad.n_obs).astype(str)
        build_graph(ad)
        t = np.where(tgt)[0]
        keys, Pc = fc.paga_conn(ad[t], lei[t])
        fc.panel(ax3, Ua, lei, imp, R, tgt, (keys, Pc))
        ax3[0].text(0, 1.12, titles.get(name, name), transform=ax3[0].transAxes, fontsize=9, fontweight='bold')
    fig.tight_layout(); out = a.out if os.path.isabs(a.out) else os.path.join(OUT, a.out)
    fig.savefig(out, dpi=110); print('saved', out)


if __name__ == '__main__':
    main()
