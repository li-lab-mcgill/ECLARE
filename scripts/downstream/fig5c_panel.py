"""
Fig. 5c as published (developmental_post_hoc.devmdd_fig1): per imputed developmental label (majority of the 10 nearest PFC_Zhu nuclei in
the joint graph) and MDD condition, mean ordinal pseudotime of those 10 developmental neighbours (mean +- s.e.m. over MDD nuclei), labels with
> 25 MDD nuclei, horizontal bars (Pastel1), x from 30 to 62. Independent of the Leiden clustering; depends on the embedding through the
neighbour graph (published recipe, dev_mdd.build_graph). STORED = the stored published graph; an arm with a fixed graph
(fig5_final/<arm>/graph.h5ad) uses that graph's imputed labels and neighbour pseudotime.
  python fig5c_panel.py --arms STORED Lw01e8s0_off [--titles NAME="..."] [--outdir DIR] -> $OUTPATH/downstream/dev_mdd/branch/fig5eg/fig5c_<arms>.{png,pdf}, fig5c.csv
2026-12-02 (canvas note fig5c-j9): larger fonts all round (ticks / axis label 11 pt, legend 10 pt) in the same figure width, so the
bars are shorter and the y tick labels have more room; --outdir writes into the Fig. 5 checkpoint folder.
2026-12-04 (user): colours reversed to match Fig. 5e / 5g (case pink, control blue; same Pastel1 shades); narrower panel (--width,
saved at 300 dpi like 5d); cases drawn above controls (hue_order). Later 2026-12-04 (user): x-axis ~1.8 x wider than the
3.2-in version (1.97 in) and larger fonts (--font, default 14 pt; legend 13 pt): --width default 5.2 in.
"""
import os, sys, argparse, warnings
os.environ.setdefault('MKL_THREADING_LAYER', 'GNU'); os.environ.setdefault('MPLBACKEND', 'Agg'); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, anndata, seaborn as sns, matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dev_mdd import load_reference, build_graph, label_transfer, DEV_TYPES
from fig5_branch import ARMS_DIR, OUT
from fig5eg_branch import FIG


def table(name, ref):
    o = ref.obs
    fixed = os.path.join(OUT, 'fig5_final', name, 'graph.h5ad')
    if name != 'STORED' and os.path.exists(fixed):   # fixed graph of fig5_final.py: its imputed labels and neighbour pseudotime
        g = anndata.read_h5ad(fixed, backed='r').obs
        tgt = (o.source_or_target == 'target').values
        df = pd.DataFrame({'most_common_cluster': g['imputed'].values[tgt], 'mean_neighbors_ordinal_pseudotime': g['neighbour_pt'].values[tgt],
                           'Condition': o['Condition'].values[tgt].astype(str)})
        df = df[df.most_common_cluster != ''].dropna()
        keep = df.most_common_cluster.value_counts(); keep = keep[keep > 25].index
        df = df[df.most_common_cluster.isin(keep)]
        df['most_common_cluster'] = pd.Categorical(df.most_common_cluster, categories=[t for t in DEV_TYPES if t in keep], ordered=True)
        print(name, 'from fixed graph', fixed, flush=True)
        return df.assign(arm=name)
    if name == 'STORED':
        ad = anndata.AnnData(X=np.zeros((ref.n_obs, 1), np.float32), obs=o[['ordinal_pseudotime', 'ClustersMapped', 'source_or_target']].copy())
        ad.obsp['distances'] = ref.obsp['distances']
    else:
        X = np.load(os.path.join(ARMS_DIR, f'{name}.npy')).astype(np.float32)
        ad = anndata.AnnData(X=X, obs=o[['ordinal_pseudotime', 'ClustersMapped', 'source_or_target']].copy()); build_graph(ad)
    ad.obs_names = np.arange(ad.n_obs).astype(str)
    labs, means = label_transfer(ad)
    tgt = np.where((o.source_or_target == 'target').values)[0].astype(str)
    df = pd.DataFrame({'most_common_cluster': labs.reindex(tgt).values, 'mean_neighbors_ordinal_pseudotime': means.reindex(tgt).values,
                       'Condition': o['Condition'].values[tgt.astype(int)].astype(str)}).dropna()
    keep = df.most_common_cluster.value_counts(); keep = keep[keep > 25].index
    df = df[df.most_common_cluster.isin(keep)]
    df['most_common_cluster'] = pd.Categorical(df.most_common_cluster, categories=[t for t in DEV_TYPES if t in keep], ordered=True)
    return df.assign(arm=name)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--arms', nargs='+', required=True); p.add_argument('--titles', nargs='*', default=[])
    p.add_argument('--outdir', default=FIG); p.add_argument('--width', type=float, default=5.2, help='panel width (in) per arm')
    p.add_argument('--font', type=float, default=14, help='tick / axis-label font size (legend 1 pt smaller)')
    a = p.parse_args()
    titles = dict(t.split('=', 1) for t in a.titles)
    ref = load_reference()
    dfs = [table(n, ref) for n in a.arms]
    fig, axes = plt.subplots(1, len(dfs), figsize=(a.width * len(dfs), 4.2), squeeze=False, layout='constrained')
    rows = []
    for ax, df in zip(axes[0], dfs):
        sns.barplot(df, y='most_common_cluster', x='mean_neighbors_ordinal_pseudotime', hue='Condition', hue_order=['case', 'control'], errorbar='se',
                    palette={'case': '#fbb4ae', 'control': '#b3cde3'}, linewidth=2, edgecolor='.5', ax=ax)
        ax.set_xlabel('Ordinal Pseudotime', fontsize=a.font); ax.set_ylabel(''); ax.set_xlim(30, 62)
        ax.tick_params(labelsize=a.font)
        ax.legend(title='Condition', fontsize=a.font - 1, title_fontsize=a.font - 1, loc='upper right', markerscale=1.3)
        if len(dfs) > 1 or a.titles:
            ax.set_title(titles.get(df.arm.iloc[0], df.arm.iloc[0]), fontsize=a.font, loc='left')
        g = df.groupby(['most_common_cluster', 'Condition'], observed=True)['mean_neighbors_ordinal_pseudotime'].agg(['mean', 'sem', 'size']).reset_index()
        g['share'] = g['size'] / len(df); rows.append(g.assign(arm=df.arm.iloc[0]))
    tag = '_'.join(a.arms)
    fig.canvas.draw(); print('x-axis width (in):', round(axes[0][0].get_position().width * fig.get_figwidth(), 2))
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(a.outdir, f'fig5c_{tag}.{ext}'), dpi=300)
    t = pd.concat(rows); t.to_csv(os.path.join(a.outdir, f'fig5c_{tag}.csv'), index=False)
    pd.set_option('display.width', 200); print(t.round(2).to_string(index=False)); print('saved', os.path.join(a.outdir, f'fig5c_{tag}.png'))


if __name__ == '__main__':
    main()
