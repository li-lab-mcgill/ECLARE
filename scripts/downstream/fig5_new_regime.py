"""
Fig. 5 under the new regime: the PFC_Zhu (developmental) x MDD ExN co-embedding of the new-regime KD-CLIP students (PFC_Zhu teacher,
dropout off, MMD; kd_clip_mdd_dmnew0-2), with the published recipe of dev_mdd.py (PCA, 200-NN graph, Leiden 0.6, label transfer from
the 10 nearest PFC_Zhu nuclei, UMAP), and panels:
  5b  UMAPs: developmental label (PFC_Zhu) / MDD, modality, ordinal pseudotime, Leiden, branch, condition
  5c  mean developmental-neighbour pseudotime per imputed label and condition
  5e  per Leiden cluster along each branch, case - control difference in ordinal pseudotime (female, male), per modality, with the
      published cluster-level HAC test (dev_mdd.hac_test) and the donor-level composite (tiered_inference, tier 2)
  5g  the same for the EGR1 eRegulon cell score (published scores, dev_mdd_stats.egr1_obs)
Branches: the published branches are defined on the published graph (dev_mdd.PUBLISHED_PATHS: root cluster 5; L2/3 3, 11, 10, 9, 8;
L4-6 1, 6, 4, 7, 0). A new Leiden cluster is assigned the published branch (root / L23 / L46) that holds the majority (>= 50%) of its
MDD nuclei (same nuclei in both graphs), otherwise 'other'; each branch path = root + branch clusters ordered by mean ordinal
pseudotime. Ordinal pseudotime and eRegulon scores do not depend on the embedding; only clusters, branches and the layout do.

  python fig5_new_regime.py  -> $OUTPATH/downstream/dev_mdd/new_regime/{fig5b_<arm>.png, fig5c.png, fig5e_<arm>.png, fig5g_<arm>.png,
                                donors_<outcome>_<arm>.png, summary.csv, tier2.csv, branch_map_<arm>.csv}
"""
import os
import sys
import warnings

os.environ['OPENBLAS_NUM_THREADS'] = '2'; os.environ['OMP_NUM_THREADS'] = '2'; os.environ['MKL_NUM_THREADS'] = '2'
os.environ['MKL_THREADING_LAYER'] = 'GNU'; os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')

import argparse
import numpy as np
import pandas as pd
import anndata
import scanpy as sc
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env, load_student, embed
from dev_mdd import load_reference, raw_features, build_graph, label_transfer, hac_test, PUBLISHED_PATHS, DEV_TYPES
from dev_mdd_stats import target_obs, egr1_obs
from tiered_inference import donor_components, tier2, donor_figure

BG = '#fcfcfb'
ROOT = '5'
PUB_BRANCH = {**{c: 'L23' for c in PUBLISHED_PATHS['L23'] if c != ROOT}, **{c: 'L46' for c in PUBLISHED_PATHS['L46'] if c != ROOT}, ROOT: 'root'}


def branch_map(new_leiden, pub_leiden, pt):
    lab = pub_leiden.astype(str).map(PUB_BRANCH).fillna('other')
    tab = pd.crosstab(new_leiden.astype(str), lab, normalize='index')
    rows = []
    for cl, r in tab.iterrows():
        b = r.idxmax() if r.max() >= 0.5 else 'other'
        rows.append(dict(leiden=cl, branch=b, share=round(float(r.max()), 3), **{f'share_{k}': round(float(v), 3) for k, v in r.items()},
                         mean_pt=float(pt[new_leiden.astype(str) == cl].mean()), n=int((new_leiden.astype(str) == cl).sum())))
    m = pd.DataFrame(rows)
    paths = {}
    for br in ['L23', 'L46']:
        sel = m[m.branch.isin(['root', br])].sort_values('mean_pt')
        paths[br] = sel.leiden.tolist()
    return m, paths


def cluster_diffs(o, value, paths):
    rows = []
    for br, path in paths.items():
        for sex in ['female', 'male']:
            for mod in ['RNA', 'ATAC']:
                d = o[(o.Sex == sex) & (o.modality == mod)]
                for i, cl in enumerate(path):
                    x = d[d.leiden == cl]
                    a, b = x[x.case == 1][value], x[x.case == 0][value]
                    if len(a) < 3 or len(b) < 3:
                        continue
                    diff = a.mean() - b.mean(); se = np.sqrt(a.var() / len(a) + b.var() / len(b))
                    rows.append(dict(branch=br, sex=sex, modality=mod, step=i, leiden=cl, diff=diff, se=se, n_case=len(a), n_ctrl=len(b)))
    return pd.DataFrame(rows)


def diff_figure(cd, hac, path, title, ylabel):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), facecolor=BG, sharey='row')
    C = {'female': '#d03b3d', 'male': '#2a78d6'}
    for i, mod in enumerate(['RNA', 'ATAC']):
        for j, br in enumerate(['L23', 'L46']):
            ax = axes[i, j]; ax.set_facecolor(BG)
            for sex, off in [('female', -0.1), ('male', 0.1)]:
                z = cd[(cd.branch == br) & (cd.modality == mod) & (cd.sex == sex)]
                ax.errorbar(z.step + off, z['diff'], yerr=1.96 * z.se, fmt='o-', color=C[sex], ms=4, lw=1.2, capsize=0, alpha=0.9,
                            label=f"{sex}" + (f" (HAC p={hac.get((br, sex, mod), np.nan):.2g})" if (br, sex, mod) in hac else ''))
            ax.axhline(0, color='#898781', lw=0.8)
            z = cd[(cd.branch == br) & (cd.modality == mod)].drop_duplicates('step').sort_values('step')
            ax.set_xticks(z.step); ax.set_xticklabels(z.leiden, fontsize=8)
            ax.set_title(f'{br.replace("L23", "L2/3").replace("L46", "L4-6")} branch, {mod}', fontsize=10, loc='left')
            ax.legend(fontsize=7.5, frameon=False)
            for s in ['top', 'right']:
                ax.spines[s].set_visible(False)
        axes[i, 0].set_ylabel(ylabel)
    for ax in axes[1]:
        ax.set_xlabel('Leiden cluster along the branch (ordered by mean ordinal pseudotime)')
    fig.suptitle(title + '  (MDD - control, mean +/- 95% CI over nuclei)', x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout(); fig.savefig(path, dpi=160, facecolor=BG); plt.close(fig)


def umap_figure(ad, bmap, path, title):
    o = ad.obs.copy()
    o['label'] = np.where(o.source_or_target == 'source', o.ClustersMapped.astype(str), 'MDD ExN')
    o['branch'] = o['leiden'].astype(str).map(bmap.set_index('leiden').branch).fillna('other')
    o.loc[o.source_or_target == 'source', 'branch'] = 'PFC_Zhu'
    o['condition'] = np.where(o.source_or_target == 'source', 'PFC_Zhu', o['Condition'].astype(str))
    for c in ['label', 'branch', 'condition', 'modality', 'leiden']:
        o[c] = o[c].astype('category')
    ad.obs = o
    keys = [('label', 'developmental label / MDD'), ('modality', 'modality'), ('ordinal_pseudotime', 'ordinal pseudotime'),
            ('leiden', 'Leiden (resolution 0.6)'), ('branch', 'branch (mapped from the published graph)'), ('condition', 'condition')]
    idx = np.random.default_rng(0).permutation(ad.n_obs)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), facecolor=BG)
    for ax, (k, lab) in zip(axes.ravel(), keys):
        sc.pl.umap(ad[idx], color=k, ax=ax, show=False, title=lab, size=6, frameon=True, legend_fontsize=7,
                   cmap='Spectral_r' if k == 'ordinal_pseudotime' else None, legend_loc='on data' if k == 'leiden' else 'right margin')
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title, x=0.01, ha='left', fontsize=11); fig.tight_layout(); fig.savefig(path, dpi=160, facecolor=BG); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--students', nargs='+', default=['N:kd_clip_mdd_dmnew0:MDD/PFC_Zhu:0', 'N1:kd_clip_mdd_dmnew1:MDD/PFC_Zhu:0',
                                                     'N2:kd_clip_mdd_dmnew2:MDD/PFC_Zhu:0'])
    p.add_argument('--latents', nargs='+', default=[], help='NAME=path.npy: saved latents in reference order (fig5_candidates.py arms/)')
    p.add_argument('--tag', default='new_regime', help='output subfolder of dev_mdd/')
    a = p.parse_args()
    _, outpath, _ = setup_env()
    out = os.path.join(outpath, 'downstream', 'dev_mdd', a.tag); os.makedirs(out, exist_ok=True)
    ref = load_reference(); feats = raw_features(ref)
    o_pt = target_obs(); o_pt['modality'] = o_pt['modality'].astype(str)
    o_eg = egr1_obs()
    summ, t2s, f5c = [], [], []
    items = ([] if a.latents else a.students) + [f'{x.split("=", 1)[0]}:file={x.split("=", 1)[1]}' for x in a.latents]
    for item in items:
        name, spec = item.split(':', 1)
        if spec.startswith('file='):
            X = np.load(spec[5:]).astype(np.float32); assert X.shape[0] == ref.n_obs
        else:
            model, _ = load_student(spec)
            X = None
            for (st, m), (mask, sub) in feats.items():
                z, za = embed(model, sub if m == 'RNA' else None, sub if m == 'ATAC' else None, dropout=False)
                z = z if m == 'RNA' else za
                if X is None:
                    X = np.zeros((ref.n_obs, z.shape[1]), dtype=np.float32)
                X[mask] = z.numpy()
        ad = anndata.AnnData(X=X, obs=ref.obs[['ClustersMapped', 'modality', 'ordinal_pseudotime', 'source_or_target', 'Condition', 'Sex', 'donor']].copy())
        build_graph(ad); sc.tl.umap(ad, random_state=0)
        labels, means = label_transfer(ad)
        tgt = (ad.obs.source_or_target == 'target').values
        new = ad.obs.loc[tgt, 'leiden'].astype(str)
        bmap, paths = branch_map(new, ref.obs.loc[new.index, 'leiden'], ad.obs.loc[tgt, 'ordinal_pseudotime'])
        bmap.to_csv(os.path.join(out, f'branch_map_{name}.csv'), index=False)
        print(name, 'paths', paths, flush=True)
        umap_figure(ad.copy(), bmap, os.path.join(out, f'fig5b_{name}.png'), f'Fig. 5b, new regime KD-CLIP ({spec})')
        oo = ad.obs.loc[tgt].assign(imputed=labels.reindex(new.index).values, neighbour_pt=means.reindex(new.index).values)
        tab = oo.groupby(['imputed', 'Condition'], observed=True)['neighbour_pt'].mean().unstack()
        for t in DEV_TYPES:
            if t in tab.index:
                f5c.append(dict(arm=name, imputed=t, case=tab.loc[t].get('case'), control=tab.loc[t].get('control'), share=float((oo.imputed == t).mean())))
        ## Fig. 5e: ordinal pseudotime; HAC per branch x sex x modality as published, then donor-level composite
        o = o_pt.copy(); o['leiden'] = new.reindex(o.index).astype(str).values
        hac = {}
        df_all = ad.obs.loc[tgt].assign(leiden=new.values)
        for br, path in paths.items():
            for sex in ['female', 'male']:
                for mod in ['RNA', 'ATAC']:
                    d = df_all[(df_all.Sex == sex) & (df_all.modality == mod)]
                    r = hac_test(d, path)
                    hac[(br, sex, mod)] = r['p_one_sided']
                    summ.append(dict(arm=name, outcome='fig5e_pseudotime', branch=br, sex=sex, modality=mod, **r))
        cd = cluster_diffs(o[o.leiden.isin(set(sum(paths.values(), [])))], 'pt', paths)
        diff_figure(cd, hac, os.path.join(out, f'fig5e_{name}.png'), f'Fig. 5e, new regime ({name}): ordinal pseudotime', 'case - control, ordinal pseudotime')
        oo5 = o[o.leiden.isin(set(sum(paths.values(), [])))]
        dm, _, cols = donor_components(oo5, paths, 'pt'); t2 = tier2(dm, cols)
        donor_figure(dm, cols, t2, 'cluster-adjusted ordinal pseudotime (donor mean)', f'Fig. 5e donor level, new regime ({name})',
                     os.path.join(out, f'donors_fig5e_{name}.png'))
        t2s.append(t2.assign(arm=name, outcome='fig5e_pseudotime'))
        ## Fig. 5g: EGR1 eRegulon score (published scores; RNA rows gene-based, ATAC rows region-based)
        e = o_eg.copy(); e['leiden'] = new.reindex(e.index).astype(str).values
        e = e[e.leiden.isin(set(sum(paths.values(), [])))]
        cd = cluster_diffs(e, 'score', paths)
        diff_figure(cd, {}, os.path.join(out, f'fig5g_{name}.png'), f'Fig. 5g, new regime ({name}): EGR1 eRegulon cell score', 'case - control, EGR1 score')
        dm, _, cols = donor_components(e, paths, 'score'); t2 = tier2(dm, cols)
        donor_figure(dm, cols, t2, 'cluster-adjusted EGR1 score\n(donor mean, published units)', f'Fig. 5g donor level, new regime ({name})',
                     os.path.join(out, f'donors_fig5g_{name}.png'))
        t2s.append(t2.assign(arm=name, outcome='fig5g_egr1'))
        dr, _, cr = donor_components(e[e.modality == 'RNA'], paths, 'score'); t2r = tier2(dr, cr)
        t2s.append(t2r.assign(arm=name, outcome='fig5g_egr1_rna_only'))
        pd.DataFrame(summ).to_csv(os.path.join(out, 'summary.csv'), index=False)
        pd.concat(t2s).to_csv(os.path.join(out, 'tier2.csv'), index=False)
    c = pd.DataFrame(f5c); c.to_csv(os.path.join(out, 'fig5c.csv'), index=False)
    fig, axes = plt.subplots(1, len(items), figsize=(4.5 * len(items), 3.8), facecolor=BG, sharey=True)
    for ax, (arm, z) in zip(np.atleast_1d(axes), c.groupby('arm', sort=False)):
        z = z.set_index('imputed').reindex([t for t in DEV_TYPES if t in z.imputed.values])
        x = np.arange(len(z)); ax.bar(x - 0.2, z.control, 0.4, color='#2a78d6', label='control'); ax.bar(x + 0.2, z.case, 0.4, color='#eb6834', label='MDD')
        ax.set_xticks(x); ax.set_xticklabels(z.index, rotation=45, ha='right', fontsize=8); ax.set_title(f'{arm}', fontsize=10, loc='left'); ax.set_facecolor(BG)
    np.atleast_1d(axes)[0].set_ylabel('developmental-neighbour pseudotime'); np.atleast_1d(axes)[0].legend(fontsize=8, frameon=False)
    fig.suptitle('Fig. 5c, new regime: mean pseudotime of the 10 nearest PFC_Zhu neighbours, per imputed label', x=0.01, ha='left', fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'fig5c.png'), dpi=160, facecolor=BG); plt.close(fig)
    s = pd.DataFrame(summ)
    pd.set_option('display.width', 220)
    print(s[s.sex == 'female'][['arm', 'outcome', 'branch', 'modality', 'beta', 'p_one_sided', 'n_clusters', 'n_clusters_case_gt_control']].round(4).to_string(index=False))
    t = pd.concat(t2s); print(t.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
