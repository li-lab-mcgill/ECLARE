"""
Final Fig. 4b / 4c (revised 2026-11-22, published look): seaborn Set2 bars (ECLARE / scJoint / GLUE), grey bar edges, black bootstrap
95% intervals (n = 500 nucleus resamples), x = reference variable / metric (horizontal tick labels, no x-axis title), hue = method; no seed markers.
Embeddings and graph as fig4_consensus.py (15-NN PCA graph, IN/ExNeu branch-point root, fig4_sensitivity.trajectory_variant);
ECLARE = KL students (LOSO consensus OT, dropout 0.3 + MMD on a dropout-free pass, eval-mode embedding), bar = mean of the 3 training
seeds, interval = bootstrap of that seed mean (the same nucleus resample applied to the 3 seeds, then averaged). scJoint and GLUE =
stored embeddings on the nuclei shared with the published ECLARE embedding (as published), with the reference nuclei's labels
(sub cell type, lineage, age range, ordinal pseudotime) for every method.
Bootstrap (cheap, no re-clustering): DPT, the kNN graph and the Leiden clusters are fixed; nuclei are resampled and the statistic is
recomputed (Spearman; per-nucleus LISI -> scaled median as scib; NMI of the fixed Leiden (res 0.25) clusters vs labels; within-cell-type
Spearman = nucleus-weighted mean over sub cell types with >= 30 nuclei, as fig4a_new_regime.shortcut_rows).
  main  fig4b_final   cLISI lineage, iLISI modality, NMI / ARI cell type, NMI / ARI age range
        fig4c_final   DPT vs ordinal pseudotime / age range (overall); no method legend (fig4c_final_legend has it)
        fig4bc_final  4b and 4c side by side, shared method legend centred between them (2026-12-03)
  SI    fig4c_within_si   the same within cell type
        fig4c_variants_si training / ensembling variants (no-dropout consensus and LOSO consensus, 3 seeds each; dropout + clean MMD
                          consensus (1 seed) and LOSO consensus (3 seeds)), overall and within cell type
  python fig4c_final.py [--recompute] -> $OUTPATH/downstream/dev_velmeshev/consensus/{fig4b_final, fig4c_final, fig4c_within_si,
                                         fig4c_variants_si}.{png,pdf}, fig4bc_boot/{points.csv, boot_<arm>.npz}, fig4bc_values.csv
"""
import os
import sys
import argparse
import warnings

for v in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
    os.environ[v] = '4'
os.environ['MKL_THREADING_LAYER'] = 'GNU'; os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from common import setup_env

N_BOOT = 500
SET2 = sns.color_palette('Set2')
METHOD_COL = {'ECLARE': SET2[0], 'scJoint': SET2[1], 'GLUE': SET2[2]}
MAIN = [('ECLARE', ['KL', 'KL1', 'KL2']), ('scJoint', ['scJoint']), ('GLUE', ['glue'])]
VARIANTS = [('scJoint', ['scJoint']), ('GLUE', ['glue']),
            ('no dropout\nconsensus', ['C0', 'C1', 'C2']), ('no dropout\nLOSO consensus', ['L0', 'L1', 'L2']),
            ('dropout + clean MMD\nconsensus', ['K']), ('dropout + clean MMD\nLOSO consensus', ['KL', 'KL1', 'KL2'])]
STATS = ['spearman_ordinal', 'spearman_age', 'within_celltype_ordinal', 'within_celltype_age',
         'clisi_lineage', 'ilisi_modality', 'nmi_sub_cell_type', 'nmi_Age_Range', 'ari_sub_cell_type', 'ari_Age_Range',
         'nmi_Lineage', 'ari_Lineage']


def stats_fn(ad):
    """Point estimates and a closure computing every statistic on a resample (index array)."""
    import scanpy as sc
    from scipy.stats import spearmanr
    from scib.metrics.lisi import lisi_graph_py
    from sklearn.metrics import normalized_mutual_info_score as nmi, adjusted_rand_score as ari
    from dev_velmeshev import AGE_RANGES
    obs = ad.obs
    dpt = obs['dpt_pseudotime'].values.astype(float)
    age = pd.Categorical(obs['Age_Range'], categories=AGE_RANGES, ordered=True).codes
    ordv = obs['ordinal_pseudotime'].values.astype(float)
    ok = np.isfinite(dpt)
    ct = obs['sub_cell_type'].astype(str).values
    ad_m = ad.copy(); ad_m.obs['modality'] = ad_m.obs['modality'].astype('category'); ad_m.obs['Lineage'] = ad_m.obs['Lineage'].astype('category')
    il = np.asarray(lisi_graph_py(adata=ad_m, obs_key='modality', n_neighbors=15, n_cores=4)).ravel()
    cl = np.asarray(lisi_graph_py(adata=ad_m, obs_key='Lineage', n_neighbors=15, n_cores=4)).ravel()
    nb, nl = ad_m.obs['modality'].nunique(), ad_m.obs['Lineage'].nunique()
    sc.tl.leiden(ad_m, resolution=0.25, random_state=0, key_added='leiden_025')
    lei = ad_m.obs['leiden_025'].astype(str).values
    lab = {'sub_cell_type': ct, 'Age_Range': obs['Age_Range'].astype(str).values, 'Lineage': obs['Lineage'].astype(str).values}
    w_ok = ok & (age >= 0)

    def within(i, ref):
        i = i[w_ok[i]]; c = ct[i]; w, r = [], []
        for g in np.unique(c):
            j = i[c == g]
            if len(j) >= 30 and len(np.unique(ref[j])) > 1:
                w.append(len(j)); r.append(spearmanr(dpt[j], ref[j])[0])
        return float(np.average(r, weights=w))

    def f(i):
        io = i[ok[i]]
        return dict(spearman_ordinal=spearmanr(dpt[io], ordv[io])[0], spearman_age=spearmanr(dpt[io], age[io])[0],
                    within_celltype_ordinal=within(i, ordv), within_celltype_age=within(i, age),
                    clisi_lineage=(nl - np.nanmedian(cl[i])) / (nl - 1), ilisi_modality=(np.nanmedian(il[i]) - 1) / (nb - 1),
                    nmi_sub_cell_type=nmi(lab['sub_cell_type'][i], lei[i]), nmi_Age_Range=nmi(lab['Age_Range'][i], lei[i]),
                    ari_sub_cell_type=ari(lab['sub_cell_type'][i], lei[i]), ari_Age_Range=ari(lab['Age_Range'][i], lei[i]),
                    nmi_Lineage=nmi(lab['Lineage'][i], lei[i]), ari_Lineage=ari(lab['Lineage'][i], lei[i]))
    return f


def compute(base, out_boot, only=None):
    import anndata
    from dev_velmeshev import published_nuclei
    from fig4_sensitivity import trajectory_variant
    ref = published_nuclei()
    stored = {b: anndata.read_h5ad(os.path.join(os.path.dirname(os.path.dirname(base)), 'dev_post_hoc_results', f'{b}_adata.h5ad'))
              for b in ['scJoint', 'glue']}
    shared = ref.obs_names.intersection(stored['scJoint'].obs_names).intersection(stored['glue'].obs_names)
    arms = sorted({a for _, arms in MAIN + VARIANTS for a in arms})
    if only:
        arms = [a for a in arms if a in only]
    rows = []
    for arm in arms:
        f_npz = os.path.join(out_boot, f'boot_{arm}.npz')
        if arm in ('scJoint', 'glue'):
            ## labels from the reference nuclei: the stored scJoint / GLUE objects carry no sub cell type for ATAC nuclei ('nan'),
            ## which would make cell-type NMI / ARI and within-cell-type correlations not comparable with ECLARE
            s = stored[arm][shared]; obs = ref.obs.loc[shared].copy(); X = s.X
        else:
            X = np.load(os.path.join(base, f'{arm}_latents.npy')); obs = ref.obs
        ad = trajectory_variant(X, obs, 15, 'junction')
        f = stats_fn(ad)
        n = ad.n_obs
        pt = f(np.arange(n)); rows.append(dict(arm=arm, n=n, **pt))
        rng = np.random.default_rng(0)  # same resamples for every arm with the same nuclei (the ECLARE seeds)
        B = pd.DataFrame([f(rng.integers(0, n, n)) for _ in range(N_BOOT)])
        np.savez(f_npz, **{k: B[k].values for k in STATS})
        print(arm, n, {k: round(v, 3) for k, v in pt.items()}, flush=True)
    f = os.path.join(out_boot, 'points.csv'); new = pd.DataFrame(rows)
    if only and os.path.exists(f):
        old = pd.read_csv(f); new = pd.concat([old[~old.arm.isin(new.arm)], new])
    new.to_csv(f, index=False)


def summarize(out_boot, groups):
    pts = pd.read_csv(os.path.join(out_boot, 'points.csv')).set_index('arm')
    rows = []
    for name, arms in groups:
        boots = {k: np.mean([np.load(os.path.join(out_boot, f'boot_{a}.npz'))[k] for a in arms], 0) for k in STATS}
        for k in STATS:
            v = float(pts.loc[arms, k].mean())
            rows.append(dict(method=name, stat=k, value=v, ci_low=float(np.percentile(boots[k], 2.5)), ci_high=float(np.percentile(boots[k], 97.5)),
                             seeds=len(arms), seed_min=float(pts.loc[arms, k].min()), seed_max=float(pts.loc[arms, k].max())))
    return pd.DataFrame(rows)


def style():
    sns.set_theme(style='ticks', context='paper', font_scale=1.15)
    plt.rcParams.update({'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})


def grouped(ax, df, cats, methods, colours, width=0.8):
    """x = categories (stats), hue = methods; published look: grey bar edges, black bootstrap intervals with caps."""
    k = len(methods); w = width / k
    for j, m in enumerate(methods):
        for i, c in enumerate(cats):
            r = df[(df.method == m) & (df.stat == c)].iloc[0]
            x = i - width / 2 + w * (j + 0.5)
            ax.bar(x, r.value, width=w, color=colours[j], edgecolor='.5', linewidth=1.5, label=m.replace('\n', ' ') if i == 0 else None)
            ax.errorbar(x, r.value, yerr=[[max(r.value - r.ci_low, 0)], [max(r.ci_high - r.value, 0)]], fmt='none', c='black', capsize=3, capthick=1.2, lw=1.2)
    ax.set_xticks(range(len(cats)))


def save(fig, path):
    for ext in ['png', 'pdf']:
        fig.savefig(f'{path}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--recompute', action='store_true'); p.add_argument('--only', nargs='*', default=None)
    a = p.parse_args()
    _, outpath, _ = setup_env()
    base = os.path.join(outpath, 'downstream', 'dev_velmeshev'); out = os.path.join(base, 'consensus')
    out_boot = os.path.join(out, 'fig4bc_boot'); os.makedirs(out_boot, exist_ok=True)
    if a.recompute or a.only or not os.path.exists(os.path.join(out_boot, 'points.csv')):
        compute(base, out_boot, a.only)
    ## check against fig4_consensus.py (same graph and root): point estimates must match metrics.csv
    m = pd.read_csv(os.path.join(out, 'metrics.csv')); m = m[(m.n_neighbors == 15) & (m.root == 'junction')].set_index('arm')
    pts = pd.read_csv(os.path.join(out_boot, 'points.csv')).set_index('arm')
    cc = ['spearman_ordinal', 'spearman_age', 'within_celltype_ordinal', 'within_celltype_age', 'ilisi_modality', 'clisi_lineage', 'nmi_sub_cell_type', 'ari_sub_cell_type', 'nmi_Age_Range', 'ari_Age_Range']
    diff = (pts[cc] - m.loc[pts.index, cc]).abs().max()
    print('max |point - metrics.csv|:', diff.round(4).to_dict())
    main_df = summarize(out_boot, MAIN); var_df = summarize(out_boot, VARIANTS)
    pd.concat([main_df.assign(set='main'), var_df.assign(set='variants')]).to_csv(os.path.join(out, 'fig4bc_values.csv'), index=False)
    print(main_df.round(3).to_string(index=False))
    style()
    meths = [g[0] for g in MAIN]; cols = [METHOD_COL[mm] for mm in meths]
    ## 4b: one small panel per metric (as published)
    ## ARI panels dropped (user decision 2026-11-30: as the published Fig. 4b); values stay in fig4bc_values.csv
    ## lineage panel = NMI of the fixed Leiden clusters vs lineage (user decision 2026-11-30; cLISI lineage -> SI / reviewers, near 1 for every method)
    B = [('ilisi_modality', 'iLISI\nmodality'), ('nmi_Lineage', 'NMI\nlineage'), ('nmi_sub_cell_type', 'NMI\ncell type'),
         ('nmi_Age_Range', 'NMI\nage range')]
    fig, axes = plt.subplots(1, len(B), figsize=(7.2, 2.6), constrained_layout=True)
    for ax, (k, lab) in zip(axes, B):
        grouped(ax, main_df, [k], meths, cols); ax.set_xticklabels([lab]); ax.set_ylim(bottom=0)
    axes[0].set_ylabel('score')
    axes[-1].legend(title='Method', loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=True, edgecolor='black')
    save(fig, os.path.join(out, 'fig4b_final'))
    ## SI / reviewer comparison of lineage scores (not in the main figure): cLISI (published), NMI (main panel b), ARI
    L3 = [('clisi_lineage', 'cLISI\nlineage'), ('nmi_Lineage', 'NMI\nlineage'), ('ari_Lineage', 'ARI\nlineage')]
    fig, axes = plt.subplots(1, len(L3), figsize=(5.6, 2.6), constrained_layout=True)
    for ax, (k, lab) in zip(axes, L3):
        grouped(ax, main_df, [k], meths, cols); ax.set_xticklabels([lab]); ax.set_ylim(bottom=0)
    axes[0].set_ylabel('score')
    axes[-1].legend(title='Method', loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=True, edgecolor='black')
    save(fig, os.path.join(out, 'fig4b_lineage_metrics_si'))
    ## 4c main: overall correlations; no method legend (user canvas note: Fig. 4b's legend serves both panels, 2026-12-02);
    ## fig4c_final_legend keeps it
    for suffix, with_legend in [('', False), ('_legend', True)]:
        fig, ax = plt.subplots(figsize=(3.2, 2.7) if with_legend else (2.3, 2.7), constrained_layout=True)
        grouped(ax, main_df, ['spearman_ordinal', 'spearman_age'], meths, cols)
        ax.set_xticklabels(['ordinal\npseudotime', 'age range'], rotation=0, ha='center'); ax.set_ylabel('Spearman corr.')
        if with_legend:
            ax.legend(title='Method', loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=True, edgecolor='black')
        elif ax.get_legend() is not None:
            ax.get_legend().remove()
        save(fig, os.path.join(out, 'fig4c_final' + suffix))
    ## 4b + 4c side by side (canvas note fig4b-r3, 2026-12-03: 4b was enlarged by hand next to 4c with the method legend centred between
    ## them): one figure, same height for both panels, the shared legend in its own column between b and c
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(11.6, 3.0))
    gs = GridSpec(1, 7, figure=fig, width_ratios=[1, 1, 1, 1, 0.95, 0.05, 1.75], wspace=0.55, left=0.05, right=0.99, bottom=0.2, top=0.97)
    bax = [fig.add_subplot(gs[0, i]) for i in range(4)]
    for ax, (k, lab) in zip(bax, B):
        grouped(ax, main_df, [k], meths, cols); ax.set_xticklabels([lab]); ax.set_ylim(bottom=0)
    bax[0].set_ylabel('score')
    lax = fig.add_subplot(gs[0, 4]); lax.axis('off')
    lax.legend(*bax[0].get_legend_handles_labels(), title='Method', loc='center', frameon=True, edgecolor='black')
    cax_ = fig.add_subplot(gs[0, 6])
    grouped(cax_, main_df, ['spearman_ordinal', 'spearman_age'], meths, cols)
    cax_.set_xticklabels(['ordinal\npseudotime', 'age range'], rotation=0, ha='center'); cax_.set_ylabel('Spearman corr.'); cax_.set_ylim(bottom=0)
    save(fig, os.path.join(out, 'fig4bc_final'))
    ## SI: within cell type
    fig, ax = plt.subplots(figsize=(3.2, 2.7), constrained_layout=True)
    grouped(ax, main_df, ['within_celltype_ordinal', 'within_celltype_age'], meths, cols)
    ax.set_xticklabels(['ordinal\npseudotime', 'age range'], rotation=0, ha='center'); ax.set_ylabel('Spearman corr.\n(within cell type)')
    ax.legend(title='Method', loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=True, edgecolor='black')
    save(fig, os.path.join(out, 'fig4c_within_si'))
    ## SI: variants (scJoint / GLUE in Set2, ECLARE variants in shades of the ECLARE green)
    vm = [g[0] for g in VARIANTS]
    greens = ['#c7eadf', '#9ad8c4', '#66c2a5', '#3c9a7d']
    vcols = [METHOD_COL['scJoint'], METHOD_COL['GLUE']] + greens
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.8), sharey=True, constrained_layout=True)
    for ax, (cats, lab) in zip(axes, [(['spearman_ordinal', 'spearman_age'], 'overall'), (['within_celltype_ordinal', 'within_celltype_age'], 'within cell type')]):
        grouped(ax, var_df, cats, vm, vcols); ax.set_xticklabels(['ordinal\npseudotime', 'age range'], rotation=0, ha='center'); ax.set_title(lab, fontsize=10)
    axes[0].set_ylabel('Spearman corr.')
    axes[1].legend(title='Method', loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=True, edgecolor='black', fontsize=8)
    save(fig, os.path.join(out, 'fig4c_variants_si'))
    ## per-seed 4b / 4c (user request 2026-11-30: the displayed Fig. 4a/4d may be a single KL seed): ECLARE = that seed only, interval =
    ## that seed's own bootstrap; same layout as the main panels
    for s, arm in enumerate(['KL', 'KL1', 'KL2']):
        sd = summarize(out_boot, [('ECLARE', [arm])] + MAIN[1:])
        sd.assign(seed=s).to_csv(os.path.join(out, f'fig4bc_values_seed{s}.csv'), index=False)
        fig, axes = plt.subplots(1, len(B), figsize=(7.2, 2.6), constrained_layout=True)
        for ax, (k, lab) in zip(axes, B):
            grouped(ax, sd, [k], meths, cols); ax.set_xticklabels([lab]); ax.set_ylim(bottom=0)
        axes[0].set_ylabel('score')
        axes[-1].legend(title='Method', loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=True, edgecolor='black')
        save(fig, os.path.join(out, f'fig4b_seed{s}'))
        fig, ax = plt.subplots(figsize=(3.2, 2.7), constrained_layout=True)
        grouped(ax, sd, ['spearman_ordinal', 'spearman_age'], meths, cols)
        ax.set_xticklabels(['ordinal\npseudotime', 'age range'], rotation=0, ha='center'); ax.set_ylabel('Spearman corr.')
        ax.legend(title='Method', loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=True, edgecolor='black')
        save(fig, os.path.join(out, f'fig4c_seed{s}'))
    print('written', out)


if __name__ == '__main__':
    main()
