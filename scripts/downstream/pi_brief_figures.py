"""
Internal comparison figures for the PI discussion of the model choices (2026-11-23; not manuscript panels). Every figure is drawn
from stored latents / layouts; nothing is retrained.
  dropout   MDD held-out nuclei (rep 0, 5,000 RNA + 5,000 ATAC): submitted ECLARE (eclare_mdd_19154717) with dropout on (as submitted)
            and off, vs the two updated ECLARE settings (LOSO consensus OT, dropout off at inference)
  fig5      Fig. 5b-style co-embeddings (developmental / MDD imputed / MDD PAGA) of the submitted Fig. 5 model (KD-CLIP
            kd_clip_mdd_07185908: stored draw, a second dropout draw, dropout off) vs the updated training settings (median seed)
  tier3     Fig. 5e / 5g Tier 3 (joint LMM, age / PMI / pH) estimates per embedding (tier3_embeddings.py outputs)
  fig4      Fig. 4a-style layouts (published recipe, branch-point DPT root) of the submitted Fig. 4 ECLARE vs the Fig. 4 setting
            (dropout 0.3 + clean-pass MMD, seeds 0-2) vs the Fig. 2/3 setting (no dropout + MMD, seeds 0-2)
  python pi_brief_figures.py [dropout fig5 tier3 fig4] -> $OUTPATH/pi_brief/
"""
import os
import sys
import json
from glob import glob as glob_
import warnings
from types import SimpleNamespace

for v in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
    os.environ[v] = '4'
os.environ['MKL_THREADING_LAYER'] = 'GNU'; os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import anndata
import scanpy as sc
import matplotlib.pyplot as plt
from common import setup_env

_, OUTPATH, _ = setup_env()
OUT = os.path.join(OUTPATH, 'pi_brief'); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
MUTED = '#555555'


def health(Z):
    """median active units (ReLU latents) and share of nuclei sharing an identical latent vector with another nucleus"""
    Z = np.asarray(Z, np.float32)
    act = float(np.median((np.abs(Z) > 1e-6).sum(1)))
    _, inv, cnt = np.unique(np.round(Z, 5), axis=0, return_inverse=True, return_counts=True)
    return act, float((cnt[inv.ravel()] > 1).mean())


def clean_axes(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ['top', 'right', 'left', 'bottom']:
        ax.spines[s].set_visible(False)


def save(fig, name):
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=200, facecolor='white', bbox_inches='tight')
    plt.close(fig); print('written', os.path.join(OUT, name), flush=True)


## ---------------------------------------------------------------- dropout (MDD)
def fig3a_student_leaf(job='eclare_mdd_ds4los0', n=5000):
    """Fig. 3a student embedded (dropout off) on 5,000 RNA + 5,000 ATAC nuclei drawn (seed 0) from ITS OWN held-out nuclei: only ~20%
    of the Fig. 2c benchmark nuclei are held out for this package student, the rest were in its training split. Scored with the
    harness evaluator (same labels and metrics as the other columns). Cached in $OUTPATH/pi_brief/fig3a_student/."""
    import pickle
    leaf = os.path.join(OUT, 'fig3a_student')
    if os.path.exists(os.path.join(leaf, 'metrics_summary.json')):
        return leaf
    os.makedirs(leaf, exist_ok=True)
    sys.path.insert(0, os.path.join(HERE, '..', 'benchmark_zeroshot'))
    import io_utils
    from evaluate_latents import score
    from common import load_student, embed
    from mdd_data import GENES_BY_PEAKS
    _, _, datapath = setup_env()
    valid = pickle.load(open(os.path.join(OUTPATH, job, 'MDD', '0', 'valid_cell_ids.pkl'), 'rb'))
    rng = np.random.default_rng(0); data = {}; lab = {}
    for m, key in [('rna', 'valid_cell_ids_rna'), ('atac', 'valid_cell_ids_atac')]:
        a = anndata.read_h5ad(io_utils.raw_path('MDD', m), backed='r'); lab[m] = a.obs['cell_type'].astype(str); a.file.close()
        ad = anndata.read_h5ad(os.path.join(datapath, 'mdd_data', f'{m}_{GENES_BY_PEAKS}.h5ad'), backed='r')
        ids = np.array(sorted(set(map(str, valid[key])) & set(ad.obs_names) & set(lab[m].index)))
        pick = rng.choice(ids, size=min(n, len(ids)), replace=False)
        data[m] = ad[ad.obs_names.isin(pick)].to_memory(); ad.file.close()
    model, _ = load_student(f'{job}:0')
    zr, za = embed(model, data['rna'], data['atac'], dropout=False)
    rb, ab = np.asarray(data['rna'].obs_names, str), np.asarray(data['atac'].obs_names, str)
    np.savez(os.path.join(leaf, 'latents_target_eval.npz'), rna=zr.numpy(), atac=za.numpy(), barcodes=rb, atac_barcodes=ab)
    s = score(zr.numpy(), za.numpy(), lab['rna'].reindex(rb).values, lab['atac'].reindex(ab).values)
    json.dump({'target': {k: (float(v) if not isinstance(v, str) else v) for k, v in s.items()}, 'job': job,
               'nuclei': 'own held-out split, 5,000 + 5,000 (seed 0)'}, open(os.path.join(leaf, 'metrics_summary.json'), 'w'), indent=2)
    return leaf


def fig_dropout(five=False):
    sys.path.insert(0, os.path.join(HERE, '..', 'benchmark_zeroshot'))
    import io_utils
    from mdd_data import CELLTYPES
    sr = os.path.join(OUTPATH, 'student_regime')
    leaves = [
        ('Submitted ECLARE\ndropout ON at inference (as submitted)', os.path.join(OUTPATH, 'pub_eclare_nat08111004/MDD/all/0'), 'latents_target_eval.npz'),
        ('Same trained model\ndropout OFF at inference', os.path.join(OUTPATH, 'pub_eclare_nodropout_nat08111004/MDD/all/0'), 'latents_target_eval.npz'),
        ('No dropout + MMD, LOSO consensus\n(Fig. 2c benchmark model), dropout off', os.path.join(sr, 'eclare_p0+mmd10+mid+otfused+fraw+wloso/MDD/all/0'), 'latents_target_eval.npz'),
        ('Dropout + clean-pass MMD, LOSO consensus\n(Fig. 4 setting), dropout off', os.path.join(sr, 'eclare_clean+mmd10+mid+otfused+fraw+wloso/MDD/all/0'), 'latents_target_eval.npz'),
    ]
    if five:  # also the package Fig. 3a student (own held-out nuclei; trained on most of the benchmark eval nuclei)
        leaves.insert(2, ('No dropout + MMD, LOSO consensus\n(package Fig. 3a student, own held-out nuclei), dropout off', fig3a_student_leaf(), 'latents_target_eval.npz'))
    J = len(leaves)
    lab = {}
    for m in ['rna', 'atac']:
        a = anndata.read_h5ad(io_utils.raw_path('MDD', m), backed='r'); lab[m] = a.obs['cell_type'].astype(str); a.file.close()
    pal = dict(zip(CELLTYPES, plt.get_cmap('Dark2').colors[:7]))
    MOD = {'RNA': '#ff7f0e', 'ATAC': '#1f77b4'}
    fig, axes = plt.subplots(2, J, figsize=(3.3 * J, 6.4))
    rows = []
    ref_bc = None
    for j, (title, leaf, fn) in enumerate(leaves):
        z = np.load(os.path.join(leaf, fn), allow_pickle=True)
        rb, ab = z['barcodes'].astype(str), z['atac_barcodes'].astype(str)
        if ref_bc is None:
            ref_bc = (set(rb), set(ab))
        assert ('fig3a_student' in leaf) or (set(rb) == ref_bc[0] and set(ab) == ref_bc[1]), leaf
        X = np.vstack([z['rna'], z['atac']]).astype(np.float32)
        mod = np.array(['RNA'] * len(rb) + ['ATAC'] * len(ab))
        ct = np.concatenate([lab['rna'].reindex(rb).values, lab['atac'].reindex(ab).values]).astype(str)
        ad = anndata.AnnData(X=X); sc.pp.neighbors(ad, n_neighbors=15, use_rep='X', random_state=0); sc.tl.umap(ad, random_state=0)
        Y = ad.obsm['X_umap']; order = np.random.default_rng(0).permutation(len(X))
        ms = json.load(open(os.path.join(leaf, 'metrics_summary.json')))['target']
        act, dup = health(X)
        rows.append(dict(embedding=title.replace('\n', ' '), ilisi=ms['ilisis'], nmi=ms['nmi'], ari=ms['ari'], active_units=act, shared_points=dup))
        axes[0, j].scatter(Y[order, 0], Y[order, 1], s=0.5, c=[MOD[m] for m in mod[order]], lw=0, rasterized=True)
        axes[1, j].scatter(Y[order, 0], Y[order, 1], s=0.5, c=[pal.get(c, '#999999') for c in ct[order]], lw=0, rasterized=True)
        axes[0, j].set_title(title, fontsize=8.5, loc='left')
        axes[1, j].text(0.0, -0.06, f'iLISI {ms["ilisis"]:.2f} · NMI {ms["nmi"]:.2f} · ARI {ms["ari"]:.2f}\n'
                        f'{dup:.0%} of nuclei on shared points · {act:.0f} active units',
                        transform=axes[1, j].transAxes, va='top', fontsize=7.5, color=MUTED)
        for ax in axes[:, j]:
            clean_axes(ax)
    axes[0, J - 1].legend(handles=[plt.Line2D([], [], marker='o', ls='', color=c, markersize=4, label=m) for m, c in MOD.items()],
                      frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5), title='modality', fontsize=7.5, title_fontsize=7.5)
    axes[1, J - 1].legend(handles=[plt.Line2D([], [], marker='o', ls='', color=c, markersize=4, label=k) for k, c in pal.items()],
                      frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5), title='cell type', fontsize=7.5, title_fontsize=7.5)
    fig.tight_layout(h_pad=2.2)
    name = 'pi_dropout_mdd' + ('_5col' if five else '')
    save(fig, name)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f'{name}.csv'), index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


## ---------------------------------------------------------------- Fig. 5 embeddings
FIG5_ARMS = [
    ('PUB', 'Submitted Fig. 5b\n(one dropout draw, stored)'),
    ('P_on', 'Same model,\nsecond dropout draw'),
    ('P_mc', 'Same model, mean of 16\ndropout draws (MC dropout)'),
    ('P_off', 'Same model,\ndropout off'),
    ('N0', 'No dropout + MMD\n(Figs 2-3 setting), dropout off'),
    ('dmp3c0', 'Dropout + clean-pass MMD\n(Fig. 4 setting), dropout off'),
]


def fig_fig5():
    from fig5_candidates import panel, DEV, COL, ARMS_DIR
    from dev_mdd import load_reference
    ref = load_reference()
    R = SimpleNamespace(lab=ref.obs.ClustersMapped.astype(str).values)
    tgt = (ref.obs.source_or_target == 'target').values
    cand = pd.read_csv(os.path.join(OUTPATH, 'downstream', 'dev_mdd', 'collapse', 'candidates.csv')).set_index('arm')
    fig, axes = plt.subplots(3, len(FIG5_ARMS), figsize=(3.0 * len(FIG5_ARMS), 8.4))
    rows = []
    for j, (arm, title) in enumerate(FIG5_ARMS):
        Ua = np.load(os.path.join(ARMS_DIR, f'{arm}_umap.npy'))
        lab = pd.read_csv(os.path.join(ARMS_DIR, f'{arm}_labels.csv.gz'), dtype=str)
        imp = lab.imputed.where(lab.imputed.notna(), None).values.astype(object)
        zp = np.load(os.path.join(ARMS_DIR, f'{arm}_paga.npz'))
        panel(axes[:, j], Ua, lab.leiden.values.astype(str), imp, R, tgt, (list(zp['keys'].astype(str)), zp['conn']))
        axes[0, j].set_title(title, fontsize=8.5, loc='left')
        axes[1, j].set_title('', loc='left'); axes[2, j].set_title('', loc='left')
        if j == 0:
            for ax, t in zip(axes[:, 0], ['developmental nuclei (PFC_Zhu)', 'MDD nuclei (imputed label)', 'MDD PAGA graph']):
                ax.set_ylabel(t, fontsize=8)
        c = cand.loc[arm]
        rows.append(dict(arm=arm, embedding=title.replace('\n', ' '), layout_rho=c.layout_rho, knn30_shared_with_submitted=c.knn30_jaccard,
                         leiden_ari_vs_submitted=c.leiden_ari, shared_points=c.frac_dup, n_pcs_66pct=c.n_pcs, median_active=c.med_active,
                         modality_mixing=c.mix_modality, pseudotime_smoothness=c.pt_smooth_mdd, mdd_to_postnatal_EN=c.imputed_postnatal_EN))
        axes[2, j].text(0.0, -0.05, f'layout ρ vs submitted {c.layout_rho:.2f}\n30-NN Jaccard vs submitted {c.knn30_jaccard:.3f}\n'
                        f'{c.frac_dup:.0%} on shared points · {int(c.n_pcs)} PCs\npseudotime smoothness {c.pt_smooth_mdd:.2f}',
                        transform=axes[2, j].transAxes, va='top', fontsize=7.5, color=MUTED)
    axes[0, -1].legend(handles=[plt.Line2D([], [], marker='o', ls='', color=COL[d], markersize=4, label=d) for d in DEV],
                       frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5), title='developmental label', fontsize=7.5, title_fontsize=7.5)
    fig.tight_layout(h_pad=1.5)
    save(fig, 'pi_fig5_embeddings')
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'pi_fig5_embeddings.csv'), index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


## ---------------------------------------------------------------- Fig. 5 Tier 3 across embeddings
GROUPS = [('submitted model', ['PUB', 'P_on', 'P_off', 'P_mc']), ('Figs 2-3 setting', ['N0', 'N1', 'N2']),
          ('Fig. 4 setting', ['dmp3c0', 'dmp3c1', 'dmp3c2'])]
LABELS = {'PUB': 'stored draw (re-clustered)', 'P_on': 'second dropout draw', 'P_off': 'dropout off', 'P_mc': 'mean of 16 dropout draws',
          'N0': 'seed 0', 'N1': 'seed 1', 'N2': 'seed 2', 'dmp3c0': 'seed 0', 'dmp3c1': 'seed 1', 'dmp3c2': 'seed 2'}


def fig_tier3():
    d = os.path.join(OUTPATH, 'downstream', 'dev_mdd', 'tier3_embeddings')
    t = pd.concat([pd.read_csv(os.path.join(d, 'tier3_all_25arms.csv')), pd.read_csv(os.path.join(d, 'tier3_pi_arms.csv'))]).drop_duplicates(['arm', 'outcome', 'model', 'sex'])
    f = t[(t.sex == 'female')]
    sel = {'fig5e_pseudotime': f[(f.outcome == 'fig5e_pseudotime') & (f.model == 'joint LMM + age + PMI + pH')].set_index('arm'),
           'fig5g_egr1': f[(f.outcome == 'fig5g_egr1') & (f.model == 'RNA-only LMM + age + PMI + pH')].set_index('arm')}
    named = [a for _, arms in GROUPS for a in arms]
    others = sorted(set(sel['fig5e_pseudotime'].index) - set(named))
    order = [(g, a) for g, arms in GROUPS for a in arms if a in sel['fig5e_pseudotime'].index] + [('other settings', a) for a in others]
    ## published Tier 3 on the published clusters (EDIT_GUIDE K1): 5e +2.7 [-0.6, 5.9], p 0.11; 5g RNA -0.26 [-0.52, 0.01], p 0.06
    PUBREF = {'fig5e_pseudotime': (2.69, -0.6, 5.9, 0.11), 'fig5g_egr1': (-0.26, -0.52, 0.01, 0.06)}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.24 * len(order) + 1.6), sharey=True)
    y = np.arange(len(order))[::-1]
    gcol = {'submitted model': '#7a5195', 'Figs 2-3 setting': '#1f77b4', 'Fig. 4 setting': '#2ca02c', 'other settings': '#9a9a9a'}
    for ax, (key, xl) in zip(axes, [('fig5e_pseudotime', 'Fig. 5e: female case - control, ordinal pseudotime'),
                                    ('fig5g_egr1', 'Fig. 5g: female case - control, EGR1 score (RNA, SD)')]):
        s = sel[key]
        e, lo, hi, p = PUBREF[key]
        ax.axvspan(lo, hi, color='#f1e6d0', zorder=0); ax.axvline(e, color='#b08840', lw=1, zorder=1)
        ax.axvline(0, color='#333333', lw=0.6)
        for yi, (g, a) in zip(y, order):
            r = s.loc[a]
            ax.plot([r.ci_low, r.ci_high], [yi, yi], color=gcol[g], lw=1.2)
            ax.scatter(r.effect, yi, s=22, color=gcol[g], edgecolors='white', linewidths=0.6, zorder=3)
            ax.text(1.01, yi, f'p {r.p:.3f}', transform=ax.get_yaxis_transform(), va='center', fontsize=7, color=MUTED)
        ax.set_xlabel(xl, fontsize=8)
        ax.text(0.0, 1.01, f'band: submitted clusters, Tier 3 {e:+.2f} [{lo}, {hi}], p {p}', transform=ax.transAxes, fontsize=7, color=MUTED)
    axes[0].set_yticks(y); axes[0].set_yticklabels([f'{g}: {LABELS.get(a, a)}' for g, a in order], fontsize=7)
    for tl, (g, _) in zip(axes[0].get_yticklabels(), order):
        tl.set_color(gcol[g])
    fig.tight_layout(w_pad=4)
    save(fig, 'pi_fig5_tier3')
    out = pd.DataFrame([dict(group=g, arm=a, **{f'{k}_{c}': sel[k].loc[a, c] for k in sel for c in ['effect', 'ci_low', 'ci_high', 'p']}) for g, a in order])
    out.to_csv(os.path.join(OUT, 'pi_fig5_tier3.csv'), index=False)
    print(out.round(3).to_string(index=False))


## ---------------------------------------------------------------- Fig. 4 layouts
FIG4_ARMS = [('P', 'Submitted ECLARE\n(stored layout)'), ('KL', 'Fig. 4 setting, seed 0\n(dropout + clean-pass MMD)'),
             ('KL1', 'Fig. 4 setting, seed 1'), ('KL2', 'Fig. 4 setting, seed 2'),
             ('L0', 'Figs 2-3 setting, seed 0\n(no dropout + MMD)'), ('L1', 'Figs 2-3 setting, seed 1'), ('L2', 'Figs 2-3 setting, seed 2')]
RECIPE = 'pca50_k15_faw_r1_s0'


def fig_fig4():
    import fig4a_resemblance as fr
    from fig4_sensitivity import trajectory_variant
    from dev_velmeshev import published_nuclei
    base, rout = fr.paths()
    ref = published_nuclei()
    pub = np.asarray(ref.obsm['X_draw_graph_fa'])
    met = pd.read_csv(os.path.join(base, 'consensus', 'metrics.csv'))
    met = met[(met.n_neighbors == 15) & (met.root == 'junction')].set_index('arm')
    ages = list(ref.obs['Age_Range'].cat.categories); acol = dict(zip(ages, ref.uns['Age_Range_colors']))
    LIN = {'ExNeu': '#800080', 'IN': '#ffa500'}
    fig, axes = plt.subplots(3, len(FIG4_ARMS), figsize=(2.55 * len(FIG4_ARMS), 7.6))
    rows = []
    for j, (arm, title) in enumerate(FIG4_ARMS):
        if arm == 'P':
            X, Y = np.asarray(ref.X, np.float32), pub
        else:
            f = os.path.join(rout, 'cache', f'{arm}__{RECIPE}.npy')
            if not os.path.exists(f):
                print('layout', arm, flush=True); fr.task((arm, RECIPE))
            X = np.load(os.path.join(base, f'{arm}_latents.npy')).astype(np.float32); Y = fr.align_to(pub, np.load(f))
        ad = trajectory_variant(X, ref.obs, 15, 'junction'); dpt = ad.obs['dpt_pseudotime'].values; root = int(ad.uns['iroot'])
        act, dup = health(X)
        m = met.loc[arm]
        rows.append(dict(arm=arm, embedding=title.replace('\n', ' '), dpt_vs_ordinal=m.spearman_ordinal, dpt_vs_age=m.spearman_age,
                         within_celltype=m.within_celltype_ordinal, ilisi=m.ilisi_modality, nmi_celltype=m.nmi_sub_cell_type,
                         median_active=act, shared_points=dup))
        o = np.random.default_rng(0).permutation(len(Y))
        a = ref.obs['Age_Range'].astype(str).values; l = ref.obs['Lineage'].astype(str).values
        axes[0, j].scatter(Y[o, 0], Y[o, 1], s=1.2, c=[acol[v] for v in a[o]], lw=0, rasterized=True)
        axes[1, j].scatter(Y[o, 0], Y[o, 1], s=1.2, c=[LIN.get(v, '#bbbbbb') for v in l[o]], lw=0, rasterized=True)
        axes[2, j].scatter(Y[o, 0], Y[o, 1], s=1.2, c=dpt[o], cmap='Spectral_r', vmin=0, vmax=1, lw=0, rasterized=True)
        for ax in axes[[0, 2], j]:
            ax.scatter(*Y[root], s=90, marker='*', c='black', edgecolors='white', linewidths=0.8, zorder=5)
        axes[0, j].set_title(title, fontsize=8, loc='left')
        axes[2, j].text(0.0, -0.05, f'DPT-ordinal ρ {m.spearman_ordinal:.2f} (within type {m.within_celltype_ordinal:.2f})\n'
                        f'iLISI {m.ilisi_modality:.2f} · {act:.0f} active units\n{dup:.1%} on shared points',
                        transform=axes[2, j].transAxes, va='top', fontsize=7, color=MUTED)
        for ax in axes[:, j]:
            clean_axes(ax)
    axes[0, 0].text(-0.08, 0.5, 'age range', transform=axes[0, 0].transAxes, rotation=90, va='center', ha='right', fontsize=8)
    axes[1, 0].text(-0.08, 0.5, 'lineage', transform=axes[1, 0].transAxes, rotation=90, va='center', ha='right', fontsize=8)
    axes[2, 0].text(-0.08, 0.5, 'DPT (branch-point root)', transform=axes[2, 0].transAxes, rotation=90, va='center', ha='right', fontsize=8)
    axes[0, -1].legend(handles=[plt.Line2D([], [], marker='o', ls='', color=acol[v], markersize=4, label=v) for v in ages],
                       frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=7, title='age range', title_fontsize=7)
    axes[1, -1].legend(handles=[plt.Line2D([], [], marker='o', ls='', color=c, markersize=4, label=k) for k, c in LIN.items()],
                       frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=7, title='lineage', title_fontsize=7)
    fig.tight_layout(h_pad=2.6)
    save(fig, 'pi_fig4_layouts')
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'pi_fig4_layouts.csv'), index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


## ---------------------------------------------------------------- paired target (DLPFC_Ma -> DLPFC_Anderson)
PT, PS = 'DLPFC_Anderson', 'DLPFC_Ma'
BROAD = ['Excitatory', 'Inhibitory', 'Astrocytes', 'Oligodendrocytes', 'OPCs', 'Microglia', 'Endothelial', 'Pericytes / vascular']
BROAD_COL = dict(zip(BROAD, list(plt.get_cmap('Dark2').colors[:7]) + ['#999999']))


def broad(lbl):
    l = str(lbl)
    if l in ('Excitatory',) or l.startswith('L') and not l.startswith('LAMP5'):
        return 'Excitatory'
    if l in ('Inhibitory', 'VIP', 'SST', 'PVALB', 'ADARB2', 'LAMP5_RELN', 'LAMP5_LHX6', 'PVALB_CHC', 'SST_NPY', 'TH'):
        return 'Inhibitory'
    return {'Astrocytes': 'Astrocytes', 'Astro': 'Astrocytes', 'Oligodendrocytes': 'Oligodendrocytes', 'Oligo': 'Oligodendrocytes',
            'OPCs': 'OPCs', 'OPC': 'OPCs', 'Microglia': 'Microglia', 'Micro': 'Microglia', 'immune': 'Microglia',
            'Endothelial': 'Endothelial', 'Endo': 'Endothelial'}.get(l, 'Pericytes / vascular')


def clip_source_dropout_leaf():
    """CLIP teacher (DLPFC_Ma -> DLPFC_Anderson, rep 0) re-embedding of the SOURCE held-out nuclei with dropout active (p = 0.3; seeded as
    clip_dropout_rescore.py, which already provides the dropout-on target embedding in clip_dropout_nat08111004). Scored with the
    harness evaluator (paired). Cached in $OUTPATH/pi_brief/clip_source_dropout/."""
    leaf = os.path.join(OUT, 'clip_source_dropout')
    if os.path.exists(os.path.join(leaf, 'metrics_summary.json')):
        return leaf
    os.makedirs(leaf, exist_ok=True)
    sys.path.insert(0, os.path.join(HERE, '..', 'benchmark_zeroshot'))
    sys.path.insert(0, os.path.join(HERE, '..', 'benchmark_zeroshot', 'clip'))
    import torch
    from io_utils import load_pair, REPLICATE_SEEDS
    from clip_prep import EclarePrep
    from evaluate_latents import score
    from eclare.models import CLIP
    import io_utils
    ck = torch.load(os.path.join(OUTPATH, 'clip_teacher_nat08111004', PT, PS, '0', 'teacher.pt'), map_location='cpu', weights_only=False)
    prep = EclarePrep.from_state(ck['prep'])
    model = CLIP(n_peaks=int(prep.peak_keep.sum()), n_genes=int(prep.hvg.sum()), **ck['params']); model.load_state_dict(ck['state_dict'])
    ev = load_pair(PS, PT, 0, parts=('source_heldout',))['source_heldout']
    model.eval()
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.train()
    seed = REPLICATE_SEEDS[0]; lat = []
    with torch.no_grad():
        for k, X in enumerate([prep.rna(ev['rna'].X), prep.atac(ev['atac'].X)]):
            torch.manual_seed(seed + 17 * k)
            lat.append(torch.cat([model(torch.from_numpy(X[i:i + 4096].toarray()).float(), modality=k)[0] for i in range(0, X.shape[0], 4096)]).numpy())
    bc = np.asarray(ev['rna'].obs_names, str)
    ## the stored eval-mode source latents use the same nuclei: check order
    ref = np.load(os.path.join(OUTPATH, 'clip_teacher_nat08111004', PT, PS, '0', 'latents_source_heldout.npz'), allow_pickle=True)['barcodes'].astype(str)
    assert np.array_equal(bc, ref), 'source held-out nuclei differ from the stored teacher latents'
    np.savez(os.path.join(leaf, 'latents_source_heldout.npz'), rna=lat[0], atac=lat[1], barcodes=bc)
    a = anndata.read_h5ad(io_utils.raw_path(PS, 'rna'), backed='r'); lab = a.obs['cell_type'].astype(str); a.file.close()
    s = score(lat[0], lat[1], lab.reindex(bc).values)
    json.dump({'source': {k: (float(v) if not isinstance(v, str) else v) for k, v in s.items()}}, open(os.path.join(leaf, 'metrics_summary.json'), 'w'), indent=2)
    return leaf


def paired_columns(method):
    sr = os.path.join(OUTPATH, 'student_regime')
    T = f'{PT}/all/0' if method == 'eclare' else f'{PT}/{PS}/0'
    if method == 'clip':
        leaf = os.path.join(OUTPATH, 'clip_teacher_nat08111004', PT, PS, '0')
        return [(f'CLIP teacher ({PS}), source nuclei ({PS})\ndropout ON at inference', clip_source_dropout_leaf(), 'latents_source_heldout.npz', 'source', PS),
                (f'Same teacher, source nuclei ({PS})\ndropout OFF at inference (as used)', leaf, 'latents_source_heldout.npz', 'source', PS),
                (f'Same teacher, target nuclei ({PT})\ndropout ON at inference', os.path.join(OUTPATH, 'clip_dropout_nat08111004', PT, PS, '0'), 'latents_target_eval.npz', 'target', PT),
                (f'Same teacher, target nuclei ({PT})\ndropout OFF at inference (as used)', leaf, 'latents_target_eval.npz', 'target', PT)]
    if method == 'eclare':
        sub, p0, p2 = 'eclare_otsoft', 'eclare_p0+mmd10+mid+otfused+fraw+wloso', 'eclare_clean+mmd10+mid+otfused+fraw+wloso'
        name, extra = 'ECLARE', ' (teachers DLPFC_Ma,\nMidbrain_Adams, PFC_Zhu)'
    else:
        sub, p0, p2 = 'kdclip_base', 'kdclip_p0+mmd10+mid', 'kdclip_clean+mmd10+mid'
        name, extra = 'KD-CLIP', f' (teacher {PS})'
    return [(f'{name}, submitted settings{extra}\ndropout ON at inference', os.path.join(sr, sub + '__drop', T), 'latents_target_eval.npz', 'target', PT),
            (f'Same trained model\ndropout OFF at inference', os.path.join(sr, sub, T), 'latents_target_eval.npz', 'target', PT),
            (f'No dropout + MMD' + (', LOSO consensus' if method == 'eclare' else '') + '\n(Figs 2-3 setting), dropout off', os.path.join(sr, p0, T), 'latents_target_eval.npz', 'target', PT),
            (f'Dropout + clean-pass MMD' + (', LOSO consensus' if method == 'eclare' else '') + '\n(Fig. 4 setting), dropout off', os.path.join(sr, p2, T), 'latents_target_eval.npz', 'target', PT)]


def fig_paired(method):
    sys.path.insert(0, os.path.join(HERE, '..', 'benchmark_zeroshot'))
    import io_utils
    lab = {}
    for d in (PT, PS):
        a = anndata.read_h5ad(io_utils.raw_path(d, 'rna'), backed='r'); lab[d] = a.obs['cell_type'].astype(str); a.file.close()
    cols = paired_columns(method)
    MOD = {'RNA': '#ff7f0e', 'ATAC': '#1f77b4'}
    fig, axes = plt.subplots(2, len(cols), figsize=(3.3 * len(cols), 6.4), squeeze=False)
    rows = []
    for j, (title, leaf, fn, part, ds) in enumerate(cols):
        z = np.load(os.path.join(leaf, fn), allow_pickle=True)
        bc = z['barcodes'].astype(str)
        X = np.vstack([z['rna'], z['atac']]).astype(np.float32)
        mod = np.array(['RNA'] * len(bc) + ['ATAC'] * len(bc))
        ct = np.array([broad(c) for c in np.concatenate([lab[ds].reindex(bc).values] * 2)])
        ad = anndata.AnnData(X=X); sc.pp.neighbors(ad, n_neighbors=15, use_rep='X', random_state=0); sc.tl.umap(ad, random_state=0)
        Y = ad.obsm['X_umap']; order = np.random.default_rng(0).permutation(len(X))
        ms = json.load(open(os.path.join(leaf, 'metrics_summary.json')))[part]
        act, dup = health(X)
        rows.append(dict(method=method, embedding=title.replace('\n', ' '), nuclei=f'{ds} ({part})', foscttm_1m=1 - ms['foscttm_score'],
                         ilisi=ms['ilisis'], nmi=ms['nmi'], ari=ms['ari'], active_units=act, shared_points=dup))
        axes[0, j].scatter(Y[order, 0], Y[order, 1], s=0.5, c=[MOD[m] for m in mod[order]], lw=0, rasterized=True)
        axes[1, j].scatter(Y[order, 0], Y[order, 1], s=0.5, c=[BROAD_COL[c] for c in ct[order]], lw=0, rasterized=True)
        axes[0, j].set_title(title, fontsize=8.5, loc='left')
        axes[1, j].text(0.0, -0.06, f'1-FOSCTTM {1 - ms["foscttm_score"]:.2f} · iLISI {ms["ilisis"]:.2f} · NMI {ms["nmi"]:.2f} · ARI {ms["ari"]:.2f}\n'
                        f'{dup:.0%} of nuclei on shared points · {act:.0f} active units',
                        transform=axes[1, j].transAxes, va='top', fontsize=7.5, color=MUTED)
        for ax in axes[:, j]:
            clean_axes(ax)
    axes[0, -1].legend(handles=[plt.Line2D([], [], marker='o', ls='', color=c, markersize=4, label=m) for m, c in MOD.items()],
                       frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5), title='modality', fontsize=7.5, title_fontsize=7.5)
    present = [k for k in BROAD if k in set(ct)] if method != 'clip' else BROAD
    axes[1, -1].legend(handles=[plt.Line2D([], [], marker='o', ls='', color=BROAD_COL[k], markersize=4, label=k) for k in present],
                       frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5), title='cell type', fontsize=7.5, title_fontsize=7.5)
    fig.tight_layout(h_pad=2.2)
    save(fig, f'pi_paired_{method}')
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f'pi_paired_{method}.csv'), index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


## ---------------------------------------------------------------- broken teacher (one of 3 teachers trained on shuffled pairs)
DEG_RULES = [('p0+mmd10+mid', 'argmax OT\n(package\ndefault)', '#9a9a9a'), ('p0+mmd10+mid+otfused+fraw', 'plain\nconsensus OT', '#d08c3c'),
             ('p0+mmd10+mid+otfused+fraw+wloso', 'LOSO\nconsensus OT', '#2f4b6e')]


def fig_broken():
    sr = os.path.join(OUTPATH, 'student_regime')
    keys = [('pair', '1-FOSCTTM'), ('ilisis', 'iLISI'), ('nmi', 'NMI'), ('ari', 'ARI')]
    rows = []
    for cfg, lab, _ in DEG_RULES:
        for f in sorted(glob_(os.path.join(sr, f'eclaredeg_{cfg}', '*', 'deg_*', '0', 'metrics_summary.json'))):
            T = f.split(os.sep)[-4]; S = f.split(os.sep)[-3][4:]
            b = json.load(open(f))['target']; c = json.load(open(os.path.join(sr, f'eclare_{cfg}', T, 'all', '0', 'metrics_summary.json')))['target']
            for d in (b, c):
                d['pair'] = 1 - d['foscttm_score']
            rows.append(dict(rule=lab.replace('\n', ' '), target=T, broken_teacher=S, **{f'clean_{k}': c[k] for k, _ in keys},
                             **{f'broken_{k}': b[k] for k, _ in keys}, **{f'd_{k}': b[k] - c[k] for k, _ in keys}))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, 'pi_broken_teacher.csv'), index=False)
    for rules, tag in [(DEG_RULES, ''), (DEG_RULES[1:], '_noargmax')]:
        _broken_delta(df, keys, rules, tag)
    print(df.groupby('rule')[[f'd_{k}' for k, _ in keys]].mean().round(3).to_string())


def _broken_delta(df, keys, rules, tag):
    TM = {'DLPFC_Anderson': 'o', 'Midbrain_Adams': 's', 'DLPFC_Ma': '^', 'PFC_Zhu': 'D'}
    fig, axes = plt.subplots(1, 4, figsize=(3.0 * len(rules) + 3.6, 3.6))
    rng = np.random.default_rng(0)
    for ax, (k, name) in zip(axes, keys):
        for i, (cfg, lab, col) in enumerate(rules):
            d = df[df.rule == lab.replace('\n', ' ')]
            for T, m in TM.items():
                v = d[d.target == T][f'd_{k}'].values
                ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, marker=m, s=22, color=col, alpha=0.75, edgecolors='white', linewidths=0.4, zorder=3)
            mu = d[f'd_{k}'].mean()
            ax.plot([i - 0.28, i + 0.28], [mu, mu], color='#222222', lw=2, zorder=4)
            ax.text(i, ax.get_ylim()[1] if False else mu, f' {mu:+.3f}', fontsize=7, va='bottom', ha='left', color='#222222')
        ax.axhline(0, color='#333333', lw=0.6)
        ax.set_xticks(range(len(rules))); ax.set_xticklabels([l for _, l, _ in rules], fontsize=7.5)
        ax.set_title(f'{name}: broken − clean', fontsize=9, loc='left'); ax.grid(axis='y', color='#ececec', lw=0.5); ax.set_axisbelow(True)
    axes[-1].legend(handles=[plt.Line2D([], [], marker=m, ls='', color='#666666', markersize=5, label=T) for T, m in TM.items()]
                    + [plt.Line2D([], [], color='#222222', lw=2, label='mean of 12')],
                    frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5), title='target', fontsize=7.5, title_fontsize=7.5)
    fig.tight_layout()
    save(fig, 'pi_broken_teacher' + tag)


def fig_broken_abs(with_argmax=False):
    """absolute metrics, clean 3-teacher student vs the same rule with one teacher trained on shuffled pairs (boxplots + points)"""
    df = pd.read_csv(os.path.join(OUT, 'pi_broken_teacher.csv'))
    rules = DEG_RULES if with_argmax else DEG_RULES[1:]
    keys = [('pair', '1-FOSCTTM'), ('ilisis', 'iLISI'), ('nmi', 'NMI'), ('ari', 'ARI')]
    TM = {'DLPFC_Anderson': 'o', 'Midbrain_Adams': 's', 'DLPFC_Ma': '^', 'PFC_Zhu': 'D'}
    fig, axes = plt.subplots(1, 4, figsize=(3.0 * len(rules) + 3.6 + 0.9 * len(rules) * 4 / 3, 3.7))
    rng = np.random.default_rng(0)
    for ax, (k, name) in zip(axes, keys):
        for i, (cfg, lab, col) in enumerate(rules):
            d = df[df.rule == lab.replace('\n', ' ')]
            clean = d.drop_duplicates('target')
            for off, sub, vals, fill in [(-0.2, clean, clean[f'clean_{k}'].values, '#ffffff'), (0.2, d, d[f'broken_{k}'].values, col)]:
                x = i + off
                bp = ax.boxplot(vals, positions=[x], widths=0.32, patch_artist=True, showfliers=False,
                                medianprops=dict(color='#222222', lw=1.6), whiskerprops=dict(color='#666666', lw=0.8),
                                capprops=dict(color='#666666', lw=0.8), boxprops=dict(edgecolor=col, lw=1.2))
                bp['boxes'][0].set_facecolor(fill); bp['boxes'][0].set_alpha(0.35 if fill != '#ffffff' else 1)
                for T, m in TM.items():
                    v = sub[sub.target == T][f'{"clean" if off < 0 else "broken"}_{k}'].values
                    ax.scatter(x + rng.uniform(-0.08, 0.08, len(v)), v, marker=m, s=18, color=col, edgecolors='white', linewidths=0.4, zorder=3)
                ax.text(x, np.max(vals), f'{np.mean(vals):.3f}', fontsize=6.5, ha='center', va='bottom', color='#333333')
        ax.set_xticks(range(len(rules))); ax.set_xticklabels([l for _, l, _ in rules], fontsize=7.5)
        ax.set_title(name, fontsize=9, loc='left'); ax.grid(axis='y', color='#ececec', lw=0.5); ax.set_axisbelow(True)
    h = [plt.Rectangle((0, 0), 1, 1, facecolor='#ffffff', edgecolor='#555555', label='clean: 3 healthy teachers (4 targets)'),
         plt.Rectangle((0, 0), 1, 1, facecolor='#bbbbbb', edgecolor='#555555', label='one teacher trained on\nshuffled pairs (4 targets × 3)')]
    h += [plt.Line2D([], [], marker=m, ls='', color='#666666', markersize=5, label=T) for T, m in TM.items()]
    axes[-1].legend(handles=h, frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=7.5)
    fig.tight_layout()
    save(fig, 'pi_broken_teacher_abs' + ('_argmax' if with_argmax else ''))


## ---------------------------------------------------------------- LOSO teacher weights
SRC_COL = {'DLPFC_Anderson': '#1b9e77', 'Midbrain_Adams': '#d95f02', 'DLPFC_Ma': '#7570b3', 'PFC_Zhu': '#e7298a', 'PFC_V1_Wang': '#888888'}
WTARGETS = ['DLPFC_Anderson', 'Midbrain_Adams', 'DLPFC_Ma', 'PFC_Zhu', 'MDD']


def fig_loso_weights():
    sr = os.path.join(OUTPATH, 'student_regime'); cons = os.path.join(OUTPATH, 'downstream', 'consensus')
    rows = []
    for T in WTARGETS:
        for r in range(3):
            f = os.path.join(sr, 'ensemble_diag', f'weights_{T}_{r}.json')
            if os.path.exists(f):
                for t, w in json.load(open(f))['loso'].items():
                    rows.append(dict(kind='harness', target=T, rep=r, broken='', teacher=t, weight=w))
        for f in sorted(glob_(os.path.join(sr, 'ensemble_diag_shuf', f'weights_{T}_0_deg_*.json'))):
            S = f.split('_deg_')[-1][:-5]
            for t, w in json.load(open(f))['loso'].items():
                rows.append(dict(kind='broken', target=T, rep=0, broken=S, teacher=t, weight=w))
    for lab, fn in [('Fig. 3 student (MDD, package)', 'loso_weights_MDD4_clip_mdd_15093733.json'),
                    ('Fig. 4 student (Velmeshev, package)', 'loso_weights_Cortex_Velmeshev_clip_cortex_velmeshev_25165730.json')]:
        for t, w in json.load(open(os.path.join(cons, fn))).items():
            if not t.startswith('_'):
                rows.append(dict(kind='package', target=lab, rep=0, broken='', teacher=t, weight=w))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, 'pi_loso_weights.csv'), index=False)

    fig = plt.figure(figsize=(13.5, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 0.55, 1.1], wspace=0.35)
    ## a: harness, healthy teachers, stacked bars per target x replicate
    ax = fig.add_subplot(gs[0]); h = df[df.kind == 'harness']
    labels, y = [], 0
    for T in WTARGETS:
        for r in range(3):
            d = h[(h.target == T) & (h.rep == r)]
            if not len(d):
                continue
            left = 0
            for t in [x for x in SRC_COL if x in set(d.teacher)]:
                w = float(d[d.teacher == t].weight.iloc[0])
                ax.barh(y, w, left=left, color=SRC_COL[t], edgecolor='white', linewidth=1)
                if w > 0.08:
                    ax.text(left + w / 2, y, f'{w:.2f}', ha='center', va='center', fontsize=6.5, color='white')
                left += w
            labels.append(f'{T}, rep {r}'); y += 1
        y += 0.5
    ax.set_yticks([i + 0.5 * (i // 3) for i in range(len(labels))]); ax.set_yticklabels(labels, fontsize=7); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.set_xlabel('LOSO weight (stacked; sums to 1)')
    ax.set_title('a  Benchmark students (harness teachers)', fontsize=9, loc='left')
    ## b: package students of Figs 3 and 4
    ax = fig.add_subplot(gs[1]); pk = df[df.kind == 'package']
    for i, T in enumerate(pk.target.unique()):
        d = pk[pk.target == T]; left = 0
        for t in [x for x in SRC_COL if x in set(d.teacher)]:
            w = float(d[d.teacher == t].weight.iloc[0])
            ax.barh(i, w, left=left, color=SRC_COL[t], edgecolor='white', linewidth=1)
            ax.text(left + w / 2, i, f'{w:.2f}', ha='center', va='center', fontsize=6.5, color='white'); left += w
    ax.set_yticks(range(pk.target.nunique())); ax.set_yticklabels([t.replace(' (', '\n(') for t in pk.target.unique()], fontsize=7)
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel('LOSO weight')
    ax.set_title('b  Package students', fontsize=9, loc='left')
    ## c: one teacher trained on shuffled pairs: its weight vs the healthy teachers, against uniform
    ax = fig.add_subplot(gs[2]); b = df[df.kind == 'broken']
    rng = np.random.default_rng(0)
    for i, T in enumerate([t for t in WTARGETS if t in set(b.target)]):
        d = b[b.target == T]
        for S in d.broken.unique():
            e = d[d.broken == S]; k = len(e)
            bad = e[e.teacher == S].weight.values; good = e[e.teacher != S].weight.values
            ax.scatter(i + rng.uniform(-0.25, 0.25, len(good)), good, s=16, color='#9ab0c8', edgecolors='white', linewidths=0.4, zorder=2)
            ax.scatter(i + rng.uniform(-0.25, 0.25, 1), bad, s=34, color=SRC_COL[S], marker='X', edgecolors='#222222', linewidths=0.5, zorder=3)
        k = d.groupby('broken').size().iloc[0]
        ax.plot([i - 0.35, i + 0.35], [1 / k, 1 / k], color='#444444', lw=0.8, ls='--')
    ax.set_xticks(range(b.target.nunique())); ax.set_xticklabels([t for t in WTARGETS if t in set(b.target)], fontsize=7, rotation=20)
    ax.set_ylabel('LOSO weight'); ax.set_ylim(-0.02, 0.75); ax.set_xlabel('target')
    ax.set_title('c  One teacher trained on shuffled pairs (rep 0)', fontsize=9, loc='left')
    ax.legend(handles=[plt.Line2D([], [], marker='X', ls='', color='#777777', markeredgecolor='#222222', markersize=7, label='broken teacher (colour = its source)'),
                       plt.Line2D([], [], marker='o', ls='', color='#9ab0c8', markersize=5, label='healthy teachers'),
                       plt.Line2D([], [], color='#444444', ls='--', lw=0.8, label='uniform (1 / number of teachers)')],
              frameon=False, fontsize=7, loc='upper right')
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=t) for t, c in SRC_COL.items()], frameon=False, fontsize=7.5,
               loc='lower center', ncol=5, title='teacher (source dataset)', title_fontsize=7.5, bbox_to_anchor=(0.45, -0.08))
    save(fig, 'pi_loso_weights')
    print(df.groupby(['kind', 'target']).weight.agg(['min', 'max']).round(3).to_string())
    if len(b):
        bb = b[b.teacher == b.broken]
        print('broken-teacher weight:', bb.groupby('target').weight.agg(['mean', 'min', 'max']).round(3).to_string())


def fig_broken_mdd():
    """MDD target (unpaired; 4 human brain teachers): one teacher trained on shuffled pairs (rep 0; 4 choices) vs clean students.
    Delta = broken - clean rep 0 (same rule); absolute boxplots: clean = replicates 0-2, broken = the 4 choices of broken teacher."""
    sr = os.path.join(OUTPATH, 'student_regime')
    keys = [('ilisis', 'iLISI'), ('nmi', 'NMI'), ('ari', 'ARI')]
    rows, clean_rows = [], []
    for cfg, lab, _ in DEG_RULES:
        for r in range(3):
            f = os.path.join(sr, f'eclare_{cfg}', 'MDD', 'all', str(r), 'metrics_summary.json')
            if os.path.exists(f):
                c = json.load(open(f))['target']; clean_rows.append(dict(rule=lab.replace('\n', ' '), rep=r, **{k: c[k] for k, _ in keys}))
        c0 = json.load(open(os.path.join(sr, f'eclare_{cfg}', 'MDD', 'all', '0', 'metrics_summary.json')))['target']
        for f in sorted(glob_(os.path.join(sr, f'eclaredeg_{cfg}', 'MDD', 'deg_*', '0', 'metrics_summary.json'))):
            S = f.split(os.sep)[-3][4:]; b = json.load(open(f))['target']
            rows.append(dict(rule=lab.replace('\n', ' '), broken_teacher=S, **{f'clean0_{k}': c0[k] for k, _ in keys},
                             **{f'broken_{k}': b[k] for k, _ in keys}, **{f'd_{k}': b[k] - c0[k] for k, _ in keys}))
    df = pd.DataFrame(rows); cl = pd.DataFrame(clean_rows)
    df.to_csv(os.path.join(OUT, 'pi_broken_teacher_mdd.csv'), index=False); cl.to_csv(os.path.join(OUT, 'pi_broken_teacher_mdd_clean.csv'), index=False)
    SM = {'DLPFC_Anderson': 'o', 'Midbrain_Adams': 's', 'DLPFC_Ma': '^', 'PFC_Zhu': 'D'}
    for rules, tag in [(DEG_RULES, '_argmax'), (DEG_RULES[1:], '')]:
        ## delta
        fig, axes = plt.subplots(1, 3, figsize=(2.6 * len(rules) + 3.4, 3.6)); rng = np.random.default_rng(0)
        for ax, (k, name) in zip(axes, keys):
            for i, (cfg, lab, col) in enumerate(rules):
                d = df[df.rule == lab.replace('\n', ' ')]
                for S, m in SM.items():
                    v = d[d.broken_teacher == S][f'd_{k}'].values
                    ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, marker=m, s=28, color=col, edgecolors='white', linewidths=0.4, zorder=3)
                mu = d[f'd_{k}'].mean(); ax.plot([i - 0.28, i + 0.28], [mu, mu], color='#222222', lw=2, zorder=4)
                ax.text(i + 0.3, mu, f'{mu:+.3f}', fontsize=7, va='center', ha='left', color='#222222')
            ax.axhline(0, color='#333333', lw=0.6)
            ax.set_xticks(range(len(rules))); ax.set_xticklabels([l for _, l, _ in rules], fontsize=7.5); ax.set_xlim(-0.6, len(rules) - 0.2)
            ax.set_title(f'MDD {name}: broken − clean', fontsize=9, loc='left'); ax.grid(axis='y', color='#ececec', lw=0.5); ax.set_axisbelow(True)
        axes[-1].legend(handles=[plt.Line2D([], [], marker=m, ls='', color='#666666', markersize=5, label=S) for S, m in SM.items()]
                        + [plt.Line2D([], [], color='#222222', lw=2, label='mean of 4')], frameon=False, loc='center left',
                        bbox_to_anchor=(1.0, 0.5), title='broken teacher', fontsize=7.5, title_fontsize=7.5)
        fig.tight_layout(); save(fig, 'pi_broken_teacher_mdd' + ('' if tag == '_argmax' else '_noargmax'))
        ## absolute
        fig, axes = plt.subplots(1, 3, figsize=(2.9 * len(rules) + 3.8, 3.7)); rng = np.random.default_rng(0)
        for ax, (k, name) in zip(axes, keys):
            for i, (cfg, lab, col) in enumerate(rules):
                L = lab.replace('\n', ' '); c = cl[cl.rule == L][k].values; d = df[df.rule == L]
                for off, vals, fill in [(-0.2, c, '#ffffff'), (0.2, d[f'broken_{k}'].values, col)]:
                    bp = ax.boxplot(vals, positions=[i + off], widths=0.32, patch_artist=True, showfliers=False,
                                    medianprops=dict(color='#222222', lw=1.6), whiskerprops=dict(color='#666666', lw=0.8),
                                    capprops=dict(color='#666666', lw=0.8), boxprops=dict(edgecolor=col, lw=1.2))
                    bp['boxes'][0].set_facecolor(fill); bp['boxes'][0].set_alpha(0.35 if fill != '#ffffff' else 1)
                    ax.text(i + off, np.max(vals), f'{np.mean(vals):.3f}', fontsize=6.5, ha='center', va='bottom', color='#333333')
                ax.scatter(i - 0.2 + rng.uniform(-0.06, 0.06, len(c)), c, s=18, color=col, edgecolors='white', linewidths=0.4, zorder=3)
                for S, m in SM.items():
                    v = d[d.broken_teacher == S][f'broken_{k}'].values
                    ax.scatter(i + 0.2 + rng.uniform(-0.06, 0.06, len(v)), v, marker=m, s=22, color=col, edgecolors='white', linewidths=0.4, zorder=3)
            ax.set_xticks(range(len(rules))); ax.set_xticklabels([l for _, l, _ in rules], fontsize=7.5)
            ax.set_title(f'MDD {name}', fontsize=9, loc='left'); ax.grid(axis='y', color='#ececec', lw=0.5); ax.set_axisbelow(True)
        h = [plt.Rectangle((0, 0), 1, 1, facecolor='#ffffff', edgecolor='#555555', label='clean: 4 healthy teachers\n(replicates 0-2, dots)'),
             plt.Rectangle((0, 0), 1, 1, facecolor='#bbbbbb', edgecolor='#555555', label='one teacher trained on shuffled\npairs (rep 0; marker = which)')]
        h += [plt.Line2D([], [], marker=m, ls='', color='#666666', markersize=5, label=S) for S, m in SM.items()]
        axes[-1].legend(handles=h, frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=7.5)
        fig.tight_layout(); save(fig, 'pi_broken_teacher_mdd_abs' + tag)
    print(df.groupby('rule')[[f'd_{k}' for k, _ in keys]].mean().round(3).to_string())
    print(df.groupby('rule')[[f'broken_{k}' for k, _ in keys]].mean().round(3).to_string())
    print(cl.groupby('rule')[[k for k, _ in keys]].mean().round(3).to_string())


def fig_broken_vs_absent_mdd():
    """MDD: clean 4 healthy teachers (reps 0-2) | 3 healthy teachers, S absent (eclare3 subsets, reps 0-2) | S broken (rep 0)"""
    sr = os.path.join(OUTPATH, 'student_regime'); T4 = ['DLPFC_Anderson', 'Midbrain_Adams', 'DLPFC_Ma', 'PFC_Zhu']
    keys = [('ilisis', 'iLISI'), ('nmi', 'NMI'), ('ari', 'ARI')]
    SM = {'DLPFC_Anderson': 'o', 'Midbrain_Adams': 's', 'DLPFC_Ma': '^', 'PFC_Zhu': 'D'}
    rules = DEG_RULES[1:]; rows = []
    for cfg, lab, _ in rules:
        L = lab.replace('\n', ' ')
        for r in range(3):
            m = json.load(open(os.path.join(sr, f'eclare_{cfg}', 'MDD', 'all', str(r), 'metrics_summary.json')))['target']
            rows.append(dict(rule=L, kind='4 healthy', teacher='', rep=r, **{k: m[k] for k, _ in keys}))
        for S in T4:
            sub = '+'.join(t for t in T4 if t != S)
            for r in range(3):
                f = os.path.join(sr, f'eclare3_{cfg}', 'MDD', sub, str(r), 'metrics_summary.json')
                if os.path.exists(f):
                    m = json.load(open(f))['target']; rows.append(dict(rule=L, kind='3 healthy', teacher=S, rep=r, **{k: m[k] for k, _ in keys}))
            m = json.load(open(os.path.join(sr, f'eclaredeg_{cfg}', 'MDD', f'deg_{S}', '0', 'metrics_summary.json')))['target']
            rows.append(dict(rule=L, kind='3 healthy + 1 broken', teacher=S, rep=0, **{k: m[k] for k, _ in keys}))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, 'pi_broken_vs_absent_mdd.csv'), index=False)
    kinds = [('4 healthy', '#ffffff', '4 healthy teachers\n(reps 0-2)'), ('3 healthy', '#dddddd', '3 healthy, 1 teacher absent\n(4 subsets × reps 0-2)'),
             ('3 healthy + 1 broken', None, '3 healthy + 1 broken\n(4 choices, rep 0)')]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9)); rng = np.random.default_rng(0)
    for ax, (k, name) in zip(axes, keys):
        for i, (cfg, lab, col) in enumerate(rules):
            L = lab.replace('\n', ' ')
            for j, (kind, fill, _) in enumerate(kinds):
                x = i + (j - 1) * 0.27; d = df[(df.rule == L) & (df.kind == kind)]
                bp = ax.boxplot(d[k].values, positions=[x], widths=0.22, patch_artist=True, showfliers=False,
                                medianprops=dict(color='#222222', lw=1.5), whiskerprops=dict(color='#666666', lw=0.8),
                                capprops=dict(color='#666666', lw=0.8), boxprops=dict(edgecolor=col, lw=1.2))
                bp['boxes'][0].set_facecolor(fill or col); bp['boxes'][0].set_alpha(0.35 if fill is None else 1)
                for S in [''] + T4:
                    v = d[d.teacher == S][k].values
                    if len(v):
                        ax.scatter(x + rng.uniform(-0.05, 0.05, len(v)), v, marker=SM.get(S, 'o'), s=16, color=col, edgecolors='white', linewidths=0.4, zorder=3)
                ax.text(x, d[k].max(), f'{d[k].mean():.3f}', fontsize=6, ha='center', va='bottom', color='#333333')
        ax.set_xticks(range(len(rules))); ax.set_xticklabels([l for _, l, _ in rules], fontsize=7.5)
        ax.set_title(f'MDD {name}', fontsize=9, loc='left'); ax.grid(axis='y', color='#ececec', lw=0.5); ax.set_axisbelow(True)
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=f or '#bbbbbb', edgecolor='#555555', label=l) for _, f, l in kinds]
    h += [plt.Line2D([], [], marker=m, ls='', color='#666666', markersize=5, label=f'{S} absent / broken') for S, m in SM.items()]
    axes[-1].legend(handles=h, frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=7.5)
    fig.tight_layout(); save(fig, 'pi_broken_vs_absent_mdd')
    print(df.groupby(['rule', 'kind'])[[k for k, _ in keys]].agg(['mean', 'std']).round(3).to_string())


if __name__ == '__main__':
    todo = sys.argv[1:] or ['dropout', 'fig5', 'fig4', 'tier3']
    for t in todo:
        {'dropout': fig_dropout, 'dropout5': lambda: fig_dropout(True), 'fig5': fig_fig5, 'tier3': fig_tier3, 'fig4': fig_fig4,
         'paired_eclare': lambda: fig_paired('eclare'), 'paired_kdclip': lambda: fig_paired('kdclip'), 'paired_clip': lambda: fig_paired('clip'), 'broken': fig_broken, 'weights': fig_loso_weights, 'broken_mdd': fig_broken_mdd, 'absent_mdd': fig_broken_vs_absent_mdd, 'broken_abs': lambda: (fig_broken_abs(False), fig_broken_abs(True))}[t]()
