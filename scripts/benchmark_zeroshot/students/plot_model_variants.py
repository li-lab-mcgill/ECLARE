"""
Model-variant figures (user requests 2026-11-20 / canvas notes 2026-11-22: report the KD-CLIP / ECLARE variants upfront, in a figure of
their own; no top stamps).
  model_variants   three blocks, every point one (target, replicate) experiment:
                     submitted settings, dropout on at inference (as in the submission; shaded block): paired targets = harness re-run
                       of the submitted settings (dropout 0.3, no MMD, lambda 0.1, softmax-weighted OT of the submission's Methods);
                       MDD = the submitted Fig. 2c checkpoints re-embedded with dropout on
                     no dropout + modality MMD, and dropout 0.3 + MMD on a dropout-free pass, both embedded with dropout off, crossed
                       with the OT rule: softmax-weighted OT (submission's Methods), consensus OT, LOSO consensus OT
                   KD-CLIP = mean of the single-teacher students of the same (target, replicate) (3 sources on paired targets, 4 on MDD),
                   so KD-CLIP and ECLARE points sample the same experiments (n = 12 paired, 3 MDD). The Fig. 2 model is highlighted.
  lambda_curves_{nodropout,cleanpass}  (canvas notes 2026-11-23) absolute metric values over the loss weight lambda (0 = OT-CLIP /
                   hard targets only, 1 = KL / soft targets only), one figure per training family; small multiples: rows = metric
                   (+ cross-modal cell-type agreement, lambda_xct.py), columns = ECLARE (LOSO consensus OT) and KD-CLIP on paired targets
                   and on MDD; line = mean, band = +- s.e.m. over units (paired: targets; MDD: replicates), dots = units.
                   lambda_curves = copy of the no-dropout (Fig. 2) family; values in lambda_curves_values.csv.
  2026-12-02 (canvas notes variants-r3 / lambda-r3): model_variants_nosubmitted = the same figure without the submitted-settings block
                   (SI candidate; model_variants stays internal). λ curves on the three cortical paired targets only (the evaluation behind
                   the variant selection, variant_selection_table.py; Midbrain_Adams scored separately in the values table), last row = the
                   selection score (equal weights over 1-FOSCTTM, iLISI, NMI, ARI; paired targets only), plus split files
                   lambda_curves_<family>_paired (ECLARE / KD-CLIP on the cortical targets) and lambda_curves_<family>_mdd. Dataset identity
                   by colour only (circles), as Fig. 2. Previous renders: *_prev20261202.*
  python plot_model_variants.py -> $OUTPATH/student_regime/figures/{model_variants, model_variants_nosubmitted, lambda_curves,
                   lambda_curves_nodropout, lambda_curves_cleanpass, lambda_curves_{nodropout,cleanpass}_{paired,mdd}}.{pdf,png}
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from summarize_fig2_candidates import load, SR, OUTPATH

DATASETS = ['DLPFC_Anderson', 'Midbrain_Adams', 'DLPFC_Ma', 'PFC_Zhu']
COLORS = dict(zip(DATASETS, plt.get_cmap('Dark2').colors[:4])); MARKERS = dict.fromkeys(DATASETS, 'o')  # colour only (2026-12-02)
CORT = ['DLPFC_Anderson', 'DLPFC_Ma', 'PFC_Zhu']  # selection targets (variant_selection_table.CORT)
GRAY = '#7f7f7f'
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
FAM = [('no dropout', 'p0+mmd10+mid'), ('dropout + clean MMD', 'clean+mmd10+mid')]
RULES = [('softmax OT', '+otsoft'), ('consensus OT', '+otfused+fraw'), ('LOSO consensus OT', '+otfused+fraw+wloso')]
CHOSEN = ('no dropout', 'LOSO consensus OT')
COLS = ['pair', 'ilisi', 'nmi', 'ari']
NATIVE = os.path.join(OUTPATH, 'native_benchmark_08111004', 'metrics_long.csv')
FAMC = {'no dropout': '#2f4b6e', 'dropout + clean MMD': '#d08c3c'}


def native(method):
    """native-benchmark rows of one method (dropout on at inference for 'eclare', 'kdclip', 'pub_*'), harness column names"""
    d = pd.read_csv(NATIVE)
    d = d[d.method == method].rename(columns={'1 - foscttm': 'pair', 'ilisis': 'ilisi'})
    return d[['target', 'source', 'rep'] + COLS]


def by_exp(d):
    """one row per (target, replicate): mean over sources (KD-CLIP) or the single ECLARE leaf"""
    return d.groupby(['target', 'rep'])[COLS].mean().reset_index()


def groups():
    """(block, label, dataframe per target x rep, chosen)"""
    sub_e = load('eclare_otsoft__drop')
    if len(sub_e) < 12:  # fall back to the native-benchmark re-run of the submitted settings until the softmax arm has finished
        sub_e = native('eclare')
    out = [('submitted', 'KD-CLIP', by_exp(pd.concat([native('kdclip'), native('pub_kdclip')])), False),
           ('submitted', 'ECLARE', by_exp(pd.concat([sub_e, native('pub_eclare')])), False)]
    for fam, F in FAM:
        out.append((fam, 'KD-CLIP', by_exp(load(f'kdclip_{F}')), False))
        for rule, R in RULES:
            out.append((fam, f'ECLARE\n{rule}', by_exp(load(f'eclare_{F}{R}')), (fam, rule) == CHOSEN))
    return out


def variants(outdir, submitted=True, fname='model_variants'):
    G = groups()
    if not submitted:
        G = [g for g in G if g[0] != 'submitted']
    blocks = [b for b, *_ in G]
    edges = [i for i in range(1, len(G)) if blocks[i] != blocks[i - 1]]
    panels = [('paired', 'pair', '1-FOSCTTM'), ('paired', 'ilisi', 'iLISI'), ('paired', 'nmi', 'NMI'), ('paired', 'ari', 'ARI'),
              ('MDD', 'ilisi', 'iLISI'), ('MDD', 'nmi', 'NMI'), ('MDD', 'ari', 'ARI')]
    fig, axs = plt.subplots(2, 4, figsize=(12, 6.6), constrained_layout=True)
    axs[1, 3].axis('off')
    rng = np.random.default_rng(0)
    names = {'submitted': 'submitted\n(dropout on)', 'no dropout': 'no dropout\n+ MMD', 'dropout + clean MMD': 'dropout +\nclean-pass MMD'}
    for ax, (scope, col, name) in zip([*axs[0], *axs[1, :3]], panels):
        if submitted:
            ax.axvspan(-0.5, edges[0] - 0.5, color='#f3ece0', zorder=0, lw=0)
        for i, (blk, lab, d, chosen) in enumerate(G):
            d = d[d.target == 'MDD'] if scope == 'MDD' else d[d.target != 'MDD']
            y = d[col].dropna().values
            if not len(y):
                continue
            ax.boxplot([y], positions=[i], widths=0.6, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor='#c9d8ea' if chosen else '#ffffff', edgecolor='#2f4b6e' if chosen else '#8c8c8c',
                                     linewidth=1.0 if chosen else 0.6),
                       medianprops=dict(color='#303030', linewidth=1.1), whiskerprops=dict(color='#8c8c8c', linewidth=0.6),
                       capprops=dict(color='#8c8c8c', linewidth=0.6), zorder=2)
            for t, dd in d.groupby('target'):
                c, mk = (COLORS[t], MARKERS[t]) if t in COLORS else (GRAY, 'o')
                ax.scatter(i + rng.uniform(-0.18, 0.18, len(dd)), dd[col], s=10, c=[c], marker=mk, linewidths=0.3, edgecolors='white',
                           alpha=0.6, zorder=3)
        for e in edges:
            ax.axvline(e - 0.5, color='#8c8c8c', linestyle='--', linewidth=0.6)
        ax.set_xlim(-0.6, len(G) - 0.4)
        ax.set_xticks(range(len(G)))
        ax.set_xticklabels([lab.replace('\n', ' ') for _, lab, _, _ in G], rotation=50, ha='right', va='center', rotation_mode='anchor',
                           fontsize=6.3)
        ax.tick_params(axis='x', pad=3)
        ax.set_title(f'{"Paired targets" if scope == "paired" else "MDD"}: {name}', fontsize=8, loc='left', pad=24)
        ax.grid(axis='y', color='#ececec', linewidth=0.5); ax.set_axisbelow(True)
        bounds = [0] + edges + [len(G)]
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            ax.text((b0 + b1 - 1) / 2, 1.01, names[blocks[b0]], transform=ax.get_xaxis_transform(), ha='center', va='bottom',
                    fontsize=5.8, color='#404040', linespacing=0.95)
    handles = [Line2D([], [], marker=MARKERS[t], color=COLORS[t], linestyle='', markersize=5, label=t) for t in DATASETS]
    handles.append(Line2D([], [], marker='o', color=GRAY, linestyle='', markersize=5, label='MDD replicate'))
    handles += [Patch(facecolor='#c9d8ea', edgecolor='#2f4b6e', label='Fig. 2 model')]
    if submitted:
        handles.append(Patch(facecolor='#f3ece0', edgecolor='none', label='submitted settings\n(dropout on at inference)'))
    axs[1, 3].legend(handles=handles, loc='upper left', frameon=False, title='Target dataset', fontsize=7, title_fontsize=7.5)
    axs[1, 3].text(0.0, 0.18, 'Each point is one experiment (target x replicate).\nKD-CLIP: mean of the single-teacher students of that\n'
                   'experiment (3 sources on paired targets, 4 on MDD).\nOT rules: softmax-weighted OT (submission Methods),\n'
                   'consensus OT, LOSO-weighted consensus OT.', transform=axs[1, 3].transAxes, fontsize=6.3, va='top', color='#404040')
    save(fig, os.path.join(outdir, fname))


LAMS = ['0', '0.1', '0.25', '0.5', '1']
KEY = ['target', 'source', 'rep']
FAMFILE = {'no dropout': 'nodropout', 'dropout + clean MMD': 'cleanpass'}
FAMLONG = {'no dropout': 'no dropout + modality MMD (Fig. 2 family)',
           'dropout + clean MMD': 'dropout 0.3 + modality MMD on a dropout-free pass'}


def lam_frame(stem, scope, xct=None, model=None, F=None, reps=(0, 1, 2)):
    """one row per leaf and lambda (absolute metric values), optionally with the cross-modal cell-type agreement"""
    rows = []
    for lam in LAMS:
        d = load(stem if lam == '0.1' else f'{stem}+lam{lam}')
        if not len(d):
            continue
        d = d[(d.target == 'MDD') if scope == 'MDD' else (d.target != 'MDD')]
        d = d[d.rep.isin(reps)]
        if len(d):
            rows.append(d.assign(lam=lam))
    if not rows:
        return pd.DataFrame(columns=KEY + ['lam'])
    d = pd.concat(rows, ignore_index=True)
    if xct is not None:
        x = xct[(xct.model == model) & (xct.family == F)]
        d = d.merge(x[KEY + ['lam', 'xct']], on=KEY + ['lam'], how='left')
    return d


SEL = ('uni', 'selection score\n(equal weights)')
LAMCOLS = {
    'eclare_paired': ('ECLARE, paired targets', 'LOSO consensus OT, 3 teachers;\n3 cortical targets x 3 replicates', 'eclare', 'paired', (0, 1, 2), 'target'),
    'kdclip_paired': ('KD-CLIP, paired targets', 'single teacher; 3 cortical targets x\n3 sources, replicate 0 (mean over sources)', 'kdclip', 'paired', (0,), 'target'),
    'eclare_mdd': ('ECLARE, MDD', 'LOSO consensus OT, 4 brain\nteachers; 3 replicates', 'eclare', 'MDD', (0, 1, 2), 'rep'),
    'kdclip_mdd': ('KD-CLIP, MDD', 'single teacher; 4 teachers x\n3 replicates (mean over teachers)', 'kdclip', 'MDD', (0, 1, 2), 'rep')}


def lambda_curves(outdir, fam, F, fname, which=('eclare_paired', 'kdclip_paired', 'eclare_mdd', 'kdclip_mdd')):
    """absolute metric values over lambda for one training family; paired columns = the three cortical targets (the selection
    evaluation); one point per experiment unit (paired: target, averaged over replicates (ECLARE) or sources (KD-CLIP); MDD: replicate,
    KD-CLIP averaged over the 4 single-teacher students); line = mean, band = +- s.e.m. over units. Last row (paired columns) = the
    selection score of variant_selection_table.py: per leaf mean of the four metrics, then mean over replicates / sources, then targets."""
    cols = [LAMCOLS[w] for w in which]
    paired = any(c[3] == 'paired' for c in cols); mdd_only = not paired
    metrics = ([('pair', '1-FOSCTTM')] if paired else []) + [('ilisi', 'iLISI'), ('nmi', 'NMI'), ('ari', 'ARI')] + ([SEL] if paired else [])
    c = FAMC[fam]
    w_col = 2.3 if len(cols) <= 2 else 2.15
    fig, axs = plt.subplots(len(metrics), len(cols), figsize=(w_col * len(cols) + 0.4, 1.35 * len(metrics) + 1.1), sharex=True,
                            constrained_layout=True, squeeze=False)
    xpos = dict(zip(LAMS, range(len(LAMS))))
    rng = np.random.default_rng(0)
    table = []
    for j, (title, sub, model, scope, reps, unit) in enumerate(cols):
        stem = f'eclare_{F}+otfused+fraw+wloso' if model == 'eclare' else f'kdclip_{F}'
        d0 = lam_frame(stem, scope, None, model, F, reps)
        if len(d0):
            d0 = d0.assign(uni=d0[['pair', 'ilisi', 'nmi', 'ari']].mean(1))
        for tset, tname in ([(CORT, 'cortical'), (['Midbrain_Adams'], 'Midbrain_Adams')] if scope == 'paired' else [(None, 'MDD')]):
            d = d0[d0.target.isin(tset)] if tset is not None else d0
            for k, _ in metrics:
                if k not in d or d[k].isna().all() or (k == 'pair' and scope == 'MDD'):
                    continue
                pu = d.groupby(['lam', unit])[k].mean().reset_index()
                st = pu.groupby('lam')[k].agg(['mean', 'sem', 'count'])
                for l, r in st.iterrows():
                    table.append(dict(family=fam, column=title, targets=tname, metric=k, lam=l, mean=r['mean'], sem=r['sem'], n=int(r['count'])))
        d = d0[d0.target.isin(CORT)] if scope == 'paired' else d0
        for i, (k, _) in enumerate(metrics):
            ax = axs[i, j]
            if scope == 'MDD' and k == 'pair':   # 2026-12-04 (user): MDD selection-score panels shown (equal weights over iLISI, NMI, ARI)
                ax.axis('off')
                ax.text(0.5, 0.5, 'unpaired: no pairing\nground truth',
                        transform=ax.transAxes, ha='center', va='center', fontsize=7.5, color=GRAY)
                continue
            ax.axvspan(xpos['0.1'] - 0.3, xpos['0.1'] + 0.3, color='#e6eef7', zorder=0, lw=0)
            ax.grid(axis='y', color='#ececec', linewidth=0.5); ax.set_axisbelow(True)
            ax.tick_params(labelsize=7.5)
            if k not in d or d[k].isna().all():
                continue
            pu = d.groupby(['lam', unit])[k].mean().reset_index()
            st = pu.groupby('lam')[k].agg(['mean', 'sem', 'count']).reindex([l for l in LAMS if l in set(pu.lam)])
            xs = [xpos[l] for l in st.index]
            ax.fill_between(xs, st['mean'] - st['sem'].fillna(0), st['mean'] + st['sem'].fillna(0), color=c, alpha=0.2, lw=0)
            ax.plot(xs, st['mean'], color=c, marker='o', ms=4, lw=1.5, zorder=3)
            for u, uu in pu.groupby(unit):
                cc = COLORS.get(u, GRAY)
                ax.scatter([xpos[l] + rng.uniform(-0.12, 0.12) for l in uu.lam], uu[k], s=10, marker='o', color=cc, alpha=0.6, lw=0, zorder=2)
        axs[0, j].set_title(title, fontsize=8.5, loc='left', fontweight='bold', pad=22)
        axs[0, j].text(0, 1.03, sub, transform=axs[0, j].transAxes, fontsize=6.8, color='#404040', va='bottom', ha='left', linespacing=1.1)
    for i, (k, name) in enumerate(metrics):
        axs[i, 0].set_ylabel(name, fontsize=8.5, fontweight='bold' if k == 'uni' else 'normal')
    for j, cc in enumerate(cols):
        axs[-1, j].set_xticks(range(len(LAMS))); axs[-1, j].set_xticklabels(LAMS, fontsize=7.5)
        last = max(i for i, (k, _) in enumerate(metrics) if not (cc[3] == 'MDD' and k == 'pair'))
        axs[last, j].tick_params(labelbottom=True)
    fig.supxlabel('λ   (0: hard OT-CLIP targets only  →  1: soft KL targets only)', fontsize=8.5)
    units = 'targets' if paired and not any(cc[3] == 'MDD' for cc in cols) else ('replicates' if mdd_only else 'targets (paired) / replicates (MDD)')
    handles = [Line2D([], [], color=c, marker='o', ms=4, lw=1.5, label=f'mean ± s.e.m. over {units}'),
               Patch(facecolor='#e6eef7', label='λ = 0.1 (chosen)')]
    if paired:
        handles += [Line2D([], [], marker='o', color=COLORS[t], linestyle='', markersize=5, alpha=0.8, label=t) for t in CORT]
    if any(cc[3] == 'MDD' for cc in cols):
        handles.append(Line2D([], [], marker='o', color=GRAY, linestyle='', markersize=5, alpha=0.8, label='MDD replicate'))
    fig.legend(handles=handles, loc='outside upper center', ncol=3 if len(cols) <= 2 else 4, frameon=False, fontsize=7.5,
               title=f'Training: {FAMLONG[fam]}; embedded with dropout off', title_fontsize=8)
    save(fig, os.path.join(outdir, fname))
    return pd.DataFrame(table)


def save(fig, path):
    for ext in ['pdf', 'png']:
        fig.savefig(f'{path}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    outdir = os.path.join(SR, 'figures'); os.makedirs(outdir, exist_ok=True)
    variants(outdir)
    variants(outdir, submitted=False, fname='model_variants_nosubmitted')
    tabs = []
    for fam, F in FAM:
        tabs.append(lambda_curves(outdir, fam, F, f'lambda_curves_{FAMFILE[fam]}'))
        lambda_curves(outdir, fam, F, f'lambda_curves_{FAMFILE[fam]}_paired', which=('eclare_paired', 'kdclip_paired'))
        lambda_curves(outdir, fam, F, f'lambda_curves_{FAMFILE[fam]}_mdd', which=('eclare_mdd', 'kdclip_mdd'))
    lambda_curves(outdir, *FAM[0], 'lambda_curves')  # canvas path = the Fig. 2 (no-dropout) family
    pd.concat(tabs).to_csv(os.path.join(outdir, 'lambda_curves_values.csv'), index=False)
    print('figures in', outdir)
