"""
Supplementary figure for paired-data validation of the MDD regulatory links with genuinely paired DLPFC multiomes (no title or
statistics stamps; numbers go to the caption and to the CSV written next to the figure).
  (a) Part A, agreement: Spearman, across brainSCOPE enhancer-target links, between the link correlation computed from ECLARE-paired
      MDD excitatory neurons (female donors; one value per student seed) and the one computed from truly paired excitatory neurons of
      DLPFC_Anderson / DLPFC_Ma (mean of the half-split true-pairing estimates); random pairings of the same MDD nuclei as reference.
      With the permutation null of part_a_permutation_null.py (--null_dir; default paired_grn/perm_null): grey violins = 1,000 random
      pairings within condition, dots = the five ECLARE students, for case + control metacells together and for case metacells only;
      without it, the five random arms (--random) as dots.
  (b) Part A, sign: share of the supported links (brainSCOPE enhancer-target links whose MDD link correlation exceeds, with the same
      sign, the 99.9th percentile of random-pairing |r| in all 5 ECLARE students = the Fig. 3e rule) whose sign is the same in the
      paired data. The links behind the 61 network edges (the subset whose TF and target are DE) and the 97.5th / 4-of-5 rule are
      in the CSV only (simplified 2026-12-02, user canvas note).
  (c) Part B, pairing fidelity on held-out paired data: the DLPFC student never sees that dataset's RNA-ATAC nucleus pairing; within a
      cell class the RNA of half 1 of the nuclei is paired with the ATAC of half 2 (as in an unpaired dataset) by ECLARE (Fig. 2
      setting; no dropout, LOSO consensus OT) or at random, and the link correlations (across half-1 SEACells) are compared with those
      of the true pairing of the same half-1 nuclei. Short lines: the same agreement between two independent, truly paired halves
      (a replication benchmark, not an upper bound: the ECLARE and true statistics share the half-1 RNA metacells, the two halves share
      nothing, so ECLARE can exceed it where the halves replicate poorly, as for DLPFC_Ma oligodendrocytes). 2 datasets x 3 reps.
  2026-12-02 (canvas note): simplified; fonts >= 8 pt; dataset points in the Fig. 2 colours (circles).
Inputs: link caches of fig3e_substitute.py (arms --arms / --random), paired_grn/links/*.parquet (paired reference),
paired_grn/metrics.csv (part B, paired_grn_validation.py). Does not modify any Fig. 3e file.
  python supfig_paired_validation.py [--arms H4B0 ... H4B4] [--compare N4l0,...] [--tag ...]
  -> $OUTPATH/downstream/paired_grn/supfig_paired_validation{tag}.{png,pdf}, supfig_paired_validation{tag}_values.csv
"""
import os
import sys
from argparse import ArgumentParser

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mdd_links_vs_paired import paired_reference, TARGETS
from fig3e_substitute import links, build, support, R, SUB

OUTPATH = os.environ['OUTPATH']
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'pdf.fonttype': 42,
                     'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e', 'axes.labelcolor': '#0b0b0b'})
ECL, RNDC, CEIL, CMP = '#2a78d6', '#8a8984', '#3d3d3a', '#c2702a'  # ECLARE, random pairing, true pairing (ceiling), comparison set
TLAB = {'DLPFC_Anderson': 'DLPFC_Anderson', 'DLPFC_Ma': 'DLPFC_Ma'}
RULES = [(99.9, 5, 'Fig. 3E rule\n(99.9th pct, 5 of 5)'), (97.5, 4, '97.5th pct,\n4 of 5')]
CLASSES = ['ExN', 'InN', 'Ast', 'Oli']
DCOL = {'DLPFC_Anderson': '#1b9e77', 'DLPFC_Ma': '#7570b3'}  # Fig. 2 dataset colours (Dark2 by position in io_utils.DATASETS)


def part_a(arm_sets, rnd):
    de = pd.read_pickle(os.path.join(SUB, 'deseq2_female_ExN_relabelled.pkl')).dropna(subset=['padj'])
    grn = pd.read_pickle(os.path.join(R, 'P2', 'grn_filtered_index.pkl'))
    g = grn.drop_duplicates(['enhancer', 'TG']).copy()
    for c in ['TG_idx_in_data', 'enhancer_idx_in_data']:
        g[c] = g[c].astype(int)
    ntg = grn.groupby('TF').TG.nunique()
    arms = list(dict.fromkeys(sum(arm_sets.values(), []) + rnd))
    M = pd.concat([links(x, g) for x in arms], axis=1)
    out = os.path.join(OUTPATH, 'downstream', 'paired_grn')
    agree, sign = [], []
    for t in TARGETS:
        X = M.join(paired_reference(out, t), how='inner').dropna()
        for name, aa in list(arm_sets.items()) + [('random', rnd)]:
            for arm in aa:
                agree.append(dict(target=t, set=name, arm=arm, rho=spearmanr(X[arm], X['r_true_all'])[0]))
            agree.append(dict(target=t, set=name, arm='mean of set', rho=spearmanr(X[aa].mean(1), X['r_true_all'])[0]))
            if name == 'random':
                continue
            for q, k, lab in RULES:
                thr = float(np.nanpercentile(M[rnd].abs().values, q))
                ok = support(X, aa, thr, k)
                sgn = np.sign(X.loc[ok, aa].where(X.loc[ok, aa].abs() > thr).mean(1))
                r = X.loc[ok, 'r_true_all']
                ## enhancer-target links behind the network edges at this rule (DE TFs -> DE targets)
                _, _, TFS, _ = build(M, aa, rnd, de, grn, ntg, q=q, k=k)
                e = grn[grn.TF.isin(TFS) & grn.TG.isin(de.index[de.padj < 0.05])][['enhancer', 'TG']].drop_duplicates()
                keys = pd.MultiIndex.from_frame(e)
                net = ok.reindex(keys).astype('boolean').fillna(False).astype(bool)
                nk = net.index[net.values]
                rn = X['r_true_all'].reindex(nk).dropna(); sn = sgn.reindex(rn.index)
                sign.append(dict(target=t, set=name, rule=lab.replace('\n', ' '), q=q, k=k, n_supported=int(ok.sum()),
                                 sign_agreement=float((np.sign(r) == sgn).mean()) if ok.any() else np.nan,
                                 n_network_links=len(rn), network_sign_agreement=float((np.sign(rn) == sn).mean()) if len(rn) else np.nan,
                                 network_frac_positive_paired=float((rn > 0).mean()) if len(rn) else np.nan))
    return pd.DataFrame(agree), pd.DataFrame(sign)


def part_b():
    m = pd.read_csv(os.path.join(OUTPATH, 'downstream', 'paired_grn', 'metrics.csv'))
    m = m[m.pairing.isin(['true_other_half', 'eclare_nl', 'random'])]
    ceil = m[m.pairing == 'true_other_half'].set_index(['target', 'rep', 'cell_class']).rho_vs_true
    m = m.assign(recovery=m.set_index(['target', 'rep', 'cell_class']).index.map(ceil)).copy()
    m['recovery'] = m.rho_vs_true / m['recovery']
    return m


def main():
    p = ArgumentParser()
    p.add_argument('--arms', nargs='+', default=[f'H4B{i}' for i in range(5)], help='ECLARE arms (Fig. 3 students)')
    p.add_argument('--random', nargs='+', default=[f'C{i}' for i in range(5)])
    p.add_argument('--compare', default='', help='optional comparison set NAME=arm1,arm2,... (internal versions only)')
    p.add_argument('--tag', default='')
    p.add_argument('--null_dir', default=os.path.join(OUTPATH, 'downstream', 'paired_grn', 'perm_null'),
                   help='outputs of part_a_permutation_null.py (panel A null); ignored if absent')
    a = p.parse_args()
    sets = {'ECLARE': a.arms}
    if a.compare:
        n, v = a.compare.split('=', 1); sets[n] = v.split(',')
    out = os.path.join(OUTPATH, 'downstream', 'paired_grn')
    A, S = part_a(sets, a.random)
    B = part_b()

    null_f = os.path.join(a.null_dir, 'null_agreement.csv')
    use_null = os.path.exists(null_f) and not a.compare
    fig = plt.figure(figsize=(7.2, 2.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3 if use_null else 1.0, 0.8, 1.5], wspace=0.55)
    rng = np.random.default_rng(0)
    cols = {'ECLARE': ECL, 'random': RNDC}
    if a.compare:
        cols[list(sets)[1]] = CMP
    order = list(sets) + ['random']
    xt = [TLAB[t].replace('_', '\n') for t in TARGETS]

    ## (a) agreement per pairing (dots = the five ECLARE students / five random pairings; line = their mean)
    ax = fig.add_subplot(gs[0, 0])
    if use_null:
        ## grey violins: 1,000 random pairings within condition; blue: the five ECLARE students (line = mean); per dataset, case +
        ## control metacells together ('pooled', as in the main analysis) and case metacells only
        nul = pd.read_csv(null_f)
        obs = pd.read_csv(os.path.join(a.null_dir, 'observed_agreement.csv'))
        scopes = [('pooled', 'all'), ('Case', 'case')]
        xs, xl = [], []
        for i, t in enumerate(TARGETS):
            for j, (sc, lab) in enumerate(scopes):
                x0 = i * 2.6 + j
                nv = nul[(nul.target == t) & (nul.scope == sc)].rho.values
                vp = ax.violinplot(nv, positions=[x0], widths=0.7, showextrema=False)
                for b in vp['bodies']:
                    b.set_facecolor(RNDC); b.set_edgecolor('none'); b.set_alpha(0.45)
                q95 = np.quantile(nv, 0.95)
                ax.plot([x0 - 0.2, x0 + 0.2], [q95, q95], color=RNDC, lw=1.0, zorder=3)
                v = obs[(obs.target == t) & (obs.scope == sc) & (obs.arm.isin(a.arms))].rho.values
                ax.scatter(x0 + rng.uniform(-0.09, 0.09, len(v)), v, s=12, color=ECL, alpha=0.85, lw=0, zorder=4)
                ax.plot([x0 - 0.25, x0 + 0.25], [v.mean()] * 2, color=ECL, lw=1.8, zorder=5)
                xs.append(x0); xl.append(lab)
            ax.text(i * 2.6 + 0.5, -0.12, TLAB[t].replace('_', '\n'), transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=8)
        ax.set_xticks(xs); ax.set_xticklabels(xl); ax.set_xlim(-0.6, 2.6 * (len(TARGETS) - 1) + 1.6)
    else:
        w = 0.8 / len(order)
        for i, t in enumerate(TARGETS):
            for j, name in enumerate(order):
                x0 = i + (j - (len(order) - 1) / 2) * w
                v = A[(A.target == t) & (A.set == name) & (A.arm != 'mean of set')].rho.values
                ax.scatter(x0 + rng.uniform(-w * 0.18, w * 0.18, len(v)), v, s=12, color=cols[name], alpha=0.8, lw=0, zorder=3)
                ax.plot([x0 - w * 0.32, x0 + w * 0.32], [v.mean()] * 2, color=cols[name], lw=1.8, zorder=4)
        ax.set_xticks(range(len(TARGETS))); ax.set_xticklabels(xt); ax.set_xlim(-0.55, len(TARGETS) - 0.45)
    ax.axhline(0, color='#bdbdbd', lw=0.6, zorder=1)
    ax.set_ylabel('agreement with paired-data\nlink correlations (Spearman)')
    ax.text(-0.30 if use_null else -0.42, 1.04, 'A', transform=ax.transAxes, fontsize=10, fontweight='bold')

    ## (b) sign agreement of the supported links at the Fig. 3e rule (random pairings support no link at this rule)
    ax = fig.add_subplot(gs[0, 1])
    q0 = RULES[0][0]
    for i, t in enumerate(TARGETS):
        d = S[(S.target == t) & (S.set == 'ECLARE') & (S.q == q0)]
        ax.bar(i, d.sign_agreement.iloc[0], width=0.6, color=ECL, edgecolor='none', zorder=2)
    ax.axhline(0.5, color='#8c8c8c', lw=0.8, ls='--', zorder=3)
    ax.set_ylim(0, 1.0); ax.set_xticks(range(len(TARGETS))); ax.set_xticklabels(xt); ax.set_xlim(-0.6, len(TARGETS) - 0.4)
    ax.set_ylabel('supported links with the\nsame sign in paired data')
    ax.text(-0.5, 1.04, 'B', transform=ax.transAxes, fontsize=10, fontweight='bold')

    ## (c) part B: bars = mean over 2 datasets x 3 reps, dots = dataset x rep (Fig. 2 colours), short lines = independent-half replication
    ax = fig.add_subplot(gs[0, 2])
    pb = [('eclare_nl', ECL), ('random', RNDC)]
    for i, c in enumerate(CLASSES):
        for j, (pp, col) in enumerate(pb):
            x0 = i + (j - 0.5) * 0.34
            d = B[(B.cell_class == c) & (B.pairing == pp)]
            ax.bar(x0, d.rho_vs_true.mean(), width=0.3, color=col, alpha=0.9, edgecolor='none', zorder=2)
            for t in TARGETS:
                v = d[d.target == t].rho_vs_true.values
                ax.scatter(x0 + rng.uniform(-0.07, 0.07, len(v)), v, s=11, color=DCOL[t], edgecolor='white', lw=0.3, zorder=3)
        for t in TARGETS:
            r = B[(B.cell_class == c) & (B.pairing == 'true_other_half') & (B.target == t)].rho_vs_true.mean()
            ax.plot([i - 0.42, i + 0.42], [r, r], color=DCOL[t], lw=1.2, ls=(0, (3, 1.5)), zorder=4)
    ax.axhline(0, color='#bdbdbd', lw=0.6, zorder=1)
    ax.set_xticks(range(len(CLASSES))); ax.set_xticklabels(CLASSES); ax.set_xlim(-0.6, len(CLASSES) - 0.4)
    ax.set_ylabel('agreement with true-pairing\nlink correlations (Spearman)')
    ax.text(-0.25, 1.04, 'C', transform=ax.transAxes, fontsize=10, fontweight='bold')

    lab_set = {'ECLARE': 'ECLARE pairing', 'random': 'random pairing'}
    hs = [plt.Rectangle((0, 0), 1, 1, color=cols[n], label=lab_set.get(n, n)) for n in order]
    hs += [Line2D([], [], marker='o', ls='', color=DCOL[t], markersize=5, label=t) for t in TARGETS]
    hs += [Line2D([], [], color='#52514e', lw=1.6, ls=(0, (3, 1.5)), label='(C) true pairing, independent half')]
    fig.legend(handles=hs, ncol=5, frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.06 if use_null else -0.03), handlelength=1.8,
               columnspacing=1.2)
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(out, f'supfig_paired_validation{a.tag}.{ext}'), dpi=300, bbox_inches='tight', facecolor='white')

    ## values for the caption
    rec = (B.groupby(['cell_class', 'pairing']).rho_vs_true.mean().unstack())
    rec_ratio = rec.div(rec['true_other_half'], axis=0)
    vals = pd.concat([A.assign(part='A_agreement'), S.assign(part='A_sign'),
                      rec.stack().rename('rho_mean').reset_index().assign(part='B_rho_mean'),
                      rec_ratio.stack().rename('recovery_ratio_of_means').reset_index().assign(part='B_recovery')], ignore_index=True)
    vals.to_csv(os.path.join(out, f'supfig_paired_validation{a.tag}_values.csv'), index=False)
    pd.set_option('display.width', 220)
    print(A[A.arm == 'mean of set'].round(3).to_string(index=False))
    print(A[A.arm != 'mean of set'].groupby(['target', 'set']).rho.agg(['min', 'max']).round(3).to_string())
    print(S.round(3).to_string(index=False))
    print(rec.round(3).to_string()); print(rec_ratio.round(3).to_string())
    print('written', os.path.join(out, f'supfig_paired_validation{a.tag}.png'))


if __name__ == '__main__':
    main()
