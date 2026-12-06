"""
GRN analysis supplementary figure (supfig:grn_robustness; 2026-11-28): robustness of the Fig. 3e network (female ExN; Fig. 2 model = MDD
students ds4los0-4, GRN arms N4l0-4; random pairings C0-C4), built with the fixed rules of fig3e_substitute.build:
  (a) rank of the three largest hubs (EGR1, JUND, ASCL1) over link thresholds (percentile of |r| under random pairing) x the number of
      the five students that must support a link, at three TF fold-change cutoffs
  (b) supported enhancer-target links with ECLARE pairings vs the same rule applied to the five random pairings (log scale)
  (c) recurrence of each candidate TF-target edge: number of students (or of random pairings) supporting it with a consistent sign
Also writes bundled/network_loso_k3.csv (the >= 3/5 network of the SI, rendered by fig3e_blend.py --net ... --tag loso_k3).
  python fig3e_robustness.py -> $OUTPATH/downstream/mdd_grn/fig3e_substitute/robustness/{grn_robustness.{png,pdf}, grid.csv, recurrence.csv}

2026-12-03: arms, hubs, grid and recurrence threshold are options (defaults = the 2026-11-28 figure); --suffix names the outputs;
--mark outlines one grid cell in (a) and (b); --colour worst colours (a) by the largest rank among the hubs (<= 3: all hubs are the top 3).
Adopted Fig. 3 students (GRN arms H4B0-4; Fig. 3e rule = 99.9th percentile, 5 of 5, |log2FC| >= 1):
  python fig3e_robustness.py --arms H4B0 H4B1 H4B2 H4B3 H4B4 --hubs JUND JUNB EGR1 --qs 95 97.5 99 99.5 99.9 --ks 1 2 3 4 5 \
      --also ASCL1 --rec_q 99.9 --mark 99.9 5 1 --colour worst --k3_out '' --suffix _H4B
  -> robustness/{grn_robustness_H4B.{png,pdf}, grid_H4B.csv, recurrence_H4B.csv}
"""
import os
import sys
from argparse import ArgumentParser

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import fig3e_substitute as S

plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'pdf.fonttype': 42,
                     'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e', 'axes.labelcolor': '#0b0b0b'})
ARMS, RND = [f'N4l{i}' for i in range(5)], [f'C{i}' for i in range(5)]
HUBS = ['EGR1', 'JUND', 'ASCL1']
QS, KS, LFCS = [95, 97.5, 99, 99.5], [2, 3, 4, 5], [1.0, 0.75, 0.5]
ECL, RNDC = '#2a78d6', '#8a8984'  # ECLARE (reference palette slot 1), random pairing (neutral)
MARKC = '#e66100'  # outline of the --mark cell


def recurrence(M, arms, thr):
    """per enhancer-TG link: number of arms with |r| > thr if all of them share a sign, else 0"""
    strong = M[arms].abs() > thr
    n = strong.sum(1)
    sgn = np.sign(M[arms]).where(strong).sum(1).abs()
    return n.where(sgn == n, 0)


def main():
    p = ArgumentParser()
    p.add_argument('--arms', nargs='+', default=ARMS, help='ECLARE GRN arms (links/<arm>.pkl)')
    p.add_argument('--random', nargs='+', default=RND, help='random-pairing arms')
    p.add_argument('--hubs', nargs='+', default=HUBS, help='hub TFs shown in (a) (cell text, in this order)')
    p.add_argument('--also', nargs='*', default=[], help='further TFs whose ranks are recorded in the grid csv (not drawn)')
    p.add_argument('--qs', nargs='+', type=float, default=QS, help='link thresholds (percentile of |r| under random pairing)')
    p.add_argument('--ks', nargs='+', type=int, default=KS, help='numbers of supporting students')
    p.add_argument('--lfcs', nargs='+', type=float, default=LFCS, help='TF |log2FC| cutoffs (one heatmap each)')
    p.add_argument('--rec_q', type=float, default=97.5, help='link threshold of the recurrence panel (c)')
    p.add_argument('--mark', nargs=3, type=float, default=None, metavar=('Q', 'K', 'LFC'), help='grid cell outlined in (a) and ringed in (b)')
    p.add_argument('--colour', choices=['first', 'worst'], default='first',
                   help='(a) cell colour: rank of the first hub (default) or largest rank among the hubs')
    p.add_argument('--k3_out', default=os.path.join(S.SUB, 'bundled', 'network_loso_k3.csv'), help="SI >= 3/5 network ('' = not written)")
    p.add_argument('--outdir', default=os.path.join(S.SUB, 'robustness'))
    p.add_argument('--suffix', default='', help='output name suffix, e.g. _H4B')
    a = p.parse_args()
    arms, rnd, hubs, qs, ks, lfcs, sfx = a.arms, a.random, a.hubs, a.qs, a.ks, a.lfcs, a.suffix
    out = a.outdir; os.makedirs(out, exist_ok=True)
    de = pd.read_pickle(os.path.join(S.SUB, 'deseq2_female_ExN_relabelled.pkl')).dropna(subset=['padj'])
    grn = pd.read_pickle(os.path.join(S.R, 'P2', 'grn_filtered_index.pkl'))
    g = grn.drop_duplicates(['enhancer', 'TG']).copy()
    for c in ['TG_idx_in_data', 'enhancer_idx_in_data']:
        g[c] = g[c].astype(int)
    ntg = grn.groupby('TF').TG.nunique()
    M = pd.concat([S.links(x, g) for x in arms + rnd], axis=1)

    ## SI network (>= 3 of 5 students, 97.5th percentile, |log2FC| >= 1): same rule as the main panel (k = 4)
    if a.k3_out:
        k3 = S.build(M, arms, rnd, de, grn, ntg, k=3)[3][['TF', 'TG']].reset_index(drop=True)
        k3.to_csv(a.k3_out, index=False)

    ## (a, b) grid
    rows = []
    for lfc in lfcs:
        for q in qs:
            for k in ks:
                thr, nsup, TFS, net = S.build(M, arms, rnd, de, grn, ntg, q=q, k=k, lfc=lfc)
                nrnd = int(S.support(M, rnd, thr, k).sum())
                vc = net.TF.value_counts()
                rk = vc.rank(ascending=False, method='min')
                r = dict(lfc=lfc, q=q, k=k, thr=round(thr, 3), links=nsup, links_random=nrnd, n_TF=len(vc), n_TG=net.TG.nunique(),
                         n_edges=len(net), top=', '.join(f'{t} {n}' for t, n in vc.head(4).items()))
                for h in hubs + [t for t in a.also if t not in hubs]:
                    r[f'{h}_edges'] = int(vc.get(h, 0)); r[f'{h}_rank'] = int(rk[h]) if h in rk else np.nan
                rows.append(r)
    G = pd.DataFrame(rows); G.to_csv(os.path.join(out, f'grid{sfx}.csv'), index=False)
    rcols = [f'{h}_rank' for h in hubs]
    G['_col'] = G[rcols[0]] if a.colour == 'first' else G[rcols].max(1, skipna=False)

    ## (c) recurrence of candidate edges (DE TFs |log2FC| >= 1 -> DE targets), at --rec_q
    thr = float(np.nanpercentile(M[rnd].abs().values, a.rec_q))
    rec_e, rec_r = recurrence(M, arms, thr), recurrence(M, rnd, thr)
    tfde = de.reindex(ntg.index[ntg >= 20]).dropna(subset=['padj'])
    TFS = tfde.index[(tfde.padj < 0.05) & (tfde.log2FoldChange.abs() >= 1.0)]
    e = grn[grn.TF.isin(TFS) & grn.TG.isin(de.index[de.padj < 0.05])].copy()
    idx = pd.MultiIndex.from_frame(e[['enhancer', 'TG']])
    e['eclare'] = rec_e.reindex(idx).fillna(0).values; e['random'] = rec_r.reindex(idx).fillna(0).values
    R = e.groupby(['TF', 'TG'])[['eclare', 'random']].max().astype(int)
    R.to_csv(os.path.join(out, f'recurrence{sfx}.csv'))
    na, nr = len(arms), len(rnd)
    H = pd.DataFrame({c: R[c].value_counts().reindex(range(max(na, nr) + 1), fill_value=0) for c in ['eclare', 'random']})

    ## figure
    nl = len(lfcs)
    wide = len(ks) > 4  # 2026-12-03 layout (5 support levels): wider heatmaps, key column with a horizontal colour bar, line style per level
    cmap = plt.get_cmap('Blues_r')
    if wide:
        fig = plt.figure(figsize=(7.2, 5.4))
        outer = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.55)
        top = outer[0].subgridspec(1, nl + 1, width_ratios=[1] * nl + [0.62], wspace=0.1)
        bot = outer[1].subgridspec(1, 2, width_ratios=[1.05, 1], wspace=0.28)
        top_ax, b_spec, c_spec = (lambda j: top[0, j]), bot[0, 0], bot[0, 1]
    else:
        fig = plt.figure(figsize=(7.2, 4.9))
        gs = fig.add_gridspec(2, nl + 1, height_ratios=[1, 1], hspace=0.65, wspace=0.55)
        top_ax, b_spec, c_spec = (lambda j: gs[0, j]), (gs[1, 0:2] if nl + 1 >= 4 else gs[1, 0]), (gs[1, 2:4] if nl + 1 >= 4 else gs[1, 1])
    ## (a): one heatmap per fold-change cutoff, cell text = hub ranks; colour = rank of the first hub or largest hub rank (--colour)
    for j, lfc in enumerate(lfcs):
        ax = fig.add_subplot(top_ax(j))
        if j == 0:
            ax_a = ax
        d = G[G.lfc == lfc]
        Z = d.pivot(index='q', columns='k', values='_col').loc[qs, ks]
        ax.imshow(Z.values, cmap=cmap, vmin=1, vmax=8, aspect='auto')
        for a_, q in enumerate(qs):
            for b_, k in enumerate(ks):
                r = d[(d.q == q) & (d.k == k)].iloc[0]
                txt = '/'.join('–' if np.isnan(r[c]) else str(int(r[c])) for c in rcols)
                dark = r['_col'] <= 3 if not np.isnan(r['_col']) else False
                ax.text(b_, a_, txt, ha='center', va='center', fontsize=5.6 if not wide else 5.5, color='white' if dark else '#0b0b0b')
        if a.mark is not None and np.isclose(lfc, a.mark[2]) and a.mark[0] in qs and int(a.mark[1]) in ks:
            ax.add_patch(Rectangle((ks.index(int(a.mark[1])) - 0.5, qs.index(a.mark[0]) - 0.5), 1, 1, fill=False, ec=MARKC, lw=1.6,
                                   zorder=4, clip_on=False))
        ax.set_xticks(range(len(ks))); ax.set_xticklabels([(f'{k}' if k == ks[-1] == na else f'≥{k}') for k in ks])
        ax.set_yticks(range(len(qs))); ax.set_yticklabels([f'{q:g}' for q in qs] if j == 0 else [])
        ax.set_xlabel(f'students supporting (of {na})')
        if j == 0:
            ax.set_ylabel('link threshold\n(percentile, random pairing)')
        ax.set_title(f'TF |log2FC| ≥ {lfc:g}', fontsize=7, loc='left')
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    cax = fig.add_subplot(top_ax(nl)); cax.axis('off')
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(1, 8))
    key = 'cell text:\nhub rank of\n' + ' / '.join(hubs) + '\n(– = not in network)'
    if wide:  # key text on top, horizontal colour bar below
        if a.mark is not None:
            key += '\n\noutlined: Fig. 3E rule'
        cax.text(0.08, 1.0, key, fontsize=6, va='top', ha='left', transform=cax.transAxes)
        bax = cax.inset_axes([0.08, 0.2, 0.84, 0.06])
        cb = fig.colorbar(sm, cax=bax, orientation='horizontal', ticks=range(1, 9))
        cb.set_label(f'{hubs[0]} hub rank (cell colour)' if a.colour == 'first' else 'cell colour: largest of\nthe three hub ranks', fontsize=6)
        cb.ax.tick_params(labelsize=5.5, length=2); cb.outline.set_linewidth(0.4)
    else:
        cb = fig.colorbar(sm, ax=cax, location='left', fraction=0.12, shrink=0.9, pad=0.0)
        cb.set_label(f'{hubs[0]} hub rank (cell colour)' if a.colour == 'first' else 'largest of the hub ranks\n(cell colour)', fontsize=6)
        cb.ax.tick_params(labelsize=5.5)
        if a.mark is not None:
            key += '\n\noutlined: Fig. 3E'
        cax.text(0.35, 0.5, key, fontsize=6, va='center', transform=cax.transAxes)

    ## (b) supported links vs random, |log2FC| >= 1 grid of thresholds, one line per support level (line style), colour = pairing
    ax = fig.add_subplot(b_spec)
    d = G[G.lfc == 1.0]
    xs = np.arange(len(qs))
    if wide:  # dotted (any 1 student) -> solid (all students)
        STY = dict(zip(ks, [(0, (1, 1.3)), (0, (4, 1.5, 1, 1.5)), (0, (2.2, 1.4)), (0, (6, 2)), '-'][-len(ks):]))
    else:  # 2026-11-28 style
        STY = dict(zip(ks, ['-', '--', '-.', ':']))
    lab = lambda k: f'{k} of {na}' if (wide and k == na) else (f'≥{k}' if wide else f'≥{k} of 5')
    ymax = 0
    for k in ks:
        dk = d[d.k == k].set_index('q').loc[qs]
        for col, c in [('links', ECL), ('links_random', RNDC)]:
            y = dk[col].values.astype(float); ymax = max(ymax, y.max())
            ax.plot(xs, np.where(y > 0, y, 0.5), ls=STY[k], color=c, lw=1.2, zorder=2)
            ax.scatter(xs[y > 0], y[y > 0], s=10, color=c, zorder=3)
            ax.scatter(xs[y == 0], np.full((y == 0).sum(), 0.5), s=10, facecolors='white', edgecolors=c, linewidths=0.9, zorder=3)
    if a.mark is not None and np.isclose(a.mark[2], 1.0) and a.mark[0] in qs and int(a.mark[1]) in ks:
        ym = d[(d.q == a.mark[0]) & (d.k == int(a.mark[1]))].links.iloc[0]
        ax.scatter([qs.index(a.mark[0])], [max(ym, 0.5)], s=60, facecolors='none', edgecolors=MARKC, linewidths=1.3, zorder=4)
    top_y = max(6000, 2.0 * ymax)
    ax.set_yscale('log'); ax.set_ylim(0.35, top_y)
    yt = [0.5] + [10 ** i for i in range(int(np.log10(top_y)) + 1)]
    ax.set_yticks(yt); ax.set_yticklabels(['0'] + [f'{int(v)}' for v in yt[1:]]); ax.minorticks_off()
    ax.set_xticks(xs); ax.set_xticklabels([f'{q:g}' for q in qs])
    ax.set_xlabel('link threshold (percentile of |r| under random pairing)'); ax.set_ylabel('supported enhancer–target links')
    if not wide:
        hs = [Line2D([], [], color=ECL, lw=2, label='ECLARE pairings'), Line2D([], [], color=RNDC, lw=2, label='random pairings')]
        hs += [Line2D([], [], color='#52514e', ls=STY[k], lw=1.2, label=lab(k)) for k in ks]
        ax.legend(handles=hs, fontsize=5.5, ncol=3, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.3))
    else:
        hs = [Line2D([], [], color=ECL, lw=2, label=f'ECLARE pairings ({na} students)'), Line2D([], [], color=RNDC, lw=2, label=f'random pairings ({nr})')]
        l1 = ax.legend(handles=hs, fontsize=6, ncol=2, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.24), handlelength=2.2)
        ax.add_artist(l1)
        hs = [Line2D([], [], color='#52514e', ls=STY[k], lw=1.2, label=lab(k)) for k in ks]
        ax.legend(handles=hs, fontsize=6, ncol=len(ks), frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.33), handlelength=2.6,
                  columnspacing=1.2, title='pairings required to support a link', title_fontsize=6)
    ax.text(-0.12, 1.08, 'B', transform=ax.transAxes, fontsize=9, fontweight='bold')

    ## (c) recurrence
    ax = fig.add_subplot(c_spec)
    x = np.arange(1, max(na, nr) + 1); w = 0.38
    ax.bar(x - w / 2, H.loc[1:, 'eclare'], w, color=ECL, label=f'ECLARE pairings ({na} students)')
    ax.bar(x + w / 2, H.loc[1:, 'random'], w, color=RNDC, label=f'random pairings ({nr})')
    for xi, (ve, vr) in zip(x, H.loc[1:, ['eclare', 'random']].values):
        ax.text(xi - w / 2, ve, str(int(ve)), ha='center', va='bottom', fontsize=5.5)
        ax.text(xi + w / 2, vr, str(int(vr)), ha='center', va='bottom', fontsize=5.5)
    ax.set_xticks(x)
    ax.set_xlabel(f'pairings supporting the edge (of {max(na, nr)}; same sign)' if wide else
                  f'pairings supporting the edge ({a.rec_q:g}th percentile, same sign)')
    ax.set_ylabel('candidate TF–target edges')
    ax.legend(fontsize=5.5, frameon=False, loc='upper right')
    ax.text(-0.12, 1.08, 'C', transform=ax.transAxes, fontsize=9, fontweight='bold')
    if wide:
        ax_a.text(-0.5, 1.1, 'A', transform=ax_a.transAxes, fontsize=9, fontweight='bold')
    else:
        fig.text(0.07, 0.96, 'A', fontsize=9, fontweight='bold')
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(out, f'grn_robustness{sfx}.{ext}'), dpi=300, bbox_inches='tight')
    pd.set_option('display.width', 250)
    print(G[G.lfc == 1.0][['q', 'k', 'thr', 'links', 'links_random', 'n_TF', 'n_edges', 'n_TG'] + rcols + ['top']].to_string(index=False))
    allh = hubs + [t for t in a.also if t not in hubs]
    print(G.groupby('lfc')[[f'{h}_rank' for h in allh]].agg(['min', 'max']).to_string())
    print('cells with hub rank <= 3 (of', len(G), '; per lfc of', len(qs) * len(ks), '):')
    print(pd.DataFrame({h: G.groupby('lfc')[f'{h}_rank'].apply(lambda s: int((s <= 3).sum())) for h in allh}).to_string())
    print('candidate edges', len(R), '(recurrence threshold', round(thr, 4), ')'); print(H.to_string())
    if a.k3_out:
        print('k3 network:', len(k3), 'edges,', k3.TG.nunique(), 'targets,', k3.TF.nunique(), 'TFs')
    print('written', out)


if __name__ == '__main__':
    main()
