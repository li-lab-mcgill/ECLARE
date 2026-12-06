"""
Draw the Fig. 3e substitute network (female ExN: DE TFs -> DE targets via brainSCOPE triplets with ECLARE-supported enhancer-gene
links; rules in fig3e_substitute.py) for each set of pairings. A set ("rule") = one way of pairing nuclei (published pairings, or
students trained with argmax / consensus / LOSO-weighted consensus OT, all with the same teachers), each with 5 pairings (5 independently
trained students); a link enters a set's network when it is supported in >= 3 of its 5 pairings.

Layout (revised 2026-11-22 after the user's canvas notes): TFs on an inner ring, targets on an outer ring; the TF order is the circular
order (over all orders, first TF fixed) that, with each target placed at the circular mean angle of its TFs, gives the fewest edge
crossings, then targets are refined by adjacent swaps; node colour = donor-level log2FC; no title stamps (counts go to caption / text).

  main panel  --core: only the edges present in the networks of all sets (here: all 4 rules); nodes left without edges are dropped;
              every edge then has the same support, so edge width is constant and colour = TF family.
  SI          the full network of each set, edge width / opacity = number of sets (rules) whose network contains the edge.

  python fig3e_networks.py --compare_dir $OUTPATH/downstream/mdd_grn/fig3e_substitute/compare_4t --sets original argmax consensus loso
Outputs: <compare_dir>/fig3e_<set>.png (full network of the set; fig3e_loso.png = main panel = core network when --core_as_main),
         fig3e_<set>_all_edges_si.png, fig3e_core_all_rules.{png,pdf}, fig3e_sets.png (one panel per set, SI)
"""
import os
import itertools
from argparse import ArgumentParser

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

plt.rcParams.update({'pdf.fonttype': 42})
OUTPATH = os.environ['OUTPATH']
SUB = os.path.join(OUTPATH, 'downstream', 'mdd_grn', 'fig3e_substitute')
TITLES = {'original': 'Original pairings', 'argmax': 'Argmax OT', 'consensus': 'Consensus OT', 'loso': 'Consensus OT, LOSO weights',
          'cleancons': 'Dropout + clean MMD, consensus OT', 'cleanloso': 'Dropout + clean MMD, LOSO consensus OT'}
fam = lambda t: 'EGR' if t.startswith('EGR') else ('AP-1' if t in ('FOS', 'FOSB', 'JUN', 'JUNB', 'JUND') else 'other')
ECOL = {'EGR': '#1baf7a', 'AP-1': '#6250d6', 'other': '#8a8984'}
CMAP = LinearSegmentedColormap.from_list('div', ['#2a78d6', '#f0efec', '#e34948']); NORM = TwoSlopeNorm(0, -2.2, 2.2)
BG = '#ffffff'
TF_LABEL_EFFECTS = None  # e.g. [patheffects.withStroke(linewidth=1.6, foreground='#2b1d33')] for an outlined label
TF_LABEL_COLOR = None  # None = white on dark fills, dark otherwise; or a fixed colour for every TF label
TF_LABEL_LUM = 0.25  # relative-luminance switch of the automatic label colour (white below, dark above)
R_TF, R_TG = 0.55, 1.0


def _xy(r, a):
    return np.stack([r * np.cos(a), r * np.sin(a)], -1)


def crossings(p0, p1, share):
    """number of properly crossing segment pairs (p0[i] -> p1[i]); pairs sharing a node are ignored"""
    d = p1 - p0
    cr = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    A0, B0, D = p0[:, None], p0[None], d[:, None]
    E = d[None]
    o1 = cr(D, B0 - A0); o2 = cr(D, (B0 + E) - A0)
    o3 = cr(E, A0 - B0); o4 = cr(E, (A0 + D) - B0)
    x = (o1 * o2 < 0) & (o3 * o4 < 0) & ~share
    return int(np.triu(x, 1).sum())


def place(net, tf_order):
    """TF angles from the order; targets at the circular mean angle of their TFs, spread evenly on the outer ring"""
    ang = {t: 2 * np.pi * i / len(tf_order) + np.pi / 2 for i, t in enumerate(tf_order)}
    bary = net.groupby('TG').TF.apply(lambda s: np.angle(np.mean([np.exp(1j * ang[t]) for t in s])))
    # tie-break targets with the same TF set by name, sort by angle measured from the first TF
    key = ((bary - np.pi / 2 + np.pi / len(tf_order)) % (2 * np.pi))
    tgs = sorted(key.index, key=lambda g: (round(key[g], 6), g))
    return ang, tgs


def score(net, ang, tgs):
    tga = {g: 2 * np.pi * i / len(tgs) + np.pi / 2 for i, g in enumerate(tgs)}
    p0 = _xy(R_TF, net.TF.map(ang).values); p1 = _xy(R_TG, net.TG.map(tga).values)
    share = (net.TF.values[:, None] == net.TF.values[None]) | (net.TG.values[:, None] == net.TG.values[None])
    return crossings(p0, p1, share)


_CACHE = {}


def best_order(net, tf_fixed=None):
    """search all circular TF orders (first TF fixed, reflections skipped), then refine target order by adjacent swaps (cached)"""
    key = (tuple(sorted(zip(net.TF, net.TG))), tuple(tf_fixed) if tf_fixed is not None else None)
    if key not in _CACHE:
        _CACHE[key] = _best_order(net, tf_fixed)
    return _CACHE[key]


def _best_order(net, tf_fixed=None):
    tfs = sorted(net.TF.unique(), key=lambda t: (not t.startswith('EGR'), t))
    if tf_fixed is not None:
        cands = [[t for t in tf_fixed if t in set(tfs)]]
    else:
        cands = ([tfs[0]] + list(p) for p in itertools.permutations(tfs[1:]) if len(tfs) < 3 or p[0] < p[-1])
    best = (np.inf, None, None)
    for o in cands:
        ang, tgs = place(net, o)
        c = score(net, ang, tgs)
        if c < best[0]:
            best = (c, list(o), tgs)
    c, o, tgs = best
    ang = {t: 2 * np.pi * i / len(o) + np.pi / 2 for i, t in enumerate(o)}
    improved = True
    while improved:
        improved = False
        for i in range(len(tgs)):
            j = (i + 1) % len(tgs)
            t2 = list(tgs); t2[i], t2[j] = t2[j], t2[i]
            c2 = score(net, ang, t2)
            if c2 < c:
                tgs, c, improved = t2, c2, True
    return o, tgs, c


def bundled_paths(net, pos, decay=0.25, initial_bandwidth=0.15, iterations=4, **kw):
    """force-directed edge bundling (datashader hammer_bundle, as for the submitted Fig. 3e); one (n, 2) path per row of net,
    smoothed with a short moving average so strands stay curved rather than kinked"""
    from datashader.bundling import hammer_bundle
    names = list(dict.fromkeys(list(net.TF) + list(net.TG)))
    idx = {n: i for i, n in enumerate(names)}
    nodes = pd.DataFrame({'x': [pos[n][0] for n in names], 'y': [pos[n][1] for n in names]})
    edges = pd.DataFrame({'source': [idx[t] for t in net.TF], 'target': [idx[g] for g in net.TG]})
    b = hammer_bundle(nodes, edges, decay=decay, initial_bandwidth=initial_bandwidth, iterations=iterations, **kw)
    xy = b[['x', 'y']].values
    cut = np.flatnonzero(np.isnan(xy[:, 0]))
    out, start = [], 0
    for c in list(cut) + [len(xy)]:
        seg = xy[start:c]; start = c + 1
        if len(seg):
            if len(seg) > 5:
                k = 5; pad = np.vstack([np.repeat(seg[:1], k // 2, 0), seg, np.repeat(seg[-1:], k // 2, 0)])
                seg = np.column_stack([np.convolve(pad[:, j], np.ones(k) / k, 'valid') for j in range(2)])
            out.append(seg)
    assert len(out) == len(net), (len(out), len(net))
    ## hammer_bundle may return a path from target to source; orient every path TF -> TG
    for i, (t, g) in enumerate(zip(net.TF, net.TG)):
        if np.hypot(*(out[i][0] - pos[t])) > np.hypot(*(out[i][-1] - pos[t])):
            out[i] = out[i][::-1]
    return out


def draw(ax, net, lfc, support, n_sets, title=None, small=False, tf_order=None, const_width=False, bundle=None, bundle_lw=0.9, bundle_alpha=0.6,
         tg_order=None):
    o, tgs, ncross = best_order(net, tf_order)
    if tg_order is not None:  # manual outer-ring order (counter-clockwise from the top)
        assert sorted(tg_order) == sorted(tgs), set(tg_order) ^ set(tgs)
        tgs = list(tg_order)
    ang = {t: 2 * np.pi * i / len(o) + np.pi / 2 for i, t in enumerate(o)}
    pos = {t: tuple(_xy(R_TF, a)) for t, a in ang.items()}
    for i, g in enumerate(tgs):
        pos[g] = tuple(_xy(R_TG, 2 * np.pi * i / len(tgs) + np.pi / 2))
    paths = bundled_paths(net, pos, **bundle) if bundle else None
    for i, (_, r) in enumerate(net.iterrows()):
        k = n_sets if const_width else support.get((r.TF, r.TG), 1)
        (x0, y0), (x1, y1) = pos[r.TF], pos[r.TG]
        if paths is not None:  # bundled: thinner, more transparent strands (as in the submitted panel)
            lw = bundle_lw if const_width else 0.3 + 0.3 * k
            al = bundle_alpha if const_width else 0.15 + 0.55 * k / n_sets
            ax.plot(paths[i][:, 0], paths[i][:, 1], color=ECOL[fam(r.TF)], lw=lw, alpha=al, zorder=1, solid_capstyle='round')
            continue
        lw = 1.6 if const_width else 0.5 + 0.5 * k
        al = 0.75 if const_width else 0.2 + 0.65 * k / n_sets
        ax.plot([x0, x1], [y0, y1], color=ECOL[fam(r.TF)], lw=lw, alpha=al, zorder=1, solid_capstyle='round')
    fs = 6.5 if small else 7.5
    s_tg, s_tf = (110, 260) if small else (170, 360)
    for g in tgs:
        ax.scatter(*pos[g], s=s_tg, c=[CMAP(NORM(lfc.get(g, 0)))], edgecolors='#52514e', linewidths=0.6, zorder=2)
        x, y = pos[g]; a = np.arctan2(y, x)
        if len(tgs) > 30:  # crowded ring: radial labels
            deg = np.degrees(a); left = np.cos(a) < 0
            ax.text(1.09 * np.cos(a), 1.09 * np.sin(a), g, rotation=deg + 180 if left else deg, rotation_mode='anchor',
                    ha='right' if left else 'left', va='center', fontsize=fs - 0.5, color='#0b0b0b')
        else:
            ax.text(1.12 * np.cos(a), 1.12 * np.sin(a), g, ha='left' if np.cos(a) > 0.1 else ('right' if np.cos(a) < -0.1 else 'center'),
                    va='center' if abs(np.sin(a)) < 0.95 else ('bottom' if np.sin(a) > 0 else 'top'), fontsize=fs, color='#0b0b0b')
    for t in o:
        fill = CMAP(NORM(lfc.get(t, 0)))
        ax.scatter(*pos[t], s=s_tf, marker='D', c=[fill], edgecolors=ECOL[fam(t)], linewidths=1.6, zorder=3)
        ## no TF singled out in bold (user 2026-11-23); white label on dark fills (relative luminance < 0.25)
        lum = 0.2126 * fill[0] ** 2.2 + 0.7152 * fill[1] ** 2.2 + 0.0722 * fill[2] ** 2.2
        ax.text(*pos[t], t, ha='center', va='center', fontsize=fs - 1.5, color=TF_LABEL_COLOR or ('white' if lum < TF_LABEL_LUM else '#0b0b0b'), zorder=4,
                path_effects=TF_LABEL_EFFECTS)
    lim = 1.5
    ax.set_xlim(-lim, lim); ax.set_ylim(-1.32, 1.32) if len(tgs) <= 30 else ax.set_ylim(-lim, lim); ax.set_aspect('equal'); ax.axis('off')
    if title:
        ax.set_title(title, fontsize=9, color='#0b0b0b', loc='left')
    return o, tgs, ncross


def legend(fig, ax, n_sets, const_width=False, small=False, fam_labels=None, lw=2):
    """colour bar and legend in their own column right of the network axes (no overlap with labels)"""
    bb = ax.get_position()
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=NORM)
    cax = fig.add_axes([bb.x1 + 0.03, bb.y0 + 0.58 * bb.height, 0.018, 0.3 * bb.height])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label('log2 fold change\n(MDD vs control)', fontsize=6.5, color='#52514e'); cb.ax.tick_params(labelsize=6, length=2)
    h = [Line2D([0], [0], marker='D', ls='', mfc='#f0efec', mec='#52514e', ms=6, label='TF'),
         Line2D([0], [0], marker='o', ls='', mfc='#f0efec', mec='#52514e', ms=6, label='target gene'),
         *[Line2D([0], [0], color=ECOL[k], lw=lw, label=(fam_labels or {}).get(k, d))
           for k, d in [('EGR', 'EGR family'), ('AP-1', 'AP-1'), ('other', 'other TF')]]]
    if not const_width:
        h += [Line2D([0], [0], color='#52514e', lw=0.5 + 0.5 * n_sets, alpha=0.85, label=f'edge in all {n_sets} rules'),
              Line2D([0], [0], color='#52514e', lw=1.0, alpha=0.2 + 0.65 / n_sets, label='edge in 1 rule')]
    fig.legend(handles=h, loc='upper left', fontsize=6.5, frameon=False, bbox_to_anchor=(bb.x1 + 0.01, bb.y0 + 0.52 * bb.height),
               handlelength=1.6, labelspacing=0.4)


def main():
    p = ArgumentParser()
    p.add_argument('--compare_dir', default=os.path.join(SUB, 'compare'))
    p.add_argument('--sets', nargs='+', default=['original', 'argmax', 'consensus', 'loso'])
    p.add_argument('--note', default='', help='unused (kept for older calls; titles removed)')
    p.add_argument('--core_as_main', default='loso', help='write the core (all-rules) network to fig3e_<this>.png; "" = off')
    a = p.parse_args()
    de = pd.read_pickle(os.path.join(SUB, 'deseq2_female_ExN_relabelled.pkl')).dropna(subset=['padj'])
    lfc = de.log2FoldChange
    nets = {s: pd.read_csv(os.path.join(a.compare_dir, f'network_{s}.csv')) for s in a.sets}
    support = {}
    for n in nets.values():
        for k in zip(n.TF, n.TG):
            support[k] = support.get(k, 0) + 1
    ns = len(nets)
    ## core network: edges in every set's network (nodes without edges are dropped by construction)
    ref = nets[a.sets[-1]]
    core = ref[[support[k] == ns for k in zip(ref.TF, ref.TG)]].reset_index(drop=True)
    fig = plt.figure(figsize=(5.4, 4.2), facecolor=BG); ax = fig.add_axes([0.0, 0.0, 0.76, 1.0])
    o, tgs, nc = draw(ax, core, lfc, support, ns, const_width=True)
    legend(fig, ax, ns, const_width=True)
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(a.compare_dir, f'fig3e_core_all_rules.{ext}'), dpi=300, bbox_inches='tight', facecolor=BG)
        if a.core_as_main:
            fig.savefig(os.path.join(a.compare_dir, f'fig3e_{a.core_as_main}.{ext}'), dpi=300, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    vc = core.TF.value_counts()
    print(f'core (edges in all {ns} rules): {core.TF.nunique()} TFs, {core.TG.nunique()} targets, {len(core)} edges, '
          f'{nc} crossings; TF order {o}; degrees {vc.to_dict()}')
    pd.DataFrame(core[['TF', 'TG']]).to_csv(os.path.join(a.compare_dir, 'network_core_all_rules.csv'), index=False)
    ## full network per set (SI); one TF order for all sets (optimised on the union) so panels are comparable
    union = pd.DataFrame(list(support), columns=['TF', 'TG'])
    o_union, _, _ = best_order(union)
    for s, n in nets.items():
        fig = plt.figure(figsize=(6.6, 5.2), facecolor=BG); ax = fig.add_axes([0.0, 0.0, 0.78, 1.0])
        _, _, nc = draw(ax, n, lfc, support, ns, tf_order=o_union)
        legend(fig, ax, ns)
        name = f'fig3e_{s}_all_edges_si' if s == a.core_as_main else f'fig3e_{s}'
        fig.savefig(os.path.join(a.compare_dir, f'{name}.png'), dpi=200, bbox_inches='tight', facecolor=BG); plt.close(fig)
        print(f'{s}: {len(n)} edges, {n.TG.nunique()} targets, {nc} crossings')
    nc_ = 2 if ns > 1 else 1; nr = int(np.ceil(ns / nc_))
    W = 5.0 * nc_ + 1.4; H = 5.2 * nr
    fig = plt.figure(figsize=(W, H), facecolor=BG)
    axes = np.array([[fig.add_axes([c * 5.0 / W, 1 - (r + 1) / nr, 5.0 / W, 1 / nr * 0.95]) for c in range(nc_)] for r in range(nr)])
    for ax, (s, n) in zip(np.ravel(axes), nets.items()):
        draw(ax, n, lfc, support, ns, title=TITLES.get(s, s), small=True, tf_order=o_union)
    for ax in np.ravel(axes)[ns:]:
        ax.axis('off')
    legend(fig, np.ravel(axes)[nc_ - 1], ns, small=True)
    fig.savefig(os.path.join(a.compare_dir, 'fig3e_sets.png'), dpi=150, facecolor=BG, bbox_inches='tight'); plt.close(fig)
    rec = pd.Series(support).rename('n_rules').rename_axis(['TF', 'TG']).reset_index().sort_values('n_rules', ascending=False)
    rec.to_csv(os.path.join(a.compare_dir, 'edge_recurrence_across_rules.csv'), index=False)
    print('edges in all rules:', int((rec.n_rules == ns).sum()), '/', len(rec), '| written to', a.compare_dir)


if __name__ == '__main__':
    main()
