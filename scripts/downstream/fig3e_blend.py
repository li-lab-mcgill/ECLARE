"""
Fig. 3e edge-colour legibility test : can one tell, at a target gene, that edges of different TF families
arrive, when bundling merges strands? Same network, ring order and bundling (decay 0.25, bandwidth 0.15, inner ring 0.42) as
fig3e_loso_k4_swap_bw0.15_r0.42_lw1.8_manual_orange; variants:
  A_transparent   current colours, thicker (3 pt) and more transparent (alpha 0.45) strands, normal compositing
  B_multiply_<cmap>  "paint" palette (blue / red / dark yellow), each family drawn on its own layer and the layers multiplied (like stacked
                  transparencies on white), so overlaps give a distinct mixed colour: blue+yellow = green, red+yellow = orange,
                  blue+red = purple; legend shows the mixes (as composited); node fold change in PRGn or BrBG (no blue / red)
  C_family        current colours, edges bundled within each TF family only (strands of different families never share a trunk)
  --net <csv> --tag <name> [--scale f]: any TF-TG network (e.g. bundled/network_H4L_k4.csv); target ring ordered by the circular mean
  angle of each target's TFs (unless the network's targets are exactly ORD); canvas scaled by f; outputs fig3e_blend_<tag>_B_multiply_*.
  2026-12-02 (canvas note fig3e-r3): with --net, the TF ring keeps every TF family contiguous (JUND beside the other AP-1 TFs; the
  hard-coded ASCL1/JUND swap was tuned for network_loso_k4 and is now applied only to it) and TF and target orders minimise
  crossings + ORDER_W x total angular edge length of straight TF-target segments (bundling merges strands, so raw crossings over-count and
  favour orders with long strands across the ring; W = 2 and 4 give the same 61-edge layout), targets refined by adjacent swaps, then
  insertion moves; see family_order. Edge
  palette for overlap contrast: AP-1 magenta-pink, ASCL1 ochre (red + yellow overlaps were only OKLab dE 12 from red; now >= 20).
  python fig3e_blend.py -> $OUTPATH/downstream/mdd_grn/fig3e_substitute/bundled/fig3e_blend_{A_transparent,B_multiply_bluered,B_multiply_PRGn,C_family} [--only_b]; --straight -> B_multiply_straight_{bluered,PRGn}.{png,pdf}
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
import fig3e_networks as F

ORD = ('ASPHD2,DGKQ,HSPBP1,MAST3,PDE4C,PTPRN2,ZFYVE28,CHGA,WASF1,DLGAP2,PCMT1,CADM3,STXBP6,PIN1,NUDT4,NPTX1,TMEM155,CLSTN2,VSTM2A,'
       'GNB1L,CXXC5,RYR2,CORO6,OLFM1,ADCY9,ASS1,SH2D1B,ST3GAL4,TMEM163,SDK2,CACNA2D3,RBFOX3,PCDH19').split(',')
BUNDLE = dict(decay=0.25, initial_bandwidth=0.15)
FIG, AX = (5.4, 4.2), [0.0, 0.0, 0.76, 1.0]
LIM = 1.5
## 2026-12-02: AP-1 #e8504a -> #e7298a, ASCL1 #d4a20a -> #a67411 (worst overlap-vs-parent dE 12 -> 20, ASCL1 strand contrast 1.9 -> 2.7)
PAINT = {'EGR': '#3d7fd9', 'AP-1': '#e7298a', 'other': '#a67411'}  # 2026-11-23: blue / red #e8504a / dark yellow #d4a20a
FAM_LABELS = {'EGR': 'EGR', 'AP-1': 'AP-1 (FOS / JUN)', 'other': 'ASCL1 (bHLH)'}
B_ALPHA = 0.75
## node fold-change colormaps that do not use the edge hues (blue / red / yellow): truncated ColorBrewer diverging maps
NODE_CMAPS = ['bluered', 'PRGn']  # bluered = the standard map of fig3e_networks (user preference 2026-11-23); BrBG dropped


def truncated(name, lo=0.12, hi=0.88):
    from matplotlib.colors import LinearSegmentedColormap
    cm = plt.get_cmap(name)
    return LinearSegmentedColormap.from_list(f'{name}_t', [cm(x) for x in np.linspace(lo, hi, 256)])


FAM_ORDER = None  # TF order from family_order() (set in main for --net networks)
ORDER_W = 3.0  # weight of the total angular edge length (radians) against the crossing count


class _Scorer:
    """(crossings, angular length) of straight TF -> target segments, numpy only (same crossing test as fig3e_networks.crossings;
    pairs of edges that share a node are ignored)"""
    def __init__(self, net, r_tf):
        self.tf, self.tg, self.r_tf = net.TF.values, net.TG.values, r_tf
        sh = (self.tf[:, None] == self.tf[None]) | (self.tg[:, None] == self.tg[None])
        I, J = np.triu_indices(len(net), 1); keep = ~sh[I, J]
        self.I, self.J = I[keep], J[keep]

    def __call__(self, ang, tgs):
        pos = {g: i for i, g in enumerate(tgs)}
        a0 = np.array([ang[t] for t in self.tf]); a1 = 2 * np.pi * np.array([pos[g] for g in self.tg]) / len(tgs) + np.pi / 2
        p0 = self.r_tf * np.stack([np.cos(a0), np.sin(a0)], 1); p1 = F.R_TG * np.stack([np.cos(a1), np.sin(a1)], 1)
        d = p1 - p0; A0, B0, D, E = p0[self.I], p0[self.J], d[self.I], d[self.J]
        cr = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        x = (cr(D, B0 - A0) * cr(D, B0 + E - A0) < 0) & (cr(E, A0 - B0) * cr(E, A0 + D - B0) < 0)
        L = np.abs(a0 - a1) % (2 * np.pi)
        return int(x.sum()), float(np.minimum(L, 2 * np.pi - L).sum())


def _refine(key, ang, tgs, insertion=False):
    """target ring order: adjacent swaps (as fig3e_networks.best_order), optionally insertion moves; key = (crossings, angular length)"""
    best = key(ang, tgs); improved = True
    while improved:
        improved = False
        moves = ([(i, (i + 1) % len(tgs), 'swap') for i in range(len(tgs))] +
                 ([(i, j, 'ins') for i in range(len(tgs)) for j in range(len(tgs)) if j != i] if insertion else []))
        for i, j, kind in moves:
            t2 = list(tgs)
            if kind == 'swap':
                t2[i], t2[j] = t2[j], t2[i]
            else:
                t2.insert(j, t2.pop(i))
            k2 = key(ang, t2)
            if k2 < best:
                tgs, best, improved = t2, k2, True
    return tgs, best


def family_order(net, r_tf=0.42, n_insert=40, tf_order=None):
    """TF ring order with each TF family contiguous (EGR block first, at the top) and the target ring order, minimising
    crossings + ORDER_W x angular length of straight TF-target segments at the drawn inner radius"""
    sc = _Scorer(net, r_tf)
    key = lambda ang, t: (lambda c: (c[0] + ORDER_W * c[1], c[0], c[1]))(sc(ang, t))
    fams = {}
    for t in sorted(net.TF.unique()):
        fams.setdefault(F.fam(t), []).append(t)
    names = sorted(fams, key=lambda f: (f != 'EGR', f))
    res = []
    orders = ([[t for b in blocks for t in b] for rest in itertools.permutations(names[1:])
               for blocks in itertools.product(*[itertools.permutations(fams[f]) for f in [names[0], *rest]])]
              if tf_order is None else [list(tf_order)])
    for o in orders:
        ang, tgs = F.place(net, o)
        tgs, k = _refine(key, ang, tgs)
        res.append((k, o, tgs))
    res.sort(key=lambda r: r[0])
    out = []
    for k, o, tgs in res[:n_insert]:
        ang = {t: 2 * np.pi * i / len(o) + np.pi / 2 for i, t in enumerate(o)}
        tgs, k = _refine(key, ang, tgs, insertion=True)
        out.append((k, o, tgs))
    k, o, tgs = min(out, key=lambda r: r[0])
    print(f'family_order: {len(res)} TF orders, best crossings {k[1]}, angular length {k[2]:.1f}; TFs {o}')
    return o, tgs


def layout(net):
    if FAM_ORDER is not None:
        o = list(FAM_ORDER)
    else:
        o, _, _ = F.best_order(net)  # depends on F.R_TF (crossing count)
        o = [{'ASCL1': 'JUND', 'JUND': 'ASCL1'}.get(t, t) for t in o]  # manual swap for network_loso_k4 
    pos = {t: tuple(F._xy(F.R_TF, 2 * np.pi * i / len(o) + np.pi / 2)) for i, t in enumerate(o)}
    pos.update({g: tuple(F._xy(F.R_TG, 2 * np.pi * i / len(ORD) + np.pi / 2)) for i, g in enumerate(ORD)})
    return o, pos


def base(net, lfc, o):
    """nodes, labels and legend from fig3e_networks.draw, edges removed"""
    fig = plt.figure(figsize=FIG, facecolor=F.BG); ax = fig.add_axes(AX)
    F.draw(ax, net, lfc, {}, 1, const_width=True, tf_order=o, tg_order=ORD)
    for l in list(ax.lines):
        l.remove()
    F.legend(fig, ax, 1, const_width=True)
    return fig, ax


def strands(ax, net, paths, colors, lw, alpha):
    for p, tf in zip(paths, net.TF):
        ax.plot(p[:, 0], p[:, 1], color=colors[F.fam(tf)], lw=lw, alpha=alpha, zorder=1, solid_capstyle='round')


def _arg(flag, default=None):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


TAG = _arg('--tag', '')


def auto_order(net, o):
    """targets sorted by the circular mean angle of their TFs on the inner ring (counter-clockwise from the top, as the ring)"""
    ang = {t: 2 * np.pi * i / len(o) for i, t in enumerate(o)}
    key = {}
    for g, d in net.groupby('TG'):
        a = np.array([ang[t] for t in d.TF])
        key[g] = (np.arctan2(np.sin(a).mean(), np.cos(a).mean()) % (2 * np.pi), -len(d), g)
    return sorted(key, key=key.get)


def save(fig, name):
    name = f'{TAG}_{name}' if TAG else name
    out = os.path.join(F.SUB, 'bundled')
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(out, f'fig3e_blend_{name}.{ext}'), dpi=300, bbox_inches='tight', facecolor=F.BG)
    plt.close(fig)


def multiply_layers(net, paths, colors, lw, alpha, size_in, dpi=300):
    """one raster per TF family (white background), multiplied together"""
    comp = None
    for fam in colors:
        f = plt.figure(figsize=(size_in, size_in), dpi=dpi, facecolor='white'); a = f.add_axes([0, 0, 1, 1])
        a.set_xlim(-LIM, LIM); a.set_ylim(-LIM, LIM); a.axis('off')
        for p, tf in zip(paths, net.TF):
            if F.fam(tf) == fam:
                a.plot(p[:, 0], p[:, 1], color=colors[fam], lw=lw, alpha=alpha, solid_capstyle='round')
        f.canvas.draw()
        img = np.asarray(f.canvas.buffer_rgba())[..., :3].astype(float) / 255
        plt.close(f)
        comp = img if comp is None else comp * img
    return comp


def main():
    lfc = pd.read_pickle(os.path.join(F.SUB, 'deseq2_female_ExN_relabelled.pkl')).dropna(subset=['padj']).log2FoldChange
    global ORD, FIG, FAM_ORDER
    net = pd.read_csv(_arg('--net', os.path.join(F.SUB, 'bundled', 'network_loso_k4.csv')))
    if set(net.TG) != set(ORD):
        if '--auto_order' in sys.argv:  # before 2026-12-02: crossing-search TF order with the ASCL1/JUND swap, circular-mean targets
            o0, _, _ = F.best_order(net); o0 = [{'ASCL1': 'JUND', 'JUND': 'ASCL1'}.get(t, t) for t in o0]
            ORD = auto_order(net, o0)
        else:
            tfo = _arg('--tf_order')  # comma-separated TF ring order (counter-clockwise from the top); targets still optimised
            FAM_ORDER, ORD = family_order(net, tf_order=tfo.split(',') if tfo else None)
    ## 2026-12-03 (canvas note fig3e-r4): swap the ring positions of target pairs, e.g. --swap_tg GLB1L3,RBFOX3 (several pairs: A,B;C,D)
    ORD = list(ORD)
    for pair in filter(None, (_arg('--swap_tg') or '').split(';')):
        x, y = pair.split(',')
        if x in ORD and y in ORD:
            i, j = ORD.index(x), ORD.index(y); ORD[i], ORD[j] = ORD[j], ORD[i]
            print('swapped targets', x, y)
    sc_ = float(_arg('--scale', 1.0)); FIG = (FIG[0] * sc_, FIG[1] * sc_)
    o, _ = layout(net)  # TF order as in fig3e_bundled.py: searched with the default inner radius (0.55), then the ring is pulled in
    F.R_TF = 0.42
    _, pos = layout(net)
    pos.update({t: tuple(F._xy(F.R_TF, 2 * np.pi * i / len(o) + np.pi / 2)) for i, t in enumerate(o)})
    straight = '--straight' in sys.argv  # straight edges (same palette, multiply blending, node maps); implies --only_b
    if straight:
        paths = [np.array([pos[t], pos[g]]) for t, g in zip(net.TF, net.TG)]
    else:
        paths = F.bundled_paths(net, pos, **BUNDLE)
    ecol0 = dict(F.ECOL); ecol0['other'] = '#b85400'

    only_b = '--only_b' in sys.argv or straight
    ## A: transparent, thick, current colours
    F.ECOL.update(ecol0)
    if not only_b:
        fig, ax = base(net, lfc, o)
        strands(ax, net, paths, F.ECOL, 3.0, 0.45)
        save(fig, 'A_transparent')

    if not only_b:
        ## C: bundled within family only
        fpaths = [None] * len(net)
        for fam in set(map(F.fam, net.TF)):
            idx = [i for i, t in enumerate(net.TF) if F.fam(t) == fam]
            sub = net.iloc[idx].reset_index(drop=True)
            for i, p in zip(idx, F.bundled_paths(sub, pos, **BUNDLE)):
                fpaths[i] = p
        fig, ax = base(net, lfc, o)
        strands(ax, net, fpaths, F.ECOL, 2.2, 0.7)
        save(fig, 'C_family')

    ## B: multiply blending, paint palette; node colours from a diverging map without the edge hues
    F.ECOL.update(PAINT)
    size_in = FIG[0] * AX[2]  # data square of the network axes (equal aspect, +-1.5 in x and y)
    comp = multiply_layers(net, paths, PAINT, 3.0, B_ALPHA, size_in)
    ## legend swatches = what one strand of each family looks like after compositing (alpha over white), and their products
    strand = {k: 1 - B_ALPHA * (1 - np.array(to_rgb(v))) for k, v in PAINT.items()}
    cmap0 = F.CMAP
    for cname in NODE_CMAPS:
        F.CMAP = cmap0 if cname == 'bluered' else truncated(cname)
        ## 2026-12-05 (PI meeting): white labels with a dark outline were hard to read on the purple TF nodes; PRGn labels are now plain
        ## black or white, whichever contrasts more with the node fill (WCAG switch at relative luminance 0.179), no outline.
        ## --tf_outline_labels restores the 2026-12-03 style (white, 1.0 pt dark outline).
        from matplotlib import patheffects
        if cname == 'bluered':
            F.TF_LABEL_COLOR, F.TF_LABEL_EFFECTS = '#0b0b0b', None   # user 2026-11-23: black on blue/red
        elif '--tf_outline_labels' in sys.argv:
            F.TF_LABEL_COLOR = 'white'
            F.TF_LABEL_EFFECTS = [patheffects.withStroke(linewidth=float(_arg('--tf_outline', 1.0)), foreground='#2b1d33')]
        else:
            F.TF_LABEL_COLOR, F.TF_LABEL_EFFECTS, F.TF_LABEL_LUM = None, None, 0.179
        fig = plt.figure(figsize=FIG, facecolor=F.BG); ax = fig.add_axes(AX)
        F.draw(ax, net, lfc, {}, 1, const_width=True, tf_order=o, tg_order=ORD)
        for l in list(ax.lines):
            l.remove()
        ax.imshow(comp, extent=(-LIM, LIM, -LIM, LIM), zorder=0.5, interpolation='bilinear')
        ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM)
        bb = ax.get_position()
        sm = plt.cm.ScalarMappable(cmap=F.CMAP, norm=F.NORM)
        cax = fig.add_axes([bb.x1 + 0.03, bb.y0 + 0.62 * bb.height, 0.018, 0.28 * bb.height])
        cb = fig.colorbar(sm, cax=cax)
        ## 2026-12-05 (PI meeting): horizontal title above the colour bar instead of a rotated axis label
        cax.set_title('log2 fold change\n(MDD vs control)', fontsize=6.5, color='#52514e', loc='left', pad=4, linespacing=1.1)
        cb.ax.tick_params(labelsize=6, length=2)
        nodes = [Line2D([0], [0], marker='D', ls='', mfc='#f0efec', mec='#52514e', ms=6, label='TF'),
                 Line2D([0], [0], marker='o', ls='', mfc='#f0efec', mec='#52514e', ms=6, label='target gene')]
        fam = [Line2D([0], [0], color=strand[k], lw=3, label=FAM_LABELS[k]) for k in ['EGR', 'AP-1', 'other']]
        kw = dict(loc='upper left', fontsize=6.5, frameon=False, handlelength=1.6, labelspacing=0.4, title_fontsize=6.5, alignment='left')
        l1 = fig.legend(handles=nodes, bbox_to_anchor=(bb.x1 + 0.01, bb.y0 + 0.57 * bb.height), **kw)
        l2 = fig.legend(handles=fam, title='edge colour: TF family', bbox_to_anchor=(bb.x1 + 0.01, bb.y0 + 0.45 * bb.height), **kw)
        save(fig, f'B_multiply_{"straight_" if straight else ""}{cname}')
    F.CMAP = cmap0
    F.TF_LABEL_COLOR = None
    F.TF_LABEL_EFFECTS = None
    F.TF_LABEL_LUM = 0.25
    F.ECOL.update(ecol0)
    print('written to', os.path.join(F.SUB, 'bundled'))


if __name__ == '__main__':
    main()
