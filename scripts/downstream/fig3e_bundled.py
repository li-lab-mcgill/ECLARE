"""
Fig. 3e with force-directed edge bundling (datashader hammer_bundle, as for the submitted Fig. 3e; user request 2026-11-23).
Same layout, colours and legend as fig3e_networks.py; edges drawn as bundled strands. Networks:
  core         edges in all 4 pairing rules (compare_4t/network_core_all_rules.csv; current main candidate)
  loso         full LOSO network, link in >= 3/5 seeds (compare_4t/network_loso.csv)
  loso_k4      LOSO network, link in >= 4/5 seeds (stricter seed recurrence; same link threshold), rebuilt with fig3e_substitute.build
  loso_k4 variants: fig3e_loso_k4_swap_bw{0.15,0.3}_r{0.55,0.35} (ASCL1 <-> JUND swapped, inner-ring radius)
  python fig3e_bundled.py [--decay 0.25 --bandwidth 0.15] -> $OUTPATH/downstream/mdd_grn/fig3e_substitute/bundled/fig3e_<net>_bundled.{png,pdf}
"""
import os
import sys
from argparse import ArgumentParser

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import fig3e_networks as F
import fig3e_substitute as S


def loso_k(k):
    de = pd.read_pickle(os.path.join(S.SUB, 'deseq2_female_ExN_relabelled.pkl')).dropna(subset=['padj'])
    grn = pd.read_pickle(os.path.join(S.R, 'P2', 'grn_filtered_index.pkl'))
    g = grn.drop_duplicates(['enhancer', 'TG']).copy()
    for c in ['TG_idx_in_data', 'enhancer_idx_in_data']:
        g[c] = g[c].astype(int)
    ntg = grn.groupby('TF').TG.nunique()
    arms, rnd = [f'N4l{i}' for i in range(5)], [f'C{i}' for i in range(5)]
    M = pd.concat([S.links(x, g) for x in arms + rnd], axis=1)
    return S.build(M, arms, rnd, de, grn, ntg, k=k)[3][['TF', 'TG']].reset_index(drop=True)


def main():
    p = ArgumentParser()
    p.add_argument('--decay', type=float, default=0.25)
    p.add_argument('--bandwidth', type=float, default=0.15)
    p.add_argument('--only_variant', nargs=2, metavar=('BANDWIDTH', 'R_TF'), default=None,
                   help='render only the swapped loso_k4 panel at this bandwidth ("none" = straight edges) and inner radius')
    p.add_argument('--lw', type=float, default=0.9, help='bundled edge width (0.9 = default look; thicker for reading edge colours)')
    p.add_argument('--alpha', type=float, default=0.6)
    p.add_argument('--tg_order', default=None, help='comma-separated outer-ring order, counter-clockwise from the top; suffix _manual')
    p.add_argument('--other_color', default=None, help='edge / outline colour of the "other TF" family (e.g. #b85400 burnt orange; suffix _orange)')
    a = p.parse_args()
    if a.other_color:
        F.ECOL['other'] = a.other_color
    thick = '' if a.lw == 0.9 else f'_lw{a.lw}'
    C = os.path.join(F.SUB, 'compare_4t'); out = os.path.join(F.SUB, 'bundled'); os.makedirs(out, exist_ok=True)
    lfc = pd.read_pickle(os.path.join(F.SUB, 'deseq2_female_ExN_relabelled.pkl')).dropna(subset=['padj']).log2FoldChange
    nets = {'loso_k4': loso_k(4)} if a.only_variant else {'core': pd.read_csv(os.path.join(C, 'network_core_all_rules.csv')),
            'loso': pd.read_csv(os.path.join(C, 'network_loso.csv')),
            'loso_k4': loso_k(4)}
    nets['loso_k4'].to_csv(os.path.join(out, 'network_loso_k4.csv'), index=False)
    for name, net in ({} if a.only_variant else nets).items():
        big = net.TG.nunique() > 30
        fig = plt.figure(figsize=(6.6, 5.2) if big else (5.4, 4.2), facecolor=F.BG)
        ax = fig.add_axes([0.0, 0.0, 0.78 if big else 0.76, 1.0])
        F.draw(ax, net, lfc, {}, 1, const_width=True, bundle=dict(decay=a.decay, initial_bandwidth=a.bandwidth))
        F.legend(fig, ax, 1, const_width=True)
        for ext in ['png', 'pdf']:
            fig.savefig(os.path.join(out, f'fig3e_{name}_bundled.{ext}'), dpi=300, bbox_inches='tight', facecolor=F.BG)
        plt.close(fig)
        print(f'{name}: {net.TF.nunique()} TFs, {net.TG.nunique()} targets, {len(net)} edges')
    ## loso_k4 variants (user 2026-11-23): ASCL1 and JUND swapped; bandwidth 0.15 / 0.3; inner ring at radius 0.55 / 0.35
    net = nets['loso_k4']
    o, _, _ = F.best_order(net)
    o = [{'ASCL1': 'JUND', 'JUND': 'ASCL1'}.get(t, t) for t in o]
    r0 = F.R_TF
    combos = [(bw, r) for bw in [0.15, 0.3] for r in [0.55, 0.35]]
    if a.only_variant:
        combos = [(None if a.only_variant[0] == 'none' else float(a.only_variant[0]), float(a.only_variant[1]))]
    for bw, r_tf in combos:
        if True:
            F.R_TF = r_tf
            fig = plt.figure(figsize=(5.4, 4.2), facecolor=F.BG); ax = fig.add_axes([0.0, 0.0, 0.76, 1.0])
            _, _, nc = F.draw(ax, net, lfc, {}, 1, const_width=True, tf_order=o, bundle=dict(decay=0.25, initial_bandwidth=bw) if bw else None,
                              bundle_lw=a.lw, bundle_alpha=a.alpha, tg_order=a.tg_order.split(',') if a.tg_order else None)
            F.legend(fig, ax, 1, const_width=True)
            for ext in ['png', 'pdf']:
                fig.savefig(os.path.join(out, f'fig3e_loso_k4_swap_{"bw" + str(bw) if bw else "straight"}_r{r_tf}{thick}{"_manual" if a.tg_order else ""}{"_orange" if a.other_color else ""}.{ext}'), dpi=300, bbox_inches='tight', facecolor=F.BG)
            plt.close(fig)
            print(f'loso_k4 swap bw {bw} inner radius {r_tf}: {nc} crossings (straight-line count)')
    F.R_TF = r0


if __name__ == '__main__':
    main()
