"""
Supplementary Fig. (supfig:enrichr) regenerated (2026-11-28; GRN analysis): Brain.GMT (cortical) enrichment of the target genes prioritized by
sc-compReg (published run, arm P0, pooled over the 14 sex x cell-type groups) and of the same number of donor-level pyDESeq2 genes
(relabelled results, genes ranked by their smallest adjusted p over the groups), as in the submitted figure, with the genes expressed
(tested by pyDESeq2) in any group as background, as in the regenerated Fig. 3b. Left: the 15 top gene sets for sc-compReg; right: the
15 top gene sets for pyDESeq2; both columns shown for each gene set; star = adjusted p < 0.05.
  python supfig_enrichr.py -> $OUTPATH/downstream/mdd_enrichment/supfig_enrichr.{png,pdf,csv}
  python supfig_enrichr.py --arm H4B0pub -> same files with suffix _H4B0pub (2026-12-02: rebase of Fig. 3b-3d; default = published P0)
"""
import argparse
import os
import sys
import warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import setup_env
from mdd_enrichment import arm_groups, relabelled_deseq2, enrichr, MDD_DN
from eclare.post_hoc_utils import get_brain_gmt

plt.rcParams.update({'font.size': 7, 'pdf.fonttype': 42, 'axes.linewidth': 0.6})
TOPK = 15


def mlog10(r):
    s = r.set_index('Term')['Adjusted P-value']
    return -np.log10(s.clip(lower=1e-300))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', default='P0', help='sc-compReg arm (P0 = published outputs; e.g. H4B0pub = rebase arm)')
    arm = ap.parse_args().arm
    sfx = '' if arm == 'P0' else f'_{arm}'
    _, outpath, _ = setup_env()
    out = os.path.join(outpath, 'downstream', 'mdd_enrichment')
    gmt, _ = get_brain_gmt()
    de = relabelled_deseq2(outpath)
    sc = sorted(set().union(*[kept for _, kept, _ in arm_groups(outpath, arm)]))
    padj = pd.concat([d['padj'] for d in de.values()], axis=1).min(axis=1).dropna().sort_values()
    bg = padj.index
    sc = [g for g in sc if g in bg]  # same universe for both lists
    dq = list(padj.index[:len(sc)])
    print(f'sc-compReg genes {len(sc)}, pyDESeq2 genes {len(dq)} (max padj {padj.iloc[len(sc) - 1]:.3g}), background {len(bg)}, '
          f'shared {len(set(sc) & set(dq))}', flush=True)
    res = {'sc-compReg': enrichr(sc, gmt, background=bg), 'pyDESeq2': enrichr(dq, gmt, background=bg)}
    M = pd.DataFrame({k: mlog10(v) for k, v in res.items()}).fillna(0)
    M.sort_values('sc-compReg', ascending=False).to_csv(os.path.join(out, f'supfig_enrichr{sfx}.csv'))
    print(M.loc[[MDD_DN]] if MDD_DN in M.index else 'MDD-DN not tested')
    print('significant sets: ', (M > -np.log10(0.05)).sum().to_dict())

    tops = {k: M[k].sort_values(ascending=False).head(TOPK).index for k in M.columns}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.6), gridspec_kw=dict(wspace=2.6))
    for ax, (name, idx), letter in zip(axes, tops.items(), 'ab'):
        Z = M.loc[idx, ['sc-compReg', 'pyDESeq2']]
        im = ax.imshow(Z.values, cmap='viridis', vmin=0, vmax=5, aspect='auto')
        for (i, j), v in np.ndenumerate(Z.values):
            if v > -np.log10(0.05):
                ax.plot(j, i, marker='*', color='red', markersize=8, markeredgecolor='black', markeredgewidth=0.6)
        ax.set_xticks([0, 1]); ax.set_xticklabels(Z.columns, rotation=30, ha='right')
        ax.set_yticks(range(len(idx))); ax.set_yticklabels(idx, fontsize=6)
        for lab in ax.get_yticklabels():
            if lab.get_text() == MDD_DN:
                lab.set_fontweight('bold')
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.text(-0.25, 1.02, letter.upper(), transform=ax.transAxes, fontsize=9, fontweight='bold', ha='right')
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label('$-\\log_{10}$(adjusted p)', fontsize=7); cb.ax.tick_params(labelsize=6)
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(out, f'supfig_enrichr{sfx}.{ext}'), dpi=300, bbox_inches='tight')
    print('written', out)


if __name__ == '__main__':
    main()
