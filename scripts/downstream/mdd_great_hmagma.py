"""
GREAT and H-MAGMA on the Fig. 3 consensus sc-compReg targets (S8-S9; 2026-12-03). Same analyses as the submitted SI
(supfig:great, supfig:hmagma; scripts/rGREAT_analysis.R and post_hoc_utils.run_magma), re-run on the adopted consensus arm (default
consh4c: corrected settings, targets retained in >= 8 of 15 runs of the five Fig. 3 students).

  regions (GREAT)  per sex x cell type, the unique enhancers linked to a consensus target in the sc-compReg networks (grn_filtered) of the
                   runs in which that target was retained (union over the 15 runs); as published, one BED of unique enhancers per group
  gene sets (MAGMA) per sex x cell type, the consensus targets (symbols -> Ensembl through GENCODE v48 gene names, all matching ids)

  python mdd_great_hmagma.py --stage prep  [--arm consh4c]   -> $OUTPATH/downstream/mdd_great/<arm>/beds/*.bed, mdd_hmagma/<arm>/sets.txt
  python mdd_great_hmagma.py --stage magma [--arm consh4c]   -> mdd_hmagma/<arm>/magma.gsa.out (+ .gsa.self.out), hmagma.csv
  Rscript mdd_great.R <bed_dir> <gmt> <out_dir>               -> mdd_great/<arm>/csv/<group>.csv
  python mdd_great_hmagma.py --stage plot  [--arm consh4c]   -> mdd_great/<arm>/supfig_great.{png,pdf,csv}, mdd_hmagma/<arm>/supfig_hmagma.{png,pdf}
H-MAGMA command as in run_magma (gene-level statistics data/MDD_H_MAGMA/mdd_h_magma.genes.raw: PGC/UKB MDD GWAS, Howard et al. 2019,
adult-brain Hi-C annotation; '--model self-contained correct=all'). The submitted figure read '<out>.gsa.out', i.e. the competitive test
(MAGMA writes the self-contained test to '.gsa.self.out'); both are kept here, the figure uses the competitive test as before.
"""
import os
import sys
import gzip
import argparse
import subprocess
import warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from common import setup_env
from mdd_data import SEXES, CELLTYPES

MDD_DN = 'ASTON_MAJOR_DEPRESSIVE_DISORDER_DN'
GROUPS = [f'{s}_{c}' for s in SEXES for c in CELLTYPES]


def gencode_symbol_map(datapath):
    m = {}
    with gzip.open(os.path.join(datapath, 'gencode.v48.annotation.gtf.gz'), 'rt') as f:
        for line in f:
            if line.startswith('#'):
                continue
            p = line.split('\t', 9)
            if p[2] != 'gene':
                continue
            a = p[8]
            gid = a.split('gene_id "', 1)[1].split('"', 1)[0]
            if gid.endswith('_PAR_Y'):
                continue
            name = a.split('gene_name "', 1)[1].split('"', 1)[0]
            m.setdefault(name, set()).add(gid.split('.')[0])
    return m


def prep(outpath, datapath, arm):
    from mdd_enrichment import arm_groups, CONSENSUS_SETS
    from fig3bcd_runs_eval import run_root
    runs, k = CONSENSUS_SETS[arm]
    bed_dir = os.path.join(outpath, 'downstream', 'mdd_great', arm, 'beds'); os.makedirs(bed_dir, exist_ok=True)
    mag_dir = os.path.join(outpath, 'downstream', 'mdd_hmagma', arm); os.makedirs(mag_dir, exist_ok=True)
    sym = gencode_symbol_map(datapath)
    rows, sets = [], []
    for g, kept, tested in arm_groups(outpath, arm):
        enh = set()
        for r in runs:
            path = os.path.join(run_root(outpath, r, g), 'groups', g, 'results.pkl')
            grn = pd.read_pickle(path)['grn_filtered']
            enh |= set(grn.loc[grn.TG.isin(kept), 'enhancer'])
        bed = pd.DataFrame([e.replace(':', '-').split('-') for e in sorted(enh)], columns=['chr', 'start', 'end'])
        bed[['start', 'end']] = bed[['start', 'end']].astype(int)
        bed.sort_values(['chr', 'start']).to_csv(os.path.join(bed_dir, f'{g}_peaks.bed'), sep='\t', header=False, index=False)
        ens = sorted({e for s in kept for e in sym.get(s, ())})
        unmapped = sorted(s for s in kept if s not in sym)
        if ens:
            sets.append(f'{g} ' + ' '.join(ens))
        rows.append(dict(group=g, n_targets=len(kept), n_tested=len(tested), n_regions=len(bed), n_ensembl=len(ens), n_unmapped=len(unmapped),
                         unmapped=';'.join(unmapped)))
        print(g, len(kept), len(bed), len(ens), flush=True)
    open(os.path.join(mag_dir, 'sets.txt'), 'w').write('\n'.join(sets) + '\n')
    pd.DataFrame(rows).to_csv(os.path.join(mag_dir, 'inputs.csv'), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(bed_dir, '..', 'inputs.csv'), index=False)


def read_gsa(path, header='VARIABLE'):
    with open(path) as f:
        skip = next(i for i, l in enumerate(f) if l.startswith(header))
    return pd.read_csv(path, sep=r'\s+', skiprows=skip)


def magma(outpath, datapath, arm, eclare_root):
    from glob import glob
    mag = glob(os.path.join(eclare_root, 'magma_v1.10*'))[0]
    d = os.path.join(outpath, 'downstream', 'mdd_hmagma', arm)
    raw = os.path.join(datapath, 'MDD_H_MAGMA', 'mdd_h_magma.genes.raw')
    cmd = f"{mag}/magma --gene-results {raw} --set-annot {d}/sets.txt --model self-contained correct=all --out {d}/magma"
    if not os.path.exists(f'{d}/magma.gsa.out'):
        subprocess.run(cmd, shell=True, check=True)
    comp = read_gsa(f'{d}/magma.gsa.out').rename(columns={'VARIABLE': 'group'})
    selfc = read_gsa(f'{d}/magma.gsa.self.out', 'GENE_SET').rename(columns={'GENE_SET': 'group'})
    df = comp[['group', 'NGENES', 'BETA', 'BETA_STD', 'SE', 'P']].merge(
        selfc[['group', 'MU', 'P']].rename(columns={'MU': 'MU_self', 'P': 'P_self'}), on='group', how='left')
    from statsmodels.stats.multitest import multipletests
    df['q_bh'] = multipletests(df.P, method='fdr_bh')[1]; df['bonferroni'] = (df.P * len(df)).clip(upper=1)
    df['q_bh_self'] = multipletests(df.P_self, method='fdr_bh')[1]
    df.to_csv(os.path.join(d, 'hmagma.csv'), index=False)
    print(df.round(4).to_string(index=False))


def plot(outpath, arm):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
    cts, sexes = list(CELLTYPES), list(SEXES)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from dotplot_keys import ns_dot, sig_legend

    W, H, RR = 0.33 * len(cts), 0.95, 1.3   # as Fig. 3b (fig3b_panel.py, 2026-12-03 layout)

    def canvas():
        fig = plt.figure(figsize=(W + RR, H))
        return fig, fig.add_axes([0.0, 0.0, W / (W + RR), 1.0])

    def side(fig, ax, mappable, cblabel, title):
        ax.legend(fontsize=5.5, frameon=False, loc='center left', bbox_to_anchor=(1.02, 0.5), title=title, title_fontsize=6,
                  labelspacing=0.55, handletextpad=0.3, borderaxespad=0.0)
        if mappable is not None:
            cax = fig.add_axes([(W + 0.55) / (W + RR), 0.08, 0.06 / (W + RR), 0.84])
            cb = fig.colorbar(mappable, cax=cax); cb.set_label(cblabel, fontsize=6); cb.ax.tick_params(labelsize=5.5, length=2, pad=1)

    def frame(ax):
        ax.set_xticks(range(len(cts))); ax.set_xticklabels(cts, fontsize=7)
        ax.set_yticks(range(len(sexes))); ax.set_yticklabels(sexes, fontsize=7); ax.tick_params(length=2, pad=1.5)
        ax.set_xlim(-0.6, len(cts) - 0.4); ax.set_ylim(-0.6, len(sexes) - 0.4); ax.grid(color='#ececec', linewidth=0.5); ax.set_axisbelow(True)

    ## GREAT: MDD-DN per group, as the submitted supfig:great (solid = Bonferroni over the 14 groups, hatched = nominal, blank = n.s.);
    ## colour = -log10 adjusted p (GREAT's BH over the gene sets of the GMT, as published), size = observed gene hits
    gd = os.path.join(outpath, 'downstream', 'mdd_great', arm)
    rows = []
    for g in GROUPS:
        p = os.path.join(gd, 'csv', f'{g}.csv')
        if not os.path.exists(p):
            continue
        t = pd.read_csv(p)
        t = t.rename(columns={t.columns[0]: 'id'}) if 'id' not in t.columns else t
        m = t[t['id'] == MDD_DN]
        if not len(m):   # no region near an MDD-DN gene: term absent from GREAT's table
            rows.append(dict(group=g, sex=g.split('_')[0], celltype=g.split('_')[1], hits=0, genes_in_set=np.nan, fold=np.nan, p=1.0, padj=1.0,
                             n_terms=len(t)))
        else:
            m = m.iloc[0]
            rows.append(dict(group=g, sex=g.split('_')[0], celltype=g.split('_')[1], hits=int(m.observed_gene_hits), genes_in_set=int(m.gene_set_size),
                             fold=float(m.fold_enrichment_hyper), p=float(m.p_value_hyper), padj=float(m.p_adjust_hyper), n_terms=len(t)))
    gr = pd.DataFrame(rows)
    if len(gr):
        gr['bonferroni'] = (gr.padj * len(GROUPS)).clip(upper=1)
        gr.to_csv(os.path.join(gd, 'supfig_great.csv'), index=False)
        print(gr.round(5).to_string(index=False))
        fig, ax = canvas()
        v = -np.log10(gr.padj.clip(lower=1e-30)); vmax = max(4.0, float(v.max()))
        hmax = max(1, gr.hits.max()); size = lambda h: 20 + 150 * h / hmax   # 2026-12-04: larger (was 10 + 110 h / hmax), as 3b
        sc_ = None
        for _, r in gr.iterrows():
            x, y = cts.index(r.celltype), sexes.index(r.sex)
            if r.padj < 0.05:
                sc_ = ax.scatter(x, y, s=size(r.hits), c=[-np.log10(max(r.padj, 1e-30))], cmap='viridis_r', vmin=1.3, vmax=vmax,
                                 edgecolors='#202020', linewidths=0.5, zorder=3)
                if r.bonferroni >= 0.05:
                    ax.scatter(x, y, s=size(r.hits), facecolors='none', edgecolors='white', hatch='//////////', linewidths=0, zorder=4)
            else:   ## 2026-12-05: n.s. groups as light grey dots sized by hits (dotplot_keys.py, as Fig. 3B / 3D)
                ns_dot(ax, x, y, size(r.hits))
        frame(ax)
        ref = sorted({max(1, int(round(hmax * f, -1))) for f in (0.25, 0.5, 1.0)})
        for n in ref:
            ax.scatter([], [], s=size(n), c='#bbbbbb', edgecolors='#202020', linewidths=0.5, label=str(n))
        side(fig, ax, sc_, '-log10 adj. p', 'gene hits')
        sig_legend(fig, f'Bonferroni\np < 0.05 ({len(GROUPS)} groups)', 'adj. p < 0.05,\nnot Bonferroni', 'n.s.', loc='center left',
                   bbox_to_anchor=((W + 1.05) / (W + RR), 0.5), labelspacing=0.9)
        for ext in ['png', 'pdf']:
            fig.savefig(os.path.join(gd, f'supfig_great.{ext}'), dpi=300, bbox_inches='tight')
        plt.close(fig)

    ## H-MAGMA: every group shown (as submitted); colour = BETA, size = -log10 p; solid outline = BH q < 0.05 over the 14 groups
    md = os.path.join(outpath, 'downstream', 'mdd_hmagma', arm)
    if os.path.exists(os.path.join(md, 'hmagma.csv')):
        h = pd.read_csv(os.path.join(md, 'hmagma.csv'))
        h['sex'] = h.group.str.split('_').str[0]; h['celltype'] = h.group.str.split('_').str[1]
        fig, ax = canvas()
        lp = -np.log10(h.P); smax = max(1.3, float(lp.max())); size = lambda v: 8 + 110 * v / smax
        bmax = float(np.abs(h.BETA).max()) or 1.0
        for _, r in h.iterrows():
            x, y = cts.index(r.celltype), sexes.index(r.sex)
            sc_ = ax.scatter(x, y, s=size(-np.log10(r.P)), c=[r.BETA], cmap='PuOr_r', vmin=-bmax, vmax=bmax,
                             edgecolors='#202020', linewidths=1.2 if r.q_bh < 0.05 else 0.5, zorder=3)
        frame(ax)
        for pv in (0.5, 0.2, 0.05):
            ax.scatter([], [], s=size(-np.log10(pv)), c='#bbbbbb', edgecolors='#202020', linewidths=0.5, label=f'{pv:g}')
        side(fig, ax, sc_, 'BETA', 'p')
        for ext in ['png', 'pdf']:
            fig.savefig(os.path.join(md, f'supfig_hmagma.{ext}'), dpi=300, bbox_inches='tight')
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['prep', 'magma', 'plot'], required=True)
    ap.add_argument('--arm', default='consh4c')
    a = ap.parse_args()
    eclare_root, outpath, datapath = setup_env()
    {'prep': lambda: prep(outpath, datapath, a.arm), 'magma': lambda: magma(outpath, datapath, a.arm, eclare_root),
     'plot': lambda: plot(outpath, a.arm)}[a.stage]()


if __name__ == '__main__':
    main()
