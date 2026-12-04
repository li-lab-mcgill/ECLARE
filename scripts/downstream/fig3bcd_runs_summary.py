"""
Summary of fig3bcd_runs_eval.py outputs (2026-12-02): recurrence of the Fig. 3b-3d results across runs, by run set.
  python fig3bcd_runs_summary.py [--tag ...]
Outputs ($OUTPATH/downstream/mdd_enrichment/runs_eval/): b_recurrence.csv, b_consensus.csv, c_recurrence.csv, d_recurrence.csv,
  runs_recurrence.{png,pdf} (internal figure), summary.md
"""
import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mdd_data import SEXES, CELLTYPES

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
MDD_DN = 'ASTON_MAJOR_DEPRESSIVE_DISORDER_DN'
GROUPS = [f'{s}_{c}' for s in SEXES for c in CELLTYPES]
FOCUS = ['female_ExN', 'male_ExN', 'female_Oli', 'male_Oli', 'female_InN', 'male_InN']
SHORT = {MDD_DN: 'MDD-DN', 'FAN_EMBRYONIC_CTX_OLIG': 'FAN', 'ZHONG_PFC_C4_PTGDS_POS_OPC': 'ZHONG', 'LEIN_OLIGODENDROCYTE_MARKERS': 'LEIN',
         'Oligodendrocyte_Mature_Darmanis_PNAS_2015': 'Darmanis', 'DESCARTES_MAIN_FETAL_OLIGODENDROCYTES': 'Descartes main',
         'DESCARTES_FETAL_CEREBRUM_OLIGODENDROCYTES': 'Descartes cerebrum', 'LU_AGING_BRAIN_UP': 'LU_AGING_UP',
         'COLIN_PILOCYTIC_ASTROCYTOMA_VS_GLIOBLASTOMA_UP': 'glioblastoma', 'BLALOCK_ALZHEIMERS_DISEASE_UP': 'Blalock AD',
         'Gandal_2018_Schizophrenia_Upregulated_Cortex': 'Gandal SCZ', 'Gandal_2018_BipolarDisorder_Upregulated_Cortex': 'Gandal BD',
         'CHEBOTAEV_GR_TARGETS_UP': 'CHEBOTAEV GR'}
SET_LABEL = {'h4': 'Fig. 3 students, manuscript settings', 'h4x': '+ exact sex (male groups)', 'h4s': '+ Spearman peak-gene',
             'h4c': 'corrected (exact sex + Spearman)', 'random': 'random pairing', 'old8': 'earlier 8 runs', 'fixed': 'old runs, fixed pairs'}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tag', default='')
    a = ap.parse_args()
    out = os.path.join(OUTPATH, 'downstream', 'mdd_enrichment', 'runs_eval')
    e = pd.read_csv(os.path.join(out, f'enrich_long{a.tag}.csv'))
    c = pd.read_csv(os.path.join(out, f'fig3c_long{a.tag}.csv'))
    md = ['# Fig. 3b-3d across sc-compReg runs', '']
    ## (b) recurrence per set x group x term
    e['bonf_sig'] = e.bonferroni < 0.05; e['nom_sig'] = e.padj < 0.05
    b = (e.groupby(['set', 'term', 'group'])
         .agg(n_runs=('run', 'nunique'), n_bonf=('bonf_sig', 'sum'), n_nominal=('nom_sig', 'sum'), median_padj=('padj', 'median'),
              median_overlap=('overlap', 'median'), median_kept=('n_kept', 'median')).reset_index())
    b.to_csv(os.path.join(out, f'b_recurrence{a.tag}.csv'), index=False)
    ## per student (Fig. 3-student sets): a student counts when the majority (>= 2 of 3) of its SEACell seeds are significant; SEACell seeds
    ## change the result only in large groups (ExN, partly Oli), so per-run counts overweight students in the other groups
    st = e[e.run.str.startswith('H4B')].assign(student=lambda d: d.run.str.extract(r'H4B(\d)')[0])
    ps = (st.groupby(['set', 'term', 'group', 'student']).agg(bonf=('bonf_sig', 'mean'), nom=('nom_sig', 'mean')).reset_index()
          .assign(bonf=lambda d: d.bonf > 0.5, nom=lambda d: d.nom > 0.5)
          .groupby(['set', 'term', 'group']).agg(students=('student', 'nunique'), students_bonf=('bonf', 'sum'), students_nominal=('nom', 'sum')).reset_index())
    ps.to_csv(os.path.join(out, f'b_students{a.tag}.csv'), index=False)
    sets = [s for s in ['h4', 'h4x', 'h4s', 'h4c', 'random', 'old8'] if s in set(b.set)]
    md += ['## 3b: MDD-DN enrichment per group, runs significant (Bonferroni over 14 / nominal adjusted p < 0.05)', '']
    tab = b[b.term == MDD_DN].assign(cell=lambda d: d.n_bonf.astype(int).astype(str) + ' / ' + d.n_nominal.astype(int).astype(str) + ' of ' + d.n_runs.astype(str))
    piv = tab.pivot(index='group', columns='set', values='cell').reindex(index=FOCUS + [g for g in GROUPS if g not in FOCUS], columns=sets)
    md += [piv.rename(columns=SET_LABEL).to_markdown(), '']
    md += ['Per student (majority of its three SEACell seeds; Bonferroni / nominal, of 5):', '']
    pst = ps[ps.term == MDD_DN].assign(cell=lambda d: d.students_bonf.astype(int).astype(str) + ' / ' + d.students_nominal.astype(int).astype(str))
    md += [pst.pivot(index='group', columns='set', values='cell').reindex(index=FOCUS + [g for g in GROUPS if g not in FOCUS]).rename(columns=SET_LABEL).to_markdown(), '']
    for term in [t for t in SHORT if t != MDD_DN]:
        sub = b[(b.term == term) & (b.group.isin(FOCUS)) & (b.set.isin(sets))]
        if sub.n_nominal.sum() == 0:
            continue
        p = sub.assign(cell=lambda d: d.n_bonf.astype(int).astype(str) + '/' + d.n_nominal.astype(int).astype(str)).pivot(index='group', columns='set', values='cell').reindex(index=FOCUS, columns=sets)
        md += [f'### {SHORT[term]} enrichment among each group\'s targets (Bonferroni / nominal)', '', p.to_markdown(), '']
    ## (c) two-step enrichment per run
    c['top15'] = c['rank'] <= 15; c['sig'] = c.fdr < 0.05
    cr = (c.groupby(['set', 'term']).agg(n_runs=('run', 'nunique'), n_sig=('sig', 'sum'), n_top15=('top15', 'sum'), median_rank=('rank', 'median'),
                                          median_fdr=('fdr', 'median')).reset_index())
    cr.to_csv(os.path.join(out, f'c_recurrence{a.tag}.csv'), index=False)
    md += ['## 3c: two-step enrichment per run (FDR < 0.05 / in the top 15 / median rank)', '']
    cp = cr.assign(cell=lambda d: d.n_sig.astype(int).astype(str) + ' / ' + d.n_top15.astype(int).astype(str) + ' / ' + d.median_rank.round(0).astype('Int64').astype(str) + ' of ' + d.n_runs.astype(str))
    md += [cp.pivot(index='term', columns='set', values='cell').reindex(index=list(SHORT), columns=sets).rename(index=SHORT, columns=SET_LABEL).to_markdown(), '']
    elig = c.drop_duplicates('run').groups.fillna('').str.split(';').explode()
    md += ['Groups pooled in 3c (eligible: MDD-DN adjusted p < 0.05), runs per set:', '']
    ce = c.drop_duplicates('run')[['set', 'groups']].assign(g=lambda d: d.groups.fillna('').str.split(';')).explode('g')
    md += [ce.groupby(['g', 'set']).size().unstack().reindex(index=FOCUS).reindex(columns=sets).fillna(0).astype(int).rename(columns=SET_LABEL).to_markdown(), '']
    ## (d) module scores per run (SEACells as units)
    mpath = os.path.join(out, f'modules_long{a.tag}.csv')
    if os.path.exists(mpath):
        m = pd.read_csv(mpath)
        m['up'] = (m.p < 0.05) & (m.t > 0); m['down'] = (m.p < 0.05) & (m.t < 0)
        d = (m.groupby(['set', 'term', 'group']).agg(n_runs=('run', 'nunique'), n_up=('up', 'sum'), n_down=('down', 'sum'),
                                                       median_t=('t', 'median')).reset_index())
        d.to_csv(os.path.join(out, f'd_recurrence{a.tag}.csv'), index=False)
        md += ['## 3d: module scores of the complete gene sets on each run\'s SEACells (Welch, SEACells as units): runs p < 0.05 higher / lower in cases', '']
        for s in [x for x in ['h4', 'h4x', 'random'] if x in set(d.set)]:
            dd = d[(d.set == s) & d.group.isin(FOCUS)].assign(cell=lambda x: '+' + x.n_up.astype(int).astype(str) + ' / -' + x.n_down.astype(int).astype(str) + ' (t ' + x.median_t.round(1).astype(str) + ')')
            md += [f'### {SET_LABEL[s]}', '', dd.pivot(index='term', columns='group', values='cell').reindex(columns=FOCUS).rename(index=SHORT).to_markdown(), '']
    ## figure: MDD-DN significance per run (rows groups, columns runs), one block per set
    show = [s for s in ['h4', 'h4x', 'h4c', 'random'] if s in sets]
    fig, axes = plt.subplots(1, len(show), figsize=(1.1 + 0.28 * sum(e[e.set == s].run.nunique() for s in show), 3.6),
                             gridspec_kw=dict(width_ratios=[e[e.set == s].run.nunique() for s in show], wspace=0.08), squeeze=False)
    for ax, s in zip(axes[0], show):
        sub = e[(e.set == s) & (e.term == MDD_DN)]
        runs = list(dict.fromkeys(sub.run))
        M = sub.pivot(index='group', columns='run', values='padj').reindex(index=GROUPS, columns=runs)
        B = sub.pivot(index='group', columns='run', values='bonferroni').reindex(index=GROUPS, columns=runs)
        v = -np.log10(M.clip(lower=1e-10))
        ax.imshow(v.values, cmap='viridis_r' if False else 'Purples', vmin=0, vmax=8, aspect='auto')
        for i in range(len(GROUPS)):
            for j in range(len(runs)):
                if B.values[i, j] < 0.05:
                    ax.text(j, i, '●', ha='center', va='center', fontsize=5, color='white')
                elif M.values[i, j] < 0.05:
                    ax.text(j, i, '○', ha='center', va='center', fontsize=5, color='#303030')
        ax.set_xticks(range(len(runs))); ax.set_xticklabels([r.replace('H4B', '').replace('pub', '') for r in runs], rotation=90, fontsize=5)
        ax.set_yticks(range(len(GROUPS))); ax.set_yticklabels(GROUPS if ax is axes[0][0] else [], fontsize=6)
        ax.set_title(SET_LABEL[s], fontsize=6.5)
    fig.savefig(os.path.join(out, f'runs_recurrence{a.tag}.png'), dpi=250, bbox_inches='tight'); fig.savefig(os.path.join(out, f'runs_recurrence{a.tag}.pdf'), bbox_inches='tight')
    md += ['Figure: runs_recurrence.png (MDD-DN -log10 adjusted p per run; filled dot = Bonferroni over 14, open = nominal).']
    open(os.path.join(out, f'summary{a.tag}.md'), 'w').write('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
