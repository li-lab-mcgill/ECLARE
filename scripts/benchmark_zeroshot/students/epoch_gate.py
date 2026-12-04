"""
Epoch gate (user go 2026-11-29): does training the student 100 epochs instead of 10 change the Fig. 2 / Fig. 4 student?
ECLARE, LOSO consensus OT, MMD weight 10, lambda 0.1, families p0 (no dropout) and clean (dropout 0.3 + clean-pass MMD); dropout off at
inference. Leaves: eclare_<fam>+mmd10+mid+otfused+fraw+wloso[+ep100] (10 epochs = existing leaves). Paired targets reps 0-1, MDD reps 0-2.
The AdamW learning rate is constant (no schedule), so the per-epoch monitor of a 100-epoch run (training_log.csv: mix30 = share of
other-modality nuclei among the 30 nearest neighbours; foscttm = 1-FOSCTTM on paired targets) is what a shorter run would have had.
Label-free score (A5): 0.5 * iLISI + 0.5 * (1 - FOSCTTM). MDD baseline criterion: iLISI > 0.276 (scCross), NMI > 0.712 and ARI > 0.770 (multiVI).
  python epoch_gate.py -> $OUTPATH/student_regime/epoch_gate/{long.csv, summary.md, epoch_gate_trajectory.png}
"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from lambda_xct import xacc
from io_utils import native_splits

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
SR = os.path.join(OUTPATH, 'student_regime')
OUT = os.path.join(SR, 'epoch_gate'); os.makedirs(OUT, exist_ok=True)
DATASETS = ['DLPFC_Anderson', 'Midbrain_Adams', 'DLPFC_Ma', 'PFC_Zhu']
FAMS = {'p0': 'no dropout', 'clean': 'dropout 0.3 + clean-pass MMD'}
EPS = {10: '', 30: '+ep30', 100: '+ep100'}
BASE = {'ilisi': 0.276, 'nmi': 0.712, 'ari': 0.770}
SELECTION_GAP = 0.011  # A5: the originally selected values were within this of the label-free optimum
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})


def leaf(fam, ep, t, rep):
    return os.path.join(SR, f'eclare_{fam}+mmd10+mid+otfused+fraw+wloso{EPS[ep]}', t, 'all', str(rep))


def collect():
    rows, meta = [], {}
    for fam in FAMS:
        for ep in EPS:
            for t, reps in [(d, (0, 1)) for d in DATASETS] + [('MDD', (0, 1, 2))]:
                for rep in reps:
                    d = leaf(fam, ep, t, rep); f = os.path.join(d, 'metrics_summary.json')
                    if not os.path.exists(f):
                        continue
                    m = json.load(open(f))['target']
                    r = dict(family=fam, epochs=ep, target=t, rep=rep, ilisi=m['ilisis'], nmi=m['nmi'], ari=m['ari'],
                             pair=(1 - m['foscttm_score']) if t != 'MDD' else np.nan)
                    r['sl'] = 0.5 * r['ilisi'] + 0.5 * r['pair'] if t != 'MDD' else np.nan
                    try:
                        if (t, rep) not in meta:
                            meta[(t, rep)] = native_splits(t, rep)[2]
                        z = np.load(os.path.join(d, 'latents_target_eval.npz'), allow_pickle=True)
                        br = z['barcodes'].astype(str); ba = (z['atac_barcodes'] if 'atac_barcodes' in z.files else z['barcodes']).astype(str)
                        r['xct'] = xacc(z['rna'], z['atac'], meta[(t, rep)]['rna'].loc[br, 'cell_type'].astype(str).values,
                                        meta[(t, rep)]['atac'].loc[ba, 'cell_type'].astype(str).values)
                    except Exception as e:
                        print('xct failed', fam, ep, t, rep, repr(e)[:100]); r['xct'] = np.nan
                    rows.append(r)
    return pd.DataFrame(rows)


def trajectories():
    out = []
    for fam in FAMS:
        for t, reps in [(d, (0, 1)) for d in DATASETS] + [('MDD', (0, 1, 2))]:
            for rep in reps:
                f = os.path.join(leaf(fam, 100, t, rep), 'training_log.csv')
                if os.path.exists(f):
                    L = pd.read_csv(f); L = L[L.epoch >= 0].copy(); L['family'] = fam; L['target'] = t; L['rep'] = rep
                    out.append(L.reindex(columns=['family', 'target', 'rep', 'epoch', 'mix30', 'foscttm', 'loss', 'distil', 'align', 'mmd']))
    return pd.concat(out) if out else pd.DataFrame()


def fmt(x, n=3):
    return 'nan' if pd.isna(x) else f'{x:.{n}f}'


def main():
    D = collect(); D.to_csv(os.path.join(OUT, 'long.csv'), index=False)
    T = trajectories(); T.to_csv(os.path.join(OUT, 'trajectory.csv'), index=False)
    md = ['# Epoch gate: 10 vs 100 training epochs (ECLARE, LOSO consensus OT, MMD 10, lambda 0.1)', '',
          'Reference 10-epoch leaves = the existing Fig. 2 / Fig. 4 harness leaves. Paired targets reps 0-1, MDD reps 0-2.', '']
    for fam, desc in FAMS.items():
        md += [f'## {fam}: {desc}', '']
        P = D[(D.family == fam) & (D.target != 'MDD')]
        md += ['### Paired targets (mean over target x rep; n = number of pairs available at both lengths)', '',
               '| epochs | n | 1-FOSCTTM | iLISI | NMI | ARI | xct | label-free |', '|---|---|---|---|---|---|---|---|']
        for ep in EPS:
            q = P[P.epochs == ep]
            if not len(q):
                continue
            md.append(f'| {ep} | {len(q)} | ' + ' | '.join(fmt(q[c].mean()) for c in ['pair', 'ilisi', 'nmi', 'ari', 'xct', 'sl']) + ' |')
        a = P[P.epochs == 10].set_index(['target', 'rep'])
        for ep2 in (30, 100):
            b = P[P.epochs == ep2].set_index(['target', 'rep'])
            idx = a.index.intersection(b.index)
            if not len(idx):
                continue
            md += ['', f'{ep2} - 10 epochs, per target x rep (n = {len(idx)}):', '', '| metric | mean diff | positive | Wilcoxon p |', '|---|---|---|---|']
            for c in ['pair', 'ilisi', 'nmi', 'ari', 'xct', 'sl']:
                d = (b.loc[idx, c] - a.loc[idx, c]).dropna()
                p = wilcoxon(d).pvalue if len(d) > 5 and (d != 0).any() else np.nan
                md.append(f'| {c} | {d.mean():+.3f} | {int((d > 0).sum())}/{len(d)} | {fmt(p, 2)} |')
            dsl = (b.loc[idx, 'sl'] - a.loc[idx, 'sl']).mean()
            md += ['', f'Label-free score change {dsl:+.3f}; adoption threshold +{SELECTION_GAP} -> ' + ('EXCEEDED' if dsl > SELECTION_GAP else 'not exceeded'), '']
        M = D[(D.family == fam) & (D.target == 'MDD')]
        md += ['### MDD (per replicate)', '', '| epochs | rep | iLISI | NMI | ARI | xct | passes baseline criterion |', '|---|---|---|---|---|---|---|']
        for ep in EPS:
            for _, r in M[M.epochs == ep].sort_values('rep').iterrows():
                ok = r.ilisi > BASE['ilisi'] and r.nmi > BASE['nmi'] and r.ari > BASE['ari']
                md.append(f'| {ep} | {int(r.rep)} | {fmt(r.ilisi)} | {fmt(r.nmi)} | {fmt(r.ari)} | {fmt(r.xct)} | {"yes" if ok else "no"} |')
        md.append('')
    if len(T):
        md += ['## Per-epoch monitor of the 100-epoch runs (mean over targets and reps)', '',
               '| family | group | epoch 1 | 5 | 10 | 20 | 30 | 50 | 100 |', '|---|---|---|---|---|---|---|---|---|']
        for fam in FAMS:
            for grp, tt in (('paired', T.target != 'MDD'), ('MDD', T.target == 'MDD')):
                q = T[(T.family == fam) & tt]
                if not len(q):
                    continue
                for col in ['mix30'] + (['foscttm'] if grp == 'paired' else []):
                    g = q.groupby('epoch')[col].mean()
                    md.append(f'| {fam} | {grp} {col} | ' + ' | '.join(fmt(g.get(e - 1, np.nan)) for e in [1, 5, 10, 20, 30, 50, 100]) + ' |')
        fig, ax = plt.subplots(1, 3, figsize=(9, 2.6))
        for fam, col in zip(FAMS, ['#1b9e77', '#d95f02']):
            for k, (ttl, tt, c) in enumerate([('mixing (paired)', T.target != 'MDD', 'mix30'), ('mixing (MDD)', T.target == 'MDD', 'mix30'),
                                              ('1 - FOSCTTM (paired)', T.target != 'MDD', 'foscttm')]):
                q = T[(T.family == fam) & tt]
                if len(q):
                    g = q.groupby('epoch')[c].agg(['mean', 'std'])
                    ax[k].plot(g.index + 1, g['mean'], color=col, lw=1.2, label=f'{fam}: {FAMS[fam]}')
                    ax[k].fill_between(g.index + 1, g['mean'] - g['std'], g['mean'] + g['std'], color=col, alpha=0.15, lw=0)
                ax[k].set_title(ttl, fontsize=8); ax[k].set_xlabel('training epoch'); ax[k].axvline(10, color='0.6', lw=0.6, ls=':')
        ax[0].set_ylabel('share / score'); ax[0].legend(frameon=False, fontsize=6)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, 'epoch_gate_trajectory.png'), dpi=200); fig.savefig(os.path.join(OUT, 'epoch_gate_trajectory.pdf'))
    open(os.path.join(OUT, 'summary.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
