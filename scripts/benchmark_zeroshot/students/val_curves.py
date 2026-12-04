"""Validation-loss curves and per-epoch snapshot metrics of the '+val' leaves (run_valcurves.sh).
  python val_curves.py -> $OUTPATH/student_regime/blockA_report/{val_curves.png,pdf, val_curves_summary.md}
Validation loss = lambda*KD + (1-lambda)*OT-CLIP + w*MMD (same weights as training) on the 5% held-out training nuclei (fixed batches, eval mode)."""
import os, glob, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs'); SR = os.path.join(OUTPATH, 'student_regime'); OUT = os.path.join(SR, 'blockA_report')
FAM = {'p0': ('#1b9e77', 'no dropout'), 'clean': ('#d95f02', 'clean-pass')}
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
rows = []
for fam in FAM:
    for f in glob.glob(os.path.join(SR, f'eclare_{fam}+mmd10+mid+otfused+fraw+wloso+ep100+val', '*', 'all', '*', 'training_log.csv')):
        t, r = f.split(os.sep)[-4], int(f.split(os.sep)[-2]); L = pd.read_csv(f); L = L[L.epoch >= 0].copy()
        L['family'], L['target'], L['rep'], L['grp'] = fam, t, r, 'MDD' if t == 'MDD' else 'paired'; rows.append(L)
D = pd.concat(rows); md = ['# Validation curves', '', '| family | group | n leaves | val-loss minimum epoch (mean curve) | val loss at 10 / min | train loss at 10 / min |', '|---|---|---|---|---|---|']
fig, ax = plt.subplots(2, 4, figsize=(14, 6))
for gi, grp in enumerate(['MDD', 'paired']):
    for fam, (c, n) in FAM.items():
        q = D[(D.family == fam) & (D.grp == grp)]
        if not len(q): continue
        g = q.groupby('epoch')[['loss', 'val_loss', 'val_distil', 'val_align', 'val_mmd']].mean()
        ax[gi, 0].plot(g.index + 1, g.loss, c=c, ls='--', label=f'{n} train'); ax[gi, 0].plot(g.index + 1, g.val_loss, c=c, label=f'{n} validation')
        ax[gi, 1].plot(g.index + 1, g.val_distil, c=c); ax[gi, 2].plot(g.index + 1, g.val_align, c=c)
        e = int(g.val_loss.idxmin()) + 1
        md.append(f'| {fam} | {grp} | {q.groupby(["target", "rep"]).ngroups} | {e} | {g.val_loss.loc[9]:.4f} / {g.val_loss.min():.4f} | {g.loss.loc[9]:.4f} / {g.loss.min():.4f} |')
    ax[gi, 0].set_title(f'{grp}: train vs validation loss'); ax[gi, 1].set_title(f'{grp}: validation KD term'); ax[gi, 2].set_title(f'{grp}: validation OT-CLIP term')
    for a in ax[gi, :3]: a.axvline(10, c='.7', ls=':'); a.set_xlabel('epoch')
ax[0, 0].legend(frameon=False, fontsize=6)
## snapshot metrics
S = []
for fam in FAM:
    for f in glob.glob(os.path.join(SR, f'eclare_{fam}+mmd10+mid+otfused+fraw+wloso+ep100+val__ep*', '*', 'all', '*', 'metrics_summary.json')):
        E = int(f.split(os.sep)[-5].split('__ep')[1]); t, r = f.split(os.sep)[-4], int(f.split(os.sep)[-2]); m = json.load(open(f))['target']
        S.append(dict(family=fam, epoch=E, target=t, rep=r, grp='MDD' if t == 'MDD' else 'paired', ilisi=m['ilisis'], nmi=m['nmi'], ari=m['ari'], pair=(1 - m['foscttm_score']) if t != 'MDD' else np.nan))
S = pd.DataFrame(S)
if len(S):
    md += ['', '## Snapshot metrics (mean over leaves)', '', '| family | group | epoch | iLISI | NMI | ARI | 1-FOSCTTM |', '|---|---|---|---|---|---|---|']
    for gi, grp in enumerate(['MDD', 'paired']):
        for fam, (c, n) in FAM.items():
            q = S[(S.family == fam) & (S.grp == grp)].groupby('epoch')[['ilisi', 'nmi', 'ari', 'pair']].mean()
            for e_, r_ in q.iterrows(): md.append(f'| {fam} | {grp} | {e_} | {r_.ilisi:.3f} | {r_.nmi:.3f} | {r_.ari:.3f} | {r_.pair:.3f} |')
            if grp == 'MDD' and len(q):
                for k, m_ in enumerate(['ilisi', 'nmi', 'ari']): ax[0, 3].plot(q.index, q[m_], c=c, marker='os^'[k], ms=3, lw=0.8)
            if grp == 'paired' and len(q):
                for k, m_ in enumerate(['ilisi', 'nmi', 'ari']): ax[1, 3].plot(q.index, q[m_], c=c, marker='os^'[k], ms=3, lw=0.8)
for gi, grp in enumerate(['MDD', 'paired']): ax[gi, 3].set_title(f'{grp}: snapshot iLISI (o) NMI (s) ARI (^)'); ax[gi, 3].axvline(10, c='.7', ls=':'); ax[gi, 3].set_xlabel('epoch')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'val_curves.png'), dpi=170); fig.savefig(os.path.join(OUT, 'val_curves.pdf'))
open(os.path.join(OUT, 'val_curves_summary.md'), 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
