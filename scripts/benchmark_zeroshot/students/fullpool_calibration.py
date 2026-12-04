"""Full-pool epoch calibration for the Fig. 3 students (FIG3_HANDOFF.md step 1).

Full pool (student_regime/eclare_p0+...+poolall+ep20+val/MDD/s<seed>/0, 144,316 RNA / 186,634 ATAC training nuclei, 180 steps per epoch, 20 epochs, seeds 0-2)
vs the 40k benchmark pool (student_regime/eclare_p0+...+ep100+val/MDD/all/<rep>, 38,000 nuclei, 47 steps per epoch, 100 epochs, reps 0-2), both no dropout,
LOSO consensus OT, MMD 10, lambda 0.1. Curves are drawn against optimiser STEPS (epoch x steps per epoch). Validation loss uses a different held-out set per pool
(5% of the respective pool), so it is shown relative to its own minimum; snapshot metrics are on the same 5,000 + 5,000 evaluation nuclei for both pools.
Writes $OUTPATH/student_regime/blockA_report/fullpool_calibration.{png,pdf} and fullpool_calibration_summary.md
"""
import ast
import glob
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
SR = os.path.join(OUT, 'student_regime')
DEST = os.path.join(SR, 'blockA_report')
FULL = 'eclare_p0+mmd10+mid+otfused+fraw+wloso+poolall+ep20+val'
REF = 'eclare_p0+mmd10+mid+otfused+fraw+wloso+ep100+val'
SPE = {'full': 180, 'ref': 47}   # optimiser steps per epoch: min(n_rna, n_atac) // 800
BASE = dict(ilisi=0.276, nmi=0.712, ari=0.770)  # MDD baseline criterion (scCross iLISI; multiVI NMI / ARI)


def read_log(f):
    rows = []
    for l in open(f):
        if l.startswith("{'epoch'"):
            try:
                rows.append(ast.literal_eval(l.strip()))
            except Exception:
                pass
    return pd.DataFrame(rows)


def leaves(kind):
    if kind == 'full':
        return {int(f.split('/')[-3][1:]): f for f in sorted(glob.glob(f'{SR}/{FULL}/MDD/s*/0/log_run.txt'))}
    return {int(f.split('/')[-2]): f for f in sorted(glob.glob(f'{SR}/{REF}/MDD/all/*/log_run.txt'))}


def snapshots(kind):
    rows = []
    pat = f'{SR}/{FULL}__ep*/MDD/s*/0/metrics_summary.json' if kind == 'full' else f'{SR}/{REF}__ep*/MDD/all/*/metrics_summary.json'
    for f in glob.glob(pat):
        parts = f.split('/')
        E = int(parts[-5].split('__ep')[1]) if kind == 'full' else int(parts[-5].split('__ep')[1])
        leaf = parts[-3] if kind == 'full' else parts[-2]
        seed = int(leaf[1:]) if kind == 'full' else int(leaf)
        d = json.load(open(f))['target']
        rows.append(dict(epoch=E, seed=seed, ilisi=d['ilisis'], nmi=d['nmi'], ari=d['ari']))
    df = pd.DataFrame(rows)
    if not df.empty:
        df['steps'] = df.epoch * SPE[kind]
    return df


logs = {k: {s: read_log(f) for s, f in leaves(k).items()} for k in ['full', 'ref']}
snap = {k: snapshots(k) for k in ['full', 'ref']}
COL = {'full': '#d95f02', 'ref': '#1b9e77'}
LAB = {'full': 'full pool (144k RNA / 187k ATAC; 180 steps/epoch)', 'ref': '40k benchmark pool (38k; 47 steps/epoch)'}

fig, ax = plt.subplots(2, 3, figsize=(16, 8))
# (a) validation loss relative to its own minimum
a = ax[0, 0]
for k in ['ref', 'full']:
    cur = []
    for s, d in logs[k].items():
        if 'val_loss' not in d or d.empty:
            continue
        x = (d.epoch + 1) * SPE[k]
        y = d.val_loss - d.val_loss.min()
        a.plot(x, y, color=COL[k], alpha=0.35, lw=0.8)
        cur.append(pd.Series(y.values, index=x.values))
    if cur:
        m = pd.concat(cur, axis=1).mean(1)
        a.plot(m.index, m.values, color=COL[k], lw=2, label=LAB[k])
a.set_xscale('log'); a.set_xlabel('optimiser steps'); a.set_ylabel('validation loss − its minimum'); a.set_title('validation loss'); a.legend(fontsize=7)
a.set_ylim(-0.002, 0.03)
# (b) validation KD term relative to its minimum
b = ax[0, 1]
for k in ['ref', 'full']:
    cur = []
    for s, d in logs[k].items():
        if 'val_distil' not in d or d.empty:
            continue
        x = (d.epoch + 1) * SPE[k]
        y = d.val_distil - d.val_distil.min()
        b.plot(x, y, color=COL[k], alpha=0.35, lw=0.8)
        cur.append(pd.Series(y.values, index=x.values))
    if cur:
        m = pd.concat(cur, axis=1).mean(1)
        b.plot(m.index, m.values, color=COL[k], lw=2)
b.set_xscale('log'); b.set_xlabel('optimiser steps'); b.set_ylabel('validation KD term − its minimum'); b.set_title('validation KD term')
# (c) held-out geometry: median cosine to the 30th same-modality neighbour (RNA)
c = ax[0, 2]
for k in ['ref', 'full']:
    for s, d in logs[k].items():
        if 'nbr30_rna' in d and not d.empty:
            c.plot((d.epoch + 1) * SPE[k], d.nbr30_rna, color=COL[k], alpha=0.5, lw=1)
c.set_xscale('log'); c.set_xlabel('optimiser steps'); c.set_ylabel('cosine to the 30th neighbour (RNA)'); c.set_title('cluster tightness (evaluation nuclei)')
# (d-f) snapshot metrics
for j, (m_, t) in enumerate([('ilisi', 'iLISI'), ('nmi', 'NMI'), ('ari', 'ARI')]):
    p = ax[1, j]
    for k in ['ref', 'full']:
        d = snap[k]
        if d.empty:
            continue
        g = d.groupby('steps')[m_]
        mu, lo, hi = g.mean(), g.min(), g.max()
        p.plot(mu.index, mu.values, '-o', color=COL[k], ms=4, lw=1.8, label=LAB[k] if j == 0 else None)
        p.fill_between(mu.index, lo.values, hi.values, color=COL[k], alpha=0.15)
    p.axhline(BASE[m_], color='k', ls=':', lw=1)
    p.axvline(10 * SPE['ref'], color=COL['ref'], ls='--', lw=1)
    p.axvline(10 * SPE['full'], color=COL['full'], ls='--', lw=1)
    p.set_xscale('log'); p.set_xlabel('optimiser steps'); p.set_title(f'{t} of evaluation nuclei (dotted: MDD baseline; dashed: 10 epochs)')
fig.suptitle('Fig. 3 student: full-pool epoch calibration (MDD, no dropout, LOSO consensus OT)', fontsize=11)
fig.tight_layout()
fig.savefig(f'{DEST}/fullpool_calibration.png', dpi=140)
fig.savefig(f'{DEST}/fullpool_calibration.pdf')

# ------------------------------------------------------------------ summary
out = ['# Full-pool epoch calibration (Fig. 3 students)\n',
       f'Full pool: 180 steps per epoch (144,316 RNA nuclei // 800); 40k pool: 47. Ten full-pool epochs = {10 * SPE["full"]} steps = {10 * SPE["full"] / (10 * SPE["ref"]):.1f} x the 10-epoch 40k leaves ({10 * SPE["ref"]} steps).\n']
for k in ['full', 'ref']:
    rows = []
    for s, d in logs[k].items():
        if 'val_loss' not in d or len(d) < 3:
            continue
        i = int(d.val_loss.values.argmin()); e10 = d[d.epoch == 9]
        rows.append(f'| {k} | {s} | {len(d)} | {i + 1} ({(i + 1) * SPE[k]}) | {d.val_loss.min():.4f} | {(e10.val_loss.values[0] - d.val_loss.min()) if len(e10) else float("nan"):+.4f} | {(d.val_loss.values[-1] - d.val_loss.min()):+.4f} |')
    if rows:
        if k == 'full':
            out += ['## Validation loss', '', '| pool | seed / rep | epochs run | minimum at epoch (steps) | minimum | epoch 10 − minimum | last − minimum |', '|---|---|---|---|---|---|---|']
        out += rows
out += ['', '## Snapshot metrics (mean over seeds / reps; evaluation nuclei 5,000 + 5,000)', '',
        '| pool | epoch | steps | n | iLISI | NMI | ARI | passes MDD baseline criterion (iLISI > 0.276, NMI > 0.712, ARI > 0.770), n of n |', '|---|---|---|---|---|---|---|---|']
for k in ['full', 'ref']:
    d = snap[k]
    if d.empty:
        continue
    for E, g in d.groupby('epoch'):
        ps = int(((g.ilisi > BASE['ilisi']) & (g.nmi > BASE['nmi']) & (g.ari > BASE['ari'])).sum())
        out.append(f'| {k} | {E} | {E * SPE[k]} | {len(g)} | {g.ilisi.mean():.3f} | {g.nmi.mean():.3f} | {g.ari.mean():.3f} | {ps}/{len(g)} |')
# reproduction check: epoch-10 snapshot of seed 0 vs the stored P0lA seed-0 student
f1 = f'{SR}/{FULL}/MDD/s0/0/latents_target_eval_ep10.npz'
f0 = f'{OUT}/downstream/harness_students/P0lA/MDD/0/latents_target_eval.npz'
if os.path.exists(f1) and os.path.exists(f0):
    a_, b_ = np.load(f1, allow_pickle=True), np.load(f0, allow_pickle=True)
    same = a_['rna'].shape == b_['rna'].shape
    out += ['', '## Reproduction check', '',
            f'Epoch-10 snapshot of seed 0 vs the stored P0lA seed-0 latents (same code path, constant learning rate): shapes equal {same}; ' +
            (f'max |difference| RNA {np.abs(a_["rna"] - b_["rna"]).max():.2e}, ATAC {np.abs(a_["atac"] - b_["atac"]).max():.2e}.' if same else 'shapes differ.')]
open(f'{DEST}/fullpool_calibration_summary.md', 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
