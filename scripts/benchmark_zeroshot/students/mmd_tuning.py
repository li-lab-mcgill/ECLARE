"""
MMD weight tuning (user request 2026-11-26): ECLARE (LOSO consensus OT, 4 human brain teachers on MDD / 3 other brain datasets on paired
targets), loss = lambda*KD + (1-lambda)*OT-CLIP + w*MMD, families p0 (no dropout, MMD on the training pass) and clean (dropout 0.3, MMD on
a dropout-free pass), lambda in {0, 0.1} x w in {0, 1, 3, 10, 30, 100}. Leaves from run_mmd_tuning.sh (w = 10: the existing lambda-grid
leaves). Embeddings with dropout off.
  python mmd_tuning.py -> $OUTPATH/student_regime/mmd_tuning/{long.csv, summary.md, mmd_tuning_<family>.{png,pdf}, grad_probe_summary.csv}
"""
import os
import sys
import glob
import json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lambda_xct import xacc
from io_utils import native_splits

OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
SR = os.path.join(OUTPATH, 'student_regime')
OUT = os.path.join(SR, 'mmd_tuning')
WS = [0, 1, 3, 10, 30, 100]
FAMS = {'p0': 'no dropout (MMD on the training pass)', 'clean': 'dropout 0.3 + MMD on a dropout-free pass'}
LAMS = ['0', '0.1']
BASE = {'ilisi': 0.276, 'nmi': 0.712, 'ari': 0.770}  # best MDD-fitted baseline excluding scDART (scCross iLISI; multiVI NMI, ARI)
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})


def leaf_dir(fam, w, lam):
    return os.path.join(SR, f'eclare_{fam}+mmd{w}+mid+otfused+fraw+wloso' + ('' if lam == '0.1' else f'+lam{lam}'))


def collect(with_xct=True):
    rows, meta = [], {}
    for fam in FAMS:
        for lam in LAMS:
            for w in WS:
                for f in sorted(glob.glob(os.path.join(leaf_dir(fam, w, lam), '*', '*', '*', 'metrics_summary.json'))):
                    p = f.split(os.sep); t, rep = p[-4], int(p[-2])
                    m = json.load(open(f))['target']
                    r = dict(family=fam, lam=lam, w=w, target=t, rep=rep, ilisi=m['ilisis'], nmi=m['nmi'], ari=m['ari'],
                             pair=(1 - m['foscttm_score']) if t != 'MDD' else np.nan)
                    if with_xct:
                        if (t, rep) not in meta:
                            meta[(t, rep)] = native_splits(t, rep)[2]
                        z = np.load(os.path.join(os.path.dirname(f), 'latents_target_eval.npz'), allow_pickle=True)
                        br = z['barcodes'].astype(str); ba = (z['atac_barcodes'] if 'atac_barcodes' in z.files else z['barcodes']).astype(str)
                        yr = meta[(t, rep)]['rna'].loc[br, 'cell_type'].astype(str).values
                        ya = meta[(t, rep)]['atac'].loc[ba, 'cell_type'].astype(str).values
                        r['xct'] = xacc(z['rna'], z['atac'], yr, ya)
                    tl = os.path.join(os.path.dirname(f), 'training_log.csv')
                    if os.path.exists(tl):  # weighted loss terms, last epoch
                        L = pd.read_csv(tl); L = L[L.epoch >= 0].iloc[-1]
                        lam_f = float(lam)
                        r.update(kd_w=lam_f * L['distil'], ot_w=(1 - lam_f) * L['align'], mmd_w=w * L['mmd'], mmd_raw=L['mmd'])
                    rows.append(r)
        print(fam, 'collected', flush=True)
    return pd.DataFrame(rows)


def fmt(x, d=3):
    return '–' if pd.isna(x) else f'{x:.{d}f}'


def summary(df):
    lines = ['# MMD weight tuning (ECLARE, LOSO consensus OT; dropout off at inference)', '',
             'Loss = λ·KD + (1−λ)·OT-CLIP + w·MMD. Paired: mean over 4 targets (each target = mean of its replicates); wins = targets '
             'where the setting beats the current Fig. 2 setting (λ 0.1, w 10) of the same family. MDD: mean over replicates (per-replicate '
             'values in brackets). Baseline criterion: MDD iLISI > 0.276 (scCross), NMI > 0.712 and ARI > 0.770 (multiVI); scDART excluded.', '']
    P = df[df.target != 'MDD']; M = df[df.target == 'MDD']
    pt = P.groupby(['family', 'lam', 'w', 'target'])[['pair', 'ilisi', 'nmi', 'ari', 'xct']].mean().reset_index()
    for fam in FAMS:
        lines += [f'## {fam}: {FAMS[fam]}', '', '| λ | w | n paired | 1-FOSCTTM | iLISI | NMI | ARI | x-modal ct | wins pair/iLISI/NMI/ARI | '
                  'MDD iLISI | MDD NMI | MDD ARI | MDD ARI per rep | MDD x-modal ct | beats baselines |', '|' + '---|' * 15]
        ref = pt[(pt.family == fam) & (pt.lam == '0.1') & (pt.w == 10)].set_index('target')
        for lam in LAMS:
            for w in WS:
                q = pt[(pt.family == fam) & (pt.lam == lam) & (pt.w == w)].set_index('target')
                mm = M[(M.family == fam) & (M.lam == lam) & (M.w == w)].sort_values('rep')
                if not len(q) and not len(mm):
                    continue
                nP = int(len(P[(P.family == fam) & (P.lam == lam) & (P.w == w)]))
                wins = []
                for k in ['pair', 'ilisi', 'nmi', 'ari']:
                    c = q.index.intersection(ref.index)
                    wins.append(f'{int((q.loc[c, k] > ref.loc[c, k]).sum())}/{len(c)}' if len(c) and not (lam == '0.1' and w == 10) else '·')
                beats = ('yes' if (mm.ilisi.mean() > BASE['ilisi'] and mm.nmi.mean() > BASE['nmi'] and mm.ari.mean() > BASE['ari']) else 'no') if len(mm) else '–'
                lines.append(f'| {lam} | {w} | {nP} | {fmt(q.pair.mean())} | {fmt(q.ilisi.mean())} | {fmt(q.nmi.mean())} | {fmt(q.ari.mean())} | '
                             f'{fmt(q.xct.mean()) if "xct" in q else "–"} | {" ".join(wins)} | {fmt(mm.ilisi.mean())} | {fmt(mm.nmi.mean())} | '
                             f'{fmt(mm.ari.mean())} | {" / ".join(f"{x:.2f}" for x in mm.ari)} | {fmt(mm.xct.mean()) if "xct" in mm else "–"} | {beats} |')
        lines.append('')
    if 'kd_w' in df:
        lines += ['## Weighted loss terms at the last epoch (mean over leaves)', '', '| family | λ | w | λ·KD | (1−λ)·OT | w·MMD | raw MMD |', '|---|---|---|---|---|---|---|']
        g = df.groupby(['family', 'lam', 'w'])[['kd_w', 'ot_w', 'mmd_w', 'mmd_raw']].mean().reset_index()
        for _, r in g.iterrows():
            lines.append(f'| {r.family} | {r.lam} | {r.w} | {r.kd_w:.4f} | {r.ot_w:.4f} | {r.mmd_w:.4f} | {r.mmd_raw:.5f} |')
        lines.append('')
    return lines


def grad_probe():
    rows = []
    for f in glob.glob(os.path.join(OUT, 'grad_probe', '*', '*', '*', '*', 'grad_probe.csv')):
        p = f.split(os.sep); g = pd.read_csv(f)
        g['config'] = p[-5].replace('eclare_', ''); g['target'] = p[-4]
        rows.append(g)
    if not rows:
        return None, []
    G = pd.concat(rows)
    G['stage'] = np.where(G.epoch == 0, 'epoch 0 (start)', np.where(G.epoch == G.epoch.max(), 'last epoch', 'middle'))
    cols = [c for c in ['g_kd', 'g_ot', 'g_mmd', 'g_total', 'cos_kd_total', 'cos_ot_total', 'cos_mmd_total', 'cos_kd_mmd', 'cos_kd_ot'] if c in G]
    S = G[G.stage != 'middle'].groupby(['config', 'target', 'stage'])[cols].mean().reset_index()
    S.to_csv(os.path.join(OUT, 'grad_probe_summary.csv'), index=False)
    lines = ['## Per-term gradient norms (student encoder parameters; mean over the first 5 batches of the epoch)', '',
             '| config | target | stage | ‖∇ λ·KD‖ | ‖∇ (1−λ)·OT‖ | ‖∇ w·MMD‖ | ‖∇ total‖ | cos(KD, total) | cos(OT, total) | cos(MMD, total) | cos(KD, MMD) | cos(KD, OT) |',
             '|' + '---|' * 12]
    for _, r in S.iterrows():
        lines.append(f'| {r.config} | {r.target} | {r.stage} | {r.g_kd:.4f} | {r.g_ot:.4f} | {r.g_mmd:.4f} | {r.g_total:.4f} | {fmt(r.cos_kd_total, 2)} | '
                     f'{fmt(r.cos_ot_total, 2)} | {fmt(r.cos_mmd_total, 2)} | {fmt(r.get("cos_kd_mmd"), 2)} | {fmt(r.get("cos_kd_ot"), 2)} |')
    return S, lines + ['']


def figure(df, fam):
    rows = [('pair', '1-FOSCTTM'), ('ilisi', 'iLISI'), ('nmi', 'NMI'), ('ari', 'ARI'), ('xct', 'cross-modal\ncell-type agreement')]
    cols = [('paired', 'paired targets (4 targets x 3 reps)'), ('MDD', 'MDD (3 replicates)')]
    fig, axes = plt.subplots(len(rows), 2, figsize=(5.4, 8.0), sharex=True, constrained_layout=True)
    xs = {w: i for i, w in enumerate(WS)}
    col = {'0': '#c0504d', '0.1': '#1f5a96'}
    lab = {'0': 'λ = 0 (no KD; MMD + OT-CLIP)', '0.1': 'λ = 0.1 (KD + OT-CLIP + MMD)'}
    D = df[df.family == fam]
    for j, (scope, title) in enumerate(cols):
        S = D[(D.target == 'MDD') if scope == 'MDD' else (D.target != 'MDD')]
        unit = S.groupby(['lam', 'w', 'target' if scope == 'paired' else 'rep'])[[k for k, _ in rows if k in S]].mean().reset_index()
        for i, (k, ylab) in enumerate(rows):
            ax = axes[i, j]
            if k not in unit or unit[k].isna().all():
                ax.set_visible(False) if not (k == 'pair' and scope == 'MDD') else None
                if k == 'pair' and scope == 'MDD':
                    ax.text(0.5, 0.5, 'no pairing on MDD', ha='center', va='center', transform=ax.transAxes, color='#888888'); ax.set_yticks([])
                continue
            for lam in LAMS:
                u = unit[unit.lam == lam]
                if not len(u):
                    continue
                g = u.groupby('w')[k].agg(['mean', 'sem']).reindex(WS).dropna(subset=['mean'])
                x = [xs[w] for w in g.index]
                ax.plot(x, g['mean'], marker='o', ms=3, lw=1.3, color=col[lam], label=lab[lam])
                ax.fill_between(x, g['mean'] - g['sem'].fillna(0), g['mean'] + g['sem'].fillna(0), color=col[lam], alpha=0.15, lw=0)
                ax.scatter([xs[w] + (0.08 if lam == '0.1' else -0.08) for w in u.w], u[k], s=5, color=col[lam], alpha=0.35, lw=0)
            if scope == 'MDD' and k in BASE:
                ax.axhline(BASE[k], color='#777777', ls=':', lw=0.8)
            ax.axvline(xs[10], color='#dddddd', lw=4, zorder=0)
            if j == 0:
                ax.set_ylabel(ylab)
            if i == 0:
                ax.set_title(title, fontsize=8)
            ax.grid(axis='y', color='#eeeeee', lw=0.5); ax.set_axisbelow(True)
    for ax in axes[-1]:
        ax.set_xticks(range(len(WS))); ax.set_xticklabels([str(w) for w in WS]); ax.set_xlabel('MMD weight w')
    h, l = axes[1, 0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color='#777777', ls=':', lw=0.8)]; l += ['best MDD-fitted baseline (scDART excluded)']
    fig.legend(h, l, loc='outside upper center', ncol=1, frameon=False, fontsize=7, title=FAMS[fam], title_fontsize=7)
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(OUT, f'mmd_tuning_{fam}.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    df = collect(with_xct='--no_xct' not in sys.argv)
    df.to_csv(os.path.join(OUT, 'long.csv'), index=False)
    lines = summary(df)
    _, gl = grad_probe()
    lines += gl
    open(os.path.join(OUT, 'summary.md'), 'w').write('\n'.join(lines) + '\n')
    for fam in FAMS:
        figure(df, fam)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
