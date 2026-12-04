"""
Leave-one-dataset-out selection on the paired targets (R1.9 / R3.4; user request 2026-11-28) with uniformly weighted scores:
  S4 = mean(1-FOSCTTM, iLISI, NMI, ARI);  S5 = S4 metrics + cLISI;  S6 = S5 metrics + kBET (donor, within cell type)
cLISI and kBET are computed here from each leaf's held-out latents with scib-metrics (90 nearest neighbours, as the scib Benchmarker),
per modality and averaged over RNA and ATAC; the other four come from the existing summaries. For each setting group, the value is
picked on three paired datasets and checked on the fourth.
  python selection_scores.py [--procs 12] -> $OUTPATH/student_regime/selection/{leaf_metrics.csv, loto.csv, loto.md}
"""
import os
import sys
import argparse
os.environ.setdefault('OMP_NUM_THREADS', '2'); os.environ.setdefault('MKL_THREADING_LAYER', 'GNU'); os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'batch'))
import numpy as np
import pandas as pd
from multiprocessing import Pool

from io_utils import OUTPATH, native_splits, batch_labels, INPUTS_DIR

SR = os.path.join(OUTPATH, 'student_regime')
OUT = os.path.join(SR, 'selection')
FIG2 = 'eclare_p0+mmd10+mid+otfused+fraw+wloso'
GROUPS = {  # name: ([dirs], chosen)
    'dropout, no MMD (KD-CLIP)': (['kdclip_base', 'kdclip_p0.1', 'kdclip_p0'], 'kdclip_p0'),
    'dropout, with MMD (KD-CLIP)': (['kdclip_p0+mmd10+mid', 'kdclip_clean+mmd10+mid'], 'kdclip_p0+mmd10+mid'),
    'bandwidths vs default (KD-CLIP)': (['kdclip_p0+mmd10', 'kdclip_p0+mmd10+mid'], 'kdclip_p0+mmd10+mid'),
    'bandwidths incl. wide (KD-CLIP, 2 datasets)': (['kdclip_clean+mmd10+mid', 'kdclip_clean+mmd10+wide'], 'kdclip_clean+mmd10+mid'),
    'MMD weight (ECLARE, lambda 0.1)': ([f'eclare_p0+mmd{w}+mid+otfused+fraw+wloso' for w in [0, 1, 3, 10, 30, 100]], FIG2),
    'lambda (ECLARE, weight 10)': ([FIG2 + s for s in ['', '+lam0', '+lam0.25', '+lam0.5', '+lam1']], FIG2),
    'lambda x weight (ECLARE)': ([f'eclare_p0+mmd{w}+mid+otfused+fraw+wloso{s}' for w in [0, 1, 3, 10, 30, 100] for s in ['', '+lam0']], FIG2),
    'teacher rule (ECLARE)': (['eclare_p0+mmd10+mid', 'eclare_p0+mmd10+mid+otfused+fraw', FIG2], FIG2),
}
TARGETS = ['DLPFC_Anderson', 'DLPFC_Ma', 'Midbrain_Adams', 'PFC_Zhu']


def base_metrics():
    """(dir, target, source, rep) -> pair, ilisi, nmi, ari from the existing summaries"""
    parts = []
    m = pd.read_csv(os.path.join(SR, 'metrics_long.csv')).rename(columns={'config': 'dir'})
    parts.append(m[['dir', 'target', 'source', 'rep', 'pair', 'ilisi', 'nmi', 'ari']])
    t = pd.read_csv(os.path.join(SR, 'mmd_tuning', 'long.csv'))
    t = t[t.family == 'p0']
    t['dir'] = 'eclare_p0+mmd' + t.w.astype(int).astype(str) + '+mid+otfused+fraw+wloso' + np.where(t.lam == 0, '+lam0', '')
    t['source'] = 'all'; parts.append(t[['dir', 'target', 'source', 'rep', 'pair', 'ilisi', 'nmi', 'ari']])
    f = pd.read_csv(os.path.join(SR, 'fig2_candidates_long.csv'))
    parts.append(f[['dir', 'target', 'source', 'rep', 'pair', 'ilisi', 'nmi', 'ari']])
    r = pd.read_csv(os.path.join(SR, 'rule_reappraisal', 'long.csv'))
    r = r[(r.family == 'P0') & r.deg_mode.isna()]
    r = r[r.k == r.groupby('target')['k'].transform('max')]
    r['dir'] = r.rule.map({'argmax': 'eclare_p0+mmd10+mid', 'plain': 'eclare_p0+mmd10+mid+otfused+fraw', 'loso': FIG2})
    r['source'] = 'all'; parts.append(r[['dir', 'target', 'source', 'rep', 'pair', 'ilisi', 'nmi', 'ari']])
    b = pd.concat(parts, ignore_index=True)
    b = b[b.target.isin(TARGETS)]
    b['rep'] = b.rep.astype(int)
    return b.groupby(['dir', 'target', 'source', 'rep'], as_index=False).first()


def leaf_scores(key):
    d, T, s, r = key
    from sklearn.neighbors import NearestNeighbors
    from scib_metrics import clisi_knn, kbet_per_label
    from scib_metrics.nearest_neighbors import NeighborsResults
    from scib_eval import load_leaf
    p = os.path.join(SR, d, T, s, str(r), 'latents_target_eval.npz')
    if not os.path.exists(p):
        return dict(dir=d, target=T, source=s, rep=r, clisi=np.nan, kbet=np.nan)
    _, ev, meta = native_splits(T, r, INPUTS_DIR)
    Z = load_leaf(p, ev)
    if Z is None:
        return dict(dir=d, target=T, source=s, rep=r, clisi=np.nan, kbet=np.nan)
    cl, kb = [], []
    for m in ['rna', 'atac']:
        idx = pd.Index(np.asarray(ev[m], dtype=str))
        ct = meta[m].loc[idx, 'cell_type'].astype(str).values
        donor = batch_labels(T, m, INPUTS_DIR).loc[idx, 'donor'].astype(str).values
        nn = NearestNeighbors(n_neighbors=90).fit(Z[m])
        dist, ind = nn.kneighbors(Z[m])
        res = NeighborsResults(indices=ind, distances=dist)
        cl.append(float(np.mean(clisi_knn(res, ct))))
        kb.append(float(kbet_per_label(res, donor, ct)))
    return dict(dir=d, target=T, source=s, rep=r, clisi=np.mean(cl), kbet=np.mean(kb))


def main():
    p = argparse.ArgumentParser(); p.add_argument('--procs', type=int, default=12); a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dirs = sorted({d for v, _ in GROUPS.values() for d in v})
    b = base_metrics(); b = b[b.dir.isin(dirs)]
    cache = os.path.join(OUT, 'leaf_metrics.csv')
    old = pd.read_csv(cache) if os.path.exists(cache) else pd.DataFrame(columns=['dir', 'target', 'source', 'rep', 'clisi', 'kbet'])
    have = set(zip(old.dir, old.target, old.source, old.rep.astype(int))) if len(old) else set()
    todo = [k for k in zip(b.dir, b.target, b.source, b.rep) if k not in have]
    print(f'{len(b)} leaves, {len(todo)} to score', flush=True)
    rows = []
    if todo:
        with Pool(a.procs) as pool:
            for i, x in enumerate(pool.imap_unordered(leaf_scores, todo)):
                rows.append(x)
                if (i + 1) % 20 == 0:
                    print(f'  {i + 1}/{len(todo)}', flush=True)
                    pd.concat([old, pd.DataFrame(rows)]).to_csv(cache, index=False)
    L = pd.concat([old, pd.DataFrame(rows)], ignore_index=True); L['rep'] = L.rep.astype(int)
    L.to_csv(cache, index=False)
    D = b.merge(L, on=['dir', 'target', 'source', 'rep'], how='left')
    D['S4'] = D[['pair', 'ilisi', 'nmi', 'ari']].mean(1)
    D['S5'] = D[['pair', 'ilisi', 'nmi', 'ari', 'clisi']].mean(1)
    D['S6'] = D[['pair', 'ilisi', 'nmi', 'ari', 'clisi', 'kbet']].mean(1)
    D.to_csv(os.path.join(OUT, 'leaf_all.csv'), index=False)
    out, md = [], ['| setting | score | chosen | best | gap (best − chosen) | held-out dataset agrees |', '|---|---|---|---|---|---|']
    short = lambda v: str(v).replace('eclare_', '').replace('kdclip_', '').replace('+otfused+fraw', '').replace('p0+mmd10+mid+wloso', 'Fig.2')
    for name, (dirs_g, ch) in GROUPS.items():
        g = D[D.dir.isin(dirs_g)]
        ## kD-CLIP sweeps: rep 0 only (the sweep grid); targets with all values
        if name.endswith('(KD-CLIP)') or 'KD-CLIP' in name:
            g = g[g.rep == 0]
        for sc in ['S4', 'S5', 'S6']:
            piv = g.groupby(['dir', 'target'])[sc].mean().unstack().dropna(axis=1)
            mu = piv.mean(1)
            picks = [piv.drop(columns=T).mean(1).idxmax() for T in piv.columns]
            row = dict(setting=name, score=sc, chosen=ch, best=mu.idxmax(), gap=round(mu.max() - mu.get(ch, np.nan), 4),
                       chosen_score=round(mu.get(ch, np.nan), 4), loto=f'{sum(x == ch for x in picks)}/{len(picks)}',
                       loto_picks=';'.join(picks), n_targets=piv.shape[1])
            out.append(row)
            md.append(f'| {name} | {sc} | {short(ch)} | {short(row["best"])} | {row["gap"]:.3f} | {row["loto"]} |')
    pd.DataFrame(out).to_csv(os.path.join(OUT, 'loto.csv'), index=False)
    means = D.groupby('dir')[['pair', 'ilisi', 'nmi', 'ari', 'clisi', 'kbet', 'S4', 'S5', 'S6']].mean().round(3)
    open(os.path.join(OUT, 'loto.md'), 'w').write('\n'.join(md) + '\n\n' + means.to_markdown() + '\n')
    print('\n'.join(md)); print(means.to_string())


if __name__ == '__main__':
    main()
