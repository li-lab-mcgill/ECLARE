"""
Fig. 5 candidate embeddings (2026-11-13): which KD-CLIP student embeddings give a healthy (non-collapsed) PFC_Zhu x MDD ExN
co-embedding that looks as much as possible like the published Fig. 5b.

Every arm is embedded on the 27,099 published Fig. 5 nuclei and processed with the published recipe (dev_mdd.build_graph: PCA 30,
PCs to 66% variance, 200-NN, Leiden 0.6; UMAP random_state 0; developmental label = majority of the 10 nearest PFC_Zhu nuclei).
Arms (skipped when the model is missing; resumable per arm):
  PUB          the stored published embedding (dropout on, as published), recomputed with the recipe (sanity check vs the stored graph)
  P_on/off/pre published model kd_clip_mdd_07185908: dropout on (seed 0) / eval / eval pre-activation (final ReLU removed, then L2)
  T_off, T_on  the PFC_Zhu CLIP teacher clip_mdd_04163347 of every Fig. 5 student (eval mode, as used for distillation; one dropout draw)
  P_mc, R<k>_mc  mean of 16 dropout draws (seeds 0-15), then L2: a deterministic version of the published (dropout-on) inference
  R<k>_off     published-regime retrains dmpub<k> (eval); R0_on dropout on
  N<k>, N<k>_pre  new-regime retrains dmnew<k> (dropout 0 + MMD 10; eval, and pre-activation)
  <cfg><k>     collapse-fix retrains of run_collapse_fig5.sh (eval; dmpublin also dropout on)
  dm{L,F}w<w>s<k>[_on]  run_look_fig5.sh: dropout 0.3 + clean-pass MMD weight w, learned (L) / fixed (F) temperatures (eval; _on = one draw);
               further configs: env LOOK_EXTRA="cfg ...", seeds per config: env LOOK_SEEDS (default 3)
  T_<id>       teachers of run_teacher_fig5.sh (env TEACHER_EXTRA="<id> ..."), eval mode; their students = LOOK_EXTRA "<id><S>"
Per arm:
  collapse     median active units, nuclei with <= 3 active, nuclei on a shared identical point (per dataset x modality, then pooled)
  similarity   to the published Fig. 5 co-embedding (stored file: its graph, Leiden, UMAP, imputed labels):
               knn30_jaccard   mean Jaccard of each nucleus's 30 nearest neighbours (graph PCA space) with its published neighbours
               leiden_ari      ARI of the new Leiden partition with the published one (all nuclei; MDD only)
               label_agree     MDD imputed developmental label = published imputed label
               paga_rho        Spearman of PAGA connectivities between the published Leiden clusters, MDD subgraph, vs published
               layout_rho      Spearman of UMAP distances between published-cluster centroids (by dataset) vs the published UMAP
  quality      pt_smooth_{mdd,dev}  Spearman of ordinal pseudotime with the mean of its 30 neighbours (within dataset)
               dev_purity           PFC_Zhu nuclei: share of the 30 nearest PFC_Zhu neighbours with the same developmental label
               mix_modality, mix_pfc_zhu  MDD nuclei: share of 30 neighbours from the other modality / from PFC_Zhu (inflated by ties)
  panel        Fig. 5b layout (developmental data / MDD imputed / MDD PAGA with label pies), UMAP Procrustes-aligned to the published one
  python fig5_candidates.py [--arms ...] [--workers 4] -> $OUTPATH/downstream/dev_mdd/collapse/{arms/<arm>.{json,npy,png}, candidates.csv,
                                                         contact_sheet.png}
"""
import os
import sys
import json
import argparse
import warnings

os.environ['OPENBLAS_NUM_THREADS'] = '2'; os.environ['OMP_NUM_THREADS'] = '2'; os.environ['MKL_NUM_THREADS'] = '2'
os.environ['MKL_THREADING_LAYER'] = 'GNU'; os.environ.setdefault('MPLBACKEND', 'Agg')
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import anndata
import scanpy as sc
import matplotlib.pyplot as plt
from collections import Counter
from scipy.stats import spearmanr
from scipy.spatial import procrustes
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env, load_student, embed
from dev_mdd import load_reference, raw_features, build_graph

_, OUTPATH, _ = setup_env()
OUT = os.path.join(OUTPATH, 'downstream', 'dev_mdd', 'collapse')
ARMS_DIR = os.path.join(OUT, 'arms')
DEV = ['RG', 'IPC', 'EN-fetal-early', 'EN-fetal-late', 'EN']
COL = dict(zip(DEV, ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']))
PUBK = 'kd_clip_mdd_07185908'
LOOK = ['dmLw1s', 'dmLw3s', 'dmLw10s', 'dmFw1s', 'dmFw3s', 'dmFw0s', 'dmLw003s', 'dmLw01s', 'dmLw03s', 'dmLx1s', 'dmLx10s', 'dmFx10s', 'dmA256s', 'dmA256c003s', 'dmA256c1s', 'dmA128l3s', 'dmA128l3c003s', 'dmA128l1s', 'dmA128l2s', 'dmA64l1s', 'dmA64l2s', 'dmA256l1s', 'dmA96l3s', 'dmA192l3s', 'dmA128l4s', 'dmA128l3c0003s', 'dmA128l3c001s']  # run_look_fig5.sh (dropout 0.3 + clean-pass MMD; 2026-11-15)
FIX = ['dmlin', 'dmp1c', 'dmp1clin', 'dmp3c', 'dmp3clin', 'dmlinnm', 'dmpublin', 'dmlinx', 'dmlinx30', 'dmp3clinx']  # run_collapse_fig5{,b}.sh


def arm_table():
    """name -> (job or None for stored, mode on/off/pre/mc)"""
    t = {'PUB': (None, 'stored'), 'P_on': (PUBK, 'on'), 'P_off': (PUBK, 'off'), 'P_pre': (PUBK, 'pre'), 'R0_on': ('kd_clip_mdd_dmpub0', 'on')}
    for k in range(3):
        t[f'R{k}_off'] = (f'kd_clip_mdd_dmpub{k}', 'off')
        t[f'N{k}'] = (f'kd_clip_mdd_dmnew{k}', 'off'); t[f'N{k}_pre'] = (f'kd_clip_mdd_dmnew{k}', 'pre')
        for c in FIX:
            t[f'{c}{k}'] = (f'kd_clip_mdd_{c}{k}', 'off')
        t[f'dmpublin{k}_on'] = (f'kd_clip_mdd_dmpublin{k}', 'on')
        for c in ['dmp1c', 'dmp1clin', 'dmp3c', 'dmp3clin', 'dmpublin', 'dmp3clinx']:  # dropout-trained fixes: MC-dropout mean and single draw
            t[f'{c}{k}_mc'] = (f'kd_clip_mdd_{c}{k}', 'mc')
            if c != 'dmpublin':
                t[f'{c}{k}_on'] = (f'kd_clip_mdd_{c}{k}', 'on')
        t[f'R{k}_mc'] = (f'kd_clip_mdd_dmpub{k}', 'mc')
        if k:
            t[f'R{k}_on'] = (f'kd_clip_mdd_dmpub{k}', 'on')
    import glob
    look = sorted({os.path.basename(d)[len('kd_clip_mdd_'):-1] for c in LOOK for d in glob.glob(os.path.join(OUTPATH, f'kd_clip_mdd_{c}[0-9]'))} | set(LOOK),
                  key=lambda c: (LOOK.index(c) if c in LOOK else 99, c))
    for c in look + [x for x in os.environ.get('LOOK_EXTRA', '').split() if x not in look]:  # single dropout draw (seed 0) and eval mode
        for k in range(int(os.environ.get('LOOK_SEEDS', 3))):
            t[f'{c}{k}_on'] = (f'kd_clip_mdd_{c}{k}', 'on'); t[f'{c}{k}'] = (f'kd_clip_mdd_{c}{k}', 'off')
    t['T_off'] = ('clip_mdd_04163347', 'off'); t['T_on'] = ('clip_mdd_04163347', 'on')  # PFC_Zhu CLIP teacher (eval mode as in distillation; one draw)
    for tid in os.environ.get('TEACHER_EXTRA', '').split():  # retrained teachers (run_teacher_fig5.sh), eval mode: arm T_<id>
        t[f'T_{tid}'] = (f'clip_mdd_{tid}', 'off')
    t['P_mc'] = (PUBK, 'mc')  # deterministic version of the published inference: mean of 16 dropout draws, then L2
    return t


def latents(job, mode, ref, feats):
    if job is None:
        return np.asarray(ref.X, dtype=np.float32)
    model, _ = load_student(f'{job}:MDD/PFC_Zhu:0')
    if mode == 'pre':  # drop the final ReLU (+ its dropout) of each encoder
        import torch
        for attr in ['rna_to_core', 'atac_to_core']:
            layers = list(getattr(model, attr))
            if isinstance(layers[-2], torch.nn.ReLU):
                setattr(model, attr, torch.nn.Sequential(*layers[:-2]))
    X = np.zeros((ref.n_obs, model.rna_to_core[0].out_features), dtype=np.float32)
    for (st, m), (mask, sub) in feats.items():
        draws = range(16) if mode == 'mc' else [0]
        acc = 0
        for seed in draws:
            z, za = embed(model, sub if m == 'RNA' else None, sub if m == 'ATAC' else None, dropout=(mode in ('on', 'mc')), seed=seed)
            acc = acc + (z if m == 'RNA' else za).numpy()
        X[mask] = acc / len(draws)
    if mode == 'mc':
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return X


def collapse(X, obs):
    act = (np.abs(X) > 1e-6).sum(1)
    _, inv, cnt = np.unique(np.round(X, 4), axis=0, return_inverse=True, return_counts=True)
    dup = cnt[np.asarray(inv).ravel()] > 1
    r = dict(med_active=float(np.median(act)), frac_le3=float((act <= 3).mean()), frac_zero=float((act == 0).mean()),
             frac_dup=float(dup.mean()), largest_dup=int(cnt.max()), dim=int(X.shape[1]))
    for (st, m), g in obs.groupby(['source_or_target', 'modality'], observed=True).indices.items():
        r[f'frac_dup_{st}_{m}'] = float(dup[g].mean())
    return r


def label_transfer(G, src, lab, k=10):
    """positional version of dev_mdd.label_transfer (the stored file has duplicate obs names across modalities)"""
    G = G.tocsr(); out = np.full(G.shape[0], None, dtype=object)
    for i in np.where(~src)[0]:
        idx, d = G[i].indices, G[i].data
        keep = src[idx]; idx, d = idx[keep], d[keep]
        if idx.size:
            out[i] = Counter(lab[idx[np.argsort(d)[:k]]]).most_common(1)[0][0]
    return out


def paga_conn(ad_sub, groups):
    a = anndata.AnnData(X=np.zeros((ad_sub.n_obs, 1), dtype=np.float32), obs=pd.DataFrame({'g': pd.Categorical(groups)}, index=np.arange(ad_sub.n_obs).astype(str)))
    a.obsp['connectivities'] = ad_sub.obsp['connectivities']; a.obsp['distances'] = ad_sub.obsp['distances']
    a.uns['neighbors'] = {'connectivities_key': 'connectivities', 'distances_key': 'distances', 'params': {'method': 'umap', 'n_neighbors': 200}}
    sc.tl.paga(a, groups='g')
    return a.obs['g'].cat.categories.tolist(), a.uns['paga']['connectivities'].toarray()


def centroid_dist(U, groups):
    keys = sorted(set(groups))
    C = np.array([U[groups == k].mean(0) for k in keys])
    D = np.sqrt(((C[:, None] - C[None]) ** 2).sum(-1))
    return keys, D[np.triu_indices(len(keys), 1)]


def knn(P, k=30):
    return NearestNeighbors(n_neighbors=k + 1).fit(P).kneighbors(P, return_distance=False)[:, 1:]


class Reference:
    def __init__(self, ref):
        self.obs = ref.obs
        self.src = (ref.obs.source_or_target == 'source').values
        self.lab = ref.obs.ClustersMapped.astype(str).values
        self.leiden = ref.obs.leiden.astype(str).values
        self.imputed = ref.obs.most_common_cluster.astype(object).values
        self.umap = ref.obsm['X_umap']
        self.nn = knn(ref.obsm['X_pca'][:, :ref.uns['neighbors']['params']['n_pcs']])
        tgt = ~self.src
        sub = ref[tgt]
        self.paga_keys, self.paga = paga_conn(sub, self.leiden[tgt])
        self.groups = np.char.add(self.leiden.astype(str), np.where(self.src, '_dev', '_mdd'))
        self.cent_keys, self.cent = centroid_dist(self.umap, self.groups)


def analyse(name, X, R):
    obs = R.obs
    ad = anndata.AnnData(X=X.copy(), obs=obs[['ClustersMapped', 'modality', 'ordinal_pseudotime', 'source_or_target', 'Condition']].copy())
    ad.obs_names = np.arange(ad.n_obs).astype(str)
    res = dict(arm=name, **collapse(X, obs))
    res['n_pcs'] = build_graph(ad); sc.tl.umap(ad, random_state=0)
    lei = ad.obs.leiden.astype(str).values; src = R.src; tgt = ~src
    imp = label_transfer(ad.obsp['distances'], src, R.lab)
    ## similarity to the published embedding
    nn = knn(ad.obsm['X_pca'][:, :res['n_pcs']])
    res['knn30_jaccard'] = float(np.mean([len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(nn, R.nn)]))
    res['leiden_ari'] = float(adjusted_rand_score(R.leiden, lei)); res['leiden_ari_mdd'] = float(adjusted_rand_score(R.leiden[tgt], lei[tgt]))
    res['n_leiden'] = int(len(set(lei)))
    ok = tgt & pd.notna(R.imputed) & pd.notna(imp)
    res['label_agree'] = float((imp[ok] == R.imputed[ok]).mean())
    keys, Pc = paga_conn(ad[tgt], R.leiden[tgt]); assert keys == R.paga_keys
    iu = np.triu_indices(len(keys), 1)
    res['paga_rho'] = float(spearmanr(Pc[iu], R.paga[iu]).correlation)
    _, Cd = centroid_dist(ad.obsm['X_umap'], R.groups)
    res['layout_rho'] = float(spearmanr(Cd, R.cent).correlation)
    ## quality
    pt = obs.ordinal_pseudotime.values.astype(float)
    for part, m in [('mdd', tgt), ('dev', src)]:
        P = ad.obsm['X_pca'][m, :res['n_pcs']]; nnp = knn(P)
        res[f'pt_smooth_{part}'] = float(spearmanr(pt[m], pt[m][nnp].mean(1)).correlation)
        if part == 'dev':
            res['dev_purity'] = float((R.lab[m][nnp] == R.lab[m][:, None]).mean())
    mod, st = obs.modality.values.astype(str), obs.source_or_target.values.astype(str)
    nt = nn[tgt]
    res['mix_modality'] = float((mod[nt] != mod[tgt][:, None]).mean()); res['mix_pfc_zhu'] = float((st[nt] == 'source').mean())
    res['imputed_postnatal_EN'] = float((imp[tgt] == 'EN').mean())
    ## Procrustes-align the UMAP to the published one (axes of UMAP are arbitrary)
    U = ad.obsm['X_umap']; mu_p, mu_u = R.umap.mean(0), U.mean(0)
    A, B = R.umap - mu_p, U - mu_u
    u, s, vt = np.linalg.svd(B.T @ A); Rot = u @ vt; scale = s.sum() / (B ** 2).sum()
    Ua = scale * B @ Rot + mu_p
    res['procrustes_disparity'] = float(procrustes(R.umap, U)[2])
    return res, Ua, lei, imp, ad


def panel(ax3, Ua, lei, imp, R, tgt_mask, paga, title=None):
    """paga = (cluster keys, PAGA connectivities) of the MDD subgraph; edges above 0.05 drawn, width by connectivity"""
    src = ~tgt_mask
    ax = ax3[0]
    order = np.random.default_rng(0).permutation(np.where(src)[0])
    ax.scatter(Ua[order, 0], Ua[order, 1], c=[COL.get(l, '#bbbbbb') for l in R.lab[order]], s=0.6, lw=0, rasterized=True)
    ax.set_title('developmental data' if title is None else title, fontsize=9, loc='left')
    ax = ax3[1]
    order = np.random.default_rng(1).permutation(np.where(tgt_mask)[0])
    ax.scatter(Ua[order, 0], Ua[order, 1], c=[COL.get(l, '#bbbbbb') for l in imp[order]], s=0.6, lw=0, rasterized=True)
    ax.set_title('MDD data (imputed)', fontsize=9, loc='left')
    ax = ax3[2]
    t = np.where(tgt_mask)[0]
    keys, Pc = paga
    cents = {k: Ua[t][lei[t] == k].mean(0) for k in keys}
    span = np.ptp(Ua[t], axis=0).max()
    thr = 0.05
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            w = Pc[i, j]
            if w > thr:
                a, b = cents[keys[i]], cents[keys[j]]
                ax.plot([a[0], b[0]], [a[1], b[1]], color='black', lw=0.4 + 3.6 * w / Pc.max(), zorder=1, solid_capstyle='round')
    n = {k: (lei[t] == k).sum() for k in keys}
    for k in keys:
        lab = imp[t][lei[t] == k]; c = Counter([l for l in lab if l is not None])
        fr = np.array([c.get(d, 0) for d in DEV], dtype=float)
        if fr.sum() == 0:
            continue
        r = span * (0.03 + 0.03 * np.sqrt(n[k] / max(n.values())))
        start = 90.0
        for d, f in zip(DEV, fr / fr.sum()):
            if f > 0:
                ax.add_patch(plt.matplotlib.patches.Wedge(cents[k], r, start, start + 360 * f, facecolor=COL[d], edgecolor='white', lw=0.3, zorder=2))
                start += 360 * f
    ax.set_xlim(*ax3[1].get_xlim()); ax.set_ylim(*ax3[1].get_ylim())
    ax.set_title('MDD data - PAGA graph', fontsize=9, loc='left')
    for a in ax3:
        a.set_xticks([]); a.set_yticks([]); a.set_aspect('equal', adjustable='datalim')
        for s in ['top', 'right']:
            a.spines[s].set_visible(False)


def run_arm(args):
    name, (job, mode) = args
    js = os.path.join(ARMS_DIR, f'{name}.json')
    if os.path.exists(js):
        return json.load(open(js))
    if job is not None and not os.path.exists(os.path.join(OUTPATH, job, 'MDD', 'PFC_Zhu', '0', 'model_uri.txt')):  # (teacher: same layout)
        return None
    X = latents(job, mode, REF, FEATS)
    np.save(os.path.join(ARMS_DIR, f'{name}.npy'), X)
    res, Ua, lei, imp, ad = analyse(name, X, R)
    res.update(job=job, mode=mode)
    np.save(os.path.join(ARMS_DIR, f'{name}_umap.npy'), Ua)
    pd.DataFrame({'leiden': lei, 'imputed': imp}).to_csv(os.path.join(ARMS_DIR, f'{name}_labels.csv.gz'), index=False)
    t = np.where(~R.src)[0]
    keys, Pc = paga_conn(ad[t], lei[t])
    np.savez(os.path.join(ARMS_DIR, f'{name}_paga.npz'), keys=np.array(keys), conn=Pc)
    arm_figure(name, res, Ua, lei, imp, (keys, Pc))
    json.dump(res, open(js, 'w'), indent=1)
    print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in res.items()}, flush=True)
    return res


def arm_figure(name, res, Ua, lei, imp, paga):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    panel(axes, Ua, lei, imp, R, ~R.src, paga)
    fig.suptitle(f'{name} ({res.get("job") or "stored published"}, {res.get("mode")}): knn30 J {res["knn30_jaccard"]:.2f}, Leiden ARI '
                 f'{res["leiden_ari"]:.2f}, PAGA rho {res["paga_rho"]:.2f}, layout rho {res["layout_rho"]:.2f}, dup {res["frac_dup"]:.0%}, '
                 f'median active {res["med_active"]:.0f}/{res["dim"]}', fontsize=8, x=0.01, ha='left')
    fig.tight_layout(); fig.savefig(os.path.join(ARMS_DIR, f'{name}.png'), dpi=150); plt.close(fig)


def replot(name):
    """redraw an arm's panel from its saved UMAP, labels and PAGA matrix"""
    res = json.load(open(os.path.join(ARMS_DIR, f'{name}.json')))
    Ua = np.load(os.path.join(ARMS_DIR, f'{name}_umap.npy'))
    lab = pd.read_csv(os.path.join(ARMS_DIR, f'{name}_labels.csv.gz'), dtype=str)
    imp = lab.imputed.where(lab.imputed.notna(), None).values.astype(object)
    z = np.load(os.path.join(ARMS_DIR, f'{name}_paga.npz'))
    arm_figure(name, res, Ua, lab.leiden.values.astype(str), imp, (list(z['keys'].astype(str)), z['conn']))


def reference_panel():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    panel(axes, R.umap, R.leiden, R.imputed, R, ~R.src, (R.paga_keys, R.paga))
    fig.suptitle('Published Fig. 5b (stored embedding, graph, Leiden and UMAP), redrawn', fontsize=8, x=0.01, ha='left')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'published_redrawn.png'), dpi=150); plt.close(fig)


def contact_sheet(df):
    from matplotlib.image import imread
    names = ['published'] + df.arm.tolist()
    paths = [os.path.join(OUT, 'published_redrawn.png')] + [os.path.join(ARMS_DIR, f'{a}.png') for a in df.arm]
    n = len(names); ncol = 2; nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(22, 3.7 * nrow))
    for ax in axes.ravel():
        ax.axis('off')
    for ax, p in zip(axes.ravel(), paths):
        if os.path.exists(p):
            ax.imshow(imread(p))
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'contact_sheet.png'), dpi=80); plt.close(fig)


def main():
    global REF, FEATS, R
    p = argparse.ArgumentParser()
    p.add_argument('--arms', nargs='+', default=None)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--replot', action='store_true', help='only redraw the panels of finished arms and the contact sheet')
    a = p.parse_args()
    os.makedirs(ARMS_DIR, exist_ok=True)
    REF = load_reference(); R = Reference(REF)
    reference_panel()
    if a.replot:
        for f in sorted(os.listdir(ARMS_DIR)):
            if f.endswith('.json') and os.path.exists(os.path.join(ARMS_DIR, f.replace('.json', '_paga.npz'))):
                replot(f[:-5])
    FEATS = raw_features(REF) if not a.replot else None
    tab = arm_table()
    items = [(n, tab[n]) for n in (a.arms or tab)]
    import multiprocessing as mp
    if not a.replot:
        with mp.get_context('fork').Pool(a.workers) as pool:
            res = [r for r in pool.map(run_arm, items, chunksize=1) if r is not None]
    allres = [json.load(open(os.path.join(ARMS_DIR, f))) for f in sorted(os.listdir(ARMS_DIR)) if f.endswith('.json')]
    df = pd.DataFrame(allres)
    order = [n for n in tab if n in set(df.arm)]
    df = df.set_index('arm').loc[order].reset_index()
    sim = ['leiden_ari', 'label_agree', 'paga_rho', 'layout_rho']  # knn30_jaccard is noise-dominated (published model re-run: 0.004)
    df['similarity'] = df[sim].rank(pct=True).mean(1)
    df.to_csv(os.path.join(OUT, 'candidates.csv'), index=False)
    contact_sheet(df)
    pd.set_option('display.width', 250)
    print(df[['arm', 'med_active', 'frac_le3', 'frac_dup'] + sim + ['pt_smooth_mdd', 'dev_purity', 'mix_modality', 'mix_pfc_zhu', 'similarity']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
