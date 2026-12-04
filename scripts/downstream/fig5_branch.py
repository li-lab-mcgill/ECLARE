"""
Fig. 5 branch search (2026-11-30): which KD-CLIP student / inference mode recreates the published Fig. 5b L2/3 and L4-6 branches of the
MDD ExN nuclei (two branches from a common low-pseudotime root), as close as possible to the published embedding.

Arms are given as <name>=<job>:<mode> (job = output folder of a KD-CLIP MDD student, e.g. kd_clip_mdd_dmLw003s0; 'PUB' = stored published
embedding). Modes:
  off        eval mode (dropout off; deterministic)
  on / onS   one dropout draw (torch seed 0 / S), as the published inference
  mcK        mean of K dropout draws (seeds 0..K-1), then L2 (deterministic for large K)
  pX         one dropout draw with the dropout probability of every dropout layer set to X at inference (seed 0)
Per arm (published recipe for every graph: PCA 30, PCs to 66% variance, 200-NN, Leiden 0.6, UMAP random_state 0):
  joint      PFC_Zhu + MDD co-embedding: the fig5_candidates.py metrics (layout_rho, paga_rho, label_agree, leiden_ari, mix_modality, ...)
  MDD only   graph and UMAP of the MDD latents alone, as look/mdd_umaps.png:
             mdd_layout_rho   Spearman of MDD-only UMAP distances between the centroids of the published Leiden clusters (MDD nuclei)
                              vs the published MDD-only UMAP (look/mdd_only_umap_PUB.npy)
             xmod_layer_bacc  layered nuclei (upper L23/L24 vs deep L46/L56; the original subclusters were defined per modality): balanced
                              accuracy of the majority layer group of the 30 nearest nuclei of the OTHER modality (MDD-only PCA space);
                              0.5 = branches not shared across modalities
             layer_bacc       same with the 30 nearest nuclei of the same modality
             mix_mod_mdd      share of the 30 nearest MDD neighbours from the other modality
             strand           median local anisotropy of the MDD-only UMAP (1 - lambda2/lambda1 of the 50 nearest points in 2-D):
                              ~0.3-0.4 = thick ribbons (published), -> 1 = thin strings (spaghetti)
             n_pcs_mdd
  panels     row of 6 panels: joint (PFC_Zhu cell type, MDD imputed label) and MDD only (imputed label, layer, modality, pseudotime)
  python fig5_branch.py --arms NAME=JOB:MODE ... [--workers 4] [--sheet out.png --rows NAME ...]
  -> $OUTPATH/downstream/dev_mdd/branch/{arms/<name>.{json,npy,_umap.npy,_mdd_umap.npy,_labels.csv.gz,_row.png}, branch.csv}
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
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import setup_env, load_student, embed
from dev_mdd import load_reference, raw_features, build_graph
import fig5_candidates as fc

## display variant (env FIG5_NPCS=N): fixed number of PCs for the graphs instead of the 66%-variance rule (published embedding: 8)
if os.environ.get('FIG5_NPCS'):
    def build_graph(ad, n_neighbors=200, seed=0, _n=int(os.environ['FIG5_NPCS'])):
        sc.pp.pca(ad, n_comps=30, random_state=seed)
        sc.pp.neighbors(ad, n_neighbors=n_neighbors, n_pcs=_n, use_rep='X_pca', method='umap', random_state=seed)
        sc.tl.leiden(ad, resolution=0.6, random_state=seed)
        return _n
    fc.build_graph = build_graph

_, OUTPATH, _ = setup_env()
OUT = os.path.join(OUTPATH, 'downstream', 'dev_mdd', 'branch')
ARMS_DIR = os.path.join(OUT, 'arms')
LOOK = os.path.join(OUTPATH, 'downstream', 'dev_mdd', 'look')
DEV = fc.DEV; COL = fc.COL
MODCOL = {'RNA': '#4c72b0', 'ATAC': '#dd8452'}
LAYERS = ['L23', 'L24', 'L35', 'L46', 'L56', 'none']
LCOL = dict(zip(LAYERS, ['#1b9e77', '#66c2a5', '#e6ab02', '#d95f02', '#7570b3', '#bbbbbb']))
GROUP = {'L23': 'upper', 'L24': 'upper', 'L46': 'deep', 'L56': 'deep'}


def parse_arm(s):
    name, spec = s.split('=', 1)
    job, mode = spec.rsplit(':', 1)
    return name, (None if job == 'PUB' else job), mode


def latents(job, mode, ref, feats):
    if job is None:
        return np.asarray(ref.X, dtype=np.float32)
    import torch
    model, _ = load_student(f'{job}:MDD/PFC_Zhu:0')
    if mode == 'off':
        draws, dropout = [0], False
    elif mode == 'on':
        draws, dropout = [0], True
    elif mode.startswith('on'):
        draws, dropout = [int(mode[2:])], True
    elif mode.startswith('mc'):
        draws, dropout = list(range(int(mode[2:]))), True
    elif mode.startswith('p'):
        for mod in model.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.p = float(mode[1:])
        draws, dropout = [0], True
    else:
        raise ValueError(mode)
    X = None
    for (st, m), (mask, sub) in feats.items():
        acc = 0
        for seed in draws:
            z, za = embed(model, sub if m == 'RNA' else None, sub if m == 'ATAC' else None, dropout=dropout, seed=seed)
            acc = acc + (z if m == 'RNA' else za).numpy()
        if X is None:
            X = np.zeros((ref.n_obs, acc.shape[1]), dtype=np.float32)
        X[mask] = acc / len(draws)
    if len(draws) > 1:
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return X


def strand_index(U, k=50):
    nn = NearestNeighbors(n_neighbors=k).fit(U).kneighbors(U, return_distance=False)
    P = U[nn] - U[nn].mean(1, keepdims=True)
    C = np.einsum('nki,nkj->nij', P, P) / k
    ev = np.linalg.eigvalsh(C)  # ascending
    return float(np.median(1 - ev[:, 0] / np.maximum(ev[:, 1], 1e-12)))


def layer_bacc(P, mod, grp, cross):
    """balanced accuracy (upper vs deep) of the majority group of the 30 nearest layered nuclei of the other (cross) / same modality"""
    accs = []
    for m in ['RNA', 'ATAC']:
        q = (mod == m) & (grp != '')
        r = ((mod != m) if cross else (mod == m)) & (grp != '')
        nn = NearestNeighbors(n_neighbors=30 + (0 if cross else 1)).fit(P[r]).kneighbors(P[q], return_distance=False)
        if not cross:
            nn = nn[:, 1:]
        frac_upper = (grp[r][nn] == 'upper').mean(1)
        pred = np.where(frac_upper >= 0.5, 'upper', 'deep'); g = grp[q]
        accs.append(np.mean([np.mean(pred[g == c] == c) for c in ['upper', 'deep']]))
    return float(np.mean(accs))


def mdd_only(name, X, ctx):
    tgt = ctx['tgt']
    ad = anndata.AnnData(X=X[tgt].astype(np.float32))
    n_pcs = build_graph(ad); sc.tl.umap(ad, random_state=0)
    U = ad.obsm['X_umap']; P = ad.obsm['X_pca'][:, :n_pcs]
    res = dict(n_pcs_mdd=int(n_pcs))
    mod, grp = ctx['mod'], ctx['grp']
    nn = NearestNeighbors(n_neighbors=31).fit(P).kneighbors(P, return_distance=False)[:, 1:]
    res['mix_mod_mdd'] = float((mod[nn] != mod[:, None]).mean())
    res['xmod_layer_bacc'] = layer_bacc(P, mod, grp, cross=True)
    res['layer_bacc'] = layer_bacc(P, mod, grp, cross=False)
    res['strand'] = strand_index(U)
    _, D = fc.centroid_dist(U, ctx['pub_leiden_mdd'])
    res['mdd_layout_rho'] = float(spearmanr(D, ctx['pub_mdd_cent']).correlation)
    return res, U


def scatter(ax, U, c, title, cmap=None):
    o = np.random.default_rng(0).permutation(len(U))
    sca = ax.scatter(U[o, 0], U[o, 1], c=c[o], cmap=cmap, s=2, lw=0, rasterized=True)
    ax.set_title(title, fontsize=8, loc='left'); ax.set_xticks([]); ax.set_yticks([])
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    return sca


def draw_row(axs, name, Uj, Um, imp, ctx):
    src, tgt = ctx['src'], ctx['tgt']
    scatter(axs[0], Uj[src], np.array([COL.get(l, '#bbbbbb') for l in ctx['lab'][src]]), 'joint: PFC_Zhu cell type')
    icol = np.array([COL.get(l, '#bbbbbb') for l in imp[tgt]])
    scatter(axs[1], Uj[tgt], icol, 'joint: MDD imputed label')
    scatter(axs[2], Um, icol, 'MDD only: imputed label')
    scatter(axs[3], Um, np.array([LCOL[l] for l in ctx['layer']]), 'MDD only: layer of original subcluster')
    scatter(axs[4], Um, np.array([MODCOL[m] for m in ctx['mod']]), 'MDD only: modality')
    scatter(axs[5], Um, ctx['pt'], 'MDD only: ordinal pseudotime', cmap='viridis')


def title_of(res):
    return (f"{res['arm']} ({res.get('job') or 'stored published'}, {res.get('mode')}): joint layout rho {res['layout_rho']:.2f}, "
            f"PAGA rho {res['paga_rho']:.2f}, label agree {res['label_agree']:.2f}, MDD mix {res['mix_modality']:.2f} | MDD-only layout rho "
            f"{res['mdd_layout_rho']:.2f}, cross-modal layer bacc {res['xmod_layer_bacc']:.2f}, strand {res['strand']:.2f}, PCs {res['n_pcs']}/{res['n_pcs_mdd']}")


def run_arm(item):
    name, job, mode = item
    js = os.path.join(ARMS_DIR, f'{name}.json')
    if os.path.exists(js):
        return json.load(open(js))
    if job is not None and not os.path.exists(os.path.join(OUTPATH, job, 'MDD', 'PFC_Zhu', '0', 'model_uri.txt')):
        print('missing', name, job, flush=True)
        return None
    try:  # claim the arm (several evaluations may run at once)
        os.close(os.open(os.path.join(ARMS_DIR, f'{name}.lock'), os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        print('claimed elsewhere', name, flush=True)
        return None
    f = os.path.join(ARMS_DIR, f'{name}.npy')
    X = np.load(f) if os.path.exists(f) else latents(job, mode, REF, FEATS)
    np.save(f, X)
    res, Ua, lei, imp, ad = fc.analyse(name, X, R)
    if job is None:  # stored published embedding: its own stored UMAP for the panels
        Ua = R.umap
    r2, Um = mdd_only(name, X, CTX)
    res.update(r2); res.update(job=job, mode=mode)
    np.save(os.path.join(ARMS_DIR, f'{name}_umap.npy'), Ua); np.save(os.path.join(ARMS_DIR, f'{name}_mdd_umap.npy'), Um)
    pd.DataFrame({'leiden': lei, 'imputed': imp}).to_csv(os.path.join(ARMS_DIR, f'{name}_labels.csv.gz'), index=False)
    fig, axs = plt.subplots(1, 6, figsize=(24, 4.2), layout='constrained')
    draw_row(axs, name, Ua, Um, imp, CTX)
    fig.suptitle(title_of(res), fontsize=9, x=0.005, ha='left')
    fig.savefig(os.path.join(ARMS_DIR, f'{name}_row.png'), dpi=70); plt.close(fig)
    json.dump(res, open(js, 'w'), indent=1)
    print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in res.items() if k in KEYS}, flush=True)
    return res


KEYS = ['n_pcs', 'n_pcs_mdd', 'layout_rho', 'paga_rho', 'label_agree', 'mix_modality', 'mdd_layout_rho', 'xmod_layer_bacc', 'layer_bacc',
        'mix_mod_mdd', 'strand', 'frac_zero', 'imputed_postnatal_EN']


def sheet(rows, out, titles=None, dpi=75):
    fig = plt.figure(figsize=(24, 4.3 * len(rows)), layout='constrained')
    subf = np.atleast_1d(fig.subfigures(len(rows), 1))
    for sf, name in zip(subf, rows):
        res = json.load(open(os.path.join(ARMS_DIR, f'{name}.json')))
        Ua = np.load(os.path.join(ARMS_DIR, f'{name}_umap.npy')); Um = np.load(os.path.join(ARMS_DIR, f'{name}_mdd_umap.npy'))
        lab = pd.read_csv(os.path.join(ARMS_DIR, f'{name}_labels.csv.gz'), dtype=str)
        imp = lab.imputed.where(lab.imputed.notna(), None).values.astype(object)
        axs = sf.subplots(1, 6)
        draw_row(axs, name, Ua, Um, imp, CTX)
        sf.suptitle((titles or {}).get(name, '') + ('\n' if titles and name in titles else '') + title_of(res), fontsize=9, x=0.005, ha='left',
                    fontweight='bold' if titles and name in titles else 'normal')
    h = [plt.Line2D([], [], ls='', marker='o', color=COL[d], label=d) for d in DEV] + \
        [plt.Line2D([], [], ls='', marker='o', color=LCOL[l], label=l if l != 'none' else 'no layer') for l in LAYERS] + \
        [plt.Line2D([], [], ls='', marker='o', color=c, label=m) for m, c in MODCOL.items()]
    fig.legend(handles=h, loc='outside lower center', ncol=len(h), fontsize=9, frameon=False)
    fig.savefig(out if os.path.isabs(out) else os.path.join(OUT, out), dpi=dpi); plt.close(fig)


def context(ref, R):
    o = ref.obs; tgt = (o.source_or_target == 'target').values; src = ~tgt
    layer = o.SubClusters.astype(str).str.extract(r'_(L\d\d)_')[0].fillna('none').values[tgt]
    ctx = dict(tgt=tgt, src=src, layer=layer, grp=np.array([GROUP.get(l, '') for l in layer]), mod=o.modality.astype(str).values[tgt],
               pt=o.ordinal_pseudotime.values.astype(float)[tgt], lab=R.lab)
    ctx['pub_leiden_mdd'] = R.leiden[tgt]
    _, ctx['pub_mdd_cent'] = fc.centroid_dist(np.load(os.path.join(LOOK, 'mdd_only_umap_PUB.npy')), ctx['pub_leiden_mdd'])
    return ctx


def main():
    global REF, FEATS, R, CTX
    p = argparse.ArgumentParser()
    p.add_argument('--arms', nargs='*', default=[])
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--sheet', default=None); p.add_argument('--rows', nargs='*', default=None)
    p.add_argument('--titles', nargs='*', default=[], help='NAME="row title"'); p.add_argument('--dpi', type=int, default=75)
    a = p.parse_args()
    os.makedirs(ARMS_DIR, exist_ok=True)
    REF = load_reference(); R = fc.Reference(REF); CTX = context(REF, R)
    items = [parse_arm(s) for s in a.arms]
    todo = [it for it in items if not os.path.exists(os.path.join(ARMS_DIR, f'{it[0]}.json'))]
    if todo:
        FEATS = raw_features(REF)
        import multiprocessing as mp
        with mp.get_context('fork').Pool(a.workers) as pool:
            pool.map(run_arm, todo, chunksize=1)
    allres = [json.load(open(os.path.join(ARMS_DIR, f))) for f in sorted(os.listdir(ARMS_DIR)) if f.endswith('.json')]
    df = pd.DataFrame(allres)
    df.to_csv(os.path.join(OUT, 'branch.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
    print(df[['arm'] + KEYS].round(3).to_string(index=False))
    if a.sheet:
        sheet(a.rows or [it[0] for it in items], a.sheet, titles=dict(t.split('=', 1) for t in a.titles) or None, dpi=a.dpi)


if __name__ == '__main__':
    main()
