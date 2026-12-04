"""
Theme H (R1.m1, R2.6): batch-effect metrics of every embedding of the native-protocol targets, with scib-metrics (Luecken et al. 2022;
scib-metrics 0.5.1 Benchmarker, no min-max scaling), within each modality (the batch effects of interest are within-modality donor /
technical effects; modality mixing is reported separately), on the same evaluation nuclei for every method.
  batch removal   Silhouette batch (per cell type, 1 - |ASW|), iLISI (graph, scaled), kBET (per cell type), Graph connectivity,
                  PCR comparison (variance explained by batch, relative to the unintegrated embedding X_pre)
  bio             Isolated labels, KMeans NMI / ARI, Silhouette label, cLISI
  aggregates      Batch correction (mean of the 5), Bio conservation (mean of the 4 / 5), Total (0.4 batch + 0.6 bio)
X_pre (unintegrated): the target's own RNA PCA (50 PCs of 2000 HVGs) / ATAC LSI (components 2-51), fitted on the evaluation nuclei.
Batch keys: paired targets donor; MDD RNA techbatch (12 sequencing batches), chemistry (10x v2 / v3), donor; MDD ATAC techbatch (11),
donor; synthetic-batch inputs (--tag synb<L>): synbatch, donor. The first key of each list is the primary one (all metrics); the others
get the batch metrics only.
Rows: raw (= X_pre), raw + Harmony (per modality, primary key), every available method leaf (native benchmark 08111004, student_regime,
batch-aware runs), and post-hoc Harmony (primary key; joint RNA + ATAC embedding reduced to 50 PCs, harmonypy defaults) of the main methods.
Cross-modal metrics of every row (joint embedding): modality iLISI (k = 30, scaled) and, for paired targets, 1-FOSCTTM.
Resumable: rows already in $OUT/<tag>/rows/<target>_<rep>.csv are kept; only missing (method, source) rows are computed.
  python scib_eval.py --targets DLPFC_Anderson ... MDD --reps 0 1 2 [--tag native] [--n_jobs 2]
Output: $OUTPATH/batch_benchmark/<tag>/rows/<target>_<rep>.csv (one row per method x source x modality x batch key)
"""
import os
import sys
import glob
import time
from argparse import ArgumentParser

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
sys.path.insert(0, BENCH)
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from io_utils import native_splits, raw_path, OUTPATH, DATASETS, SourceFittedPCA, SourceFittedLSI, batch_labels, INPUTS_DIR
sys.path.insert(0, os.environ.get('HARMONY_LIB', '/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_setup/pylib_harmony'))

import numpy as np
import pandas as pd
import anndata as ad
import harmonypy
from sklearn.neighbors import NearestNeighbors
from scib_metrics import ilisi_knn, kbet
from scib_metrics.nearest_neighbors import NeighborsResults
from scib_metrics.benchmark import Benchmarker, BioConservation, BatchCorrection

ID = '08111004'
SR = os.path.join(OUTPATH, 'student_regime')
NEW = 'p0+mmd10+mid'
CONS = NEW + '+otfused+fraw'
LOSO = CONS + '+wloso'
## clean-pass family (2026-11-16): dropout 0.3 in training, modality MMD on a dropout-free pass, eval-mode inference
CLEAN = 'clean+mmd10+mid'
CCONS = CLEAN + '+otfused+fraw'
CLOSO = CCONS + '+wloso'
BB = os.path.join(OUTPATH, 'batch_benchmark')
BASELINES = [('GLUE', 'glue', 'none'), ('multiVI', 'multivi', 'ref'), ('Cobolt', 'cobolt', 'ref'), ('Seurat bridge', 'seurat_bridge', 'ref'),
             ('scJoint (label-supervised)', 'scjoint', 'none'), ('scDART', 'scdart', 'none'), ('scCross', 'sccross', 'none')]
## batch-aware runs (methods with their own batch correction; Theme H)
BATCH_AWARE = [('GLUE + batch (use_batch)', 'glue_batch', 'none'), ('multiVI + batch covariate', 'multivi_batch', 'ref'),
               ('Harmony (RNA + gene activity; modality + batch)', 'harmony_ga', 'none'),
               ('Harmony (RNA + gene activity; modality only)', 'harmony_ga_mod', 'none')]
## methods that also get post-hoc Harmony on their joint embedding
HARMONY_FOR = ['CLIP (teacher, zero-shot)', 'KD-CLIP, new regime', 'ECLARE, new regime (argmax OT)', 'ECLARE, new regime, consensus OT',
               'ECLARE, published regime (dropout off)', 'GLUE', 'multiVI', 'Seurat bridge',
               ## 2026-11-17: Fig. 2 candidates of both families (no-dropout / clean-pass)
               'ECLARE, new regime, LOSO consensus OT', 'KD-CLIP, clean-pass regime', 'ECLARE, clean-pass regime, consensus OT',
               'ECLARE, clean-pass regime, LOSO consensus OT',
               ## 2026-11-28 (user): post-hoc Harmony for every other method as well (baselines, batch-aware runs, batch-overlap students)
               'Cobolt', 'scJoint (label-supervised)', 'scDART', 'scCross', 'GLUE + batch (use_batch)', 'multiVI + batch covariate',
               'KD-CLIP, new regime + batch MMD 3', 'ECLARE, new regime, LOSO consensus OT + batch MMD 3']
## student batch-correction configs (student_native.py --batch_adv / --batch_mmd), discovered under student_regime
STUDENT_BATCH = {'badv': 'adversarial batch (GRL)', 'bmmd': 'batch MMD'}


def primary_keys(target, modality, tag):
    if tag.startswith('synb'):
        return ['synbatch', 'donor']
    if target == 'MDD':
        return ['techbatch', 'chemistry', 'donor'] if modality == 'rna' else ['techbatch', 'donor']
    return ['donor']


def method_leaves(T, r, root=OUTPATH, sr=SR, base_only=False):
    """[(method, group, source, leaf directory, latents file)] of every available embedding of target T, replicate r"""
    out = []
    L = lambda *p: os.path.join(*p)
    srcs = DATASETS if T == 'MDD' else [d for d in DATASETS if d != T]
    ## CLIP teachers: re-embedded on modified (synthetic-batch) inputs when present, else their own target latents
    clip_dir = f'clip_reembed_nat{ID}' if os.path.isdir(L(root, f'clip_reembed_nat{ID}')) else f'clip_teacher_nat{ID}'
    for s in srcs:
        out.append(('CLIP (teacher, zero-shot)', 'CLIP', s, L(root, clip_dir, T, s, str(r)), 'latents_target_eval.npz'))
        out.append(('CLIP + source-donor adversary (zero-shot)', 'CLIP', s, L(root, f'clip_badv_nat{ID}', T, s, str(r)), 'latents_target_eval.npz'))
    if T == 'MDD':
        for s in srcs:
            out += [('KD-CLIP, published model (dropout on)', 'KD-CLIP', s, L(root, f'pub_kdclip_nat{ID}', T, s, str(r)), 'latents_target_eval.npz'),
                    ('KD-CLIP, published model (dropout off)', 'KD-CLIP', s, L(root, f'pub_kdclip_nodropout_nat{ID}', T, s, str(r)), 'latents_target_eval.npz')]
        out += [('ECLARE, published model (dropout on)', 'ECLARE', 'all', L(root, f'pub_eclare_nat{ID}', T, 'all', str(r)), 'latents_target_eval.npz'),
                ('ECLARE, published model (dropout off)', 'ECLARE', 'all', L(root, f'pub_eclare_nodropout_nat{ID}', T, 'all', str(r)), 'latents_target_eval.npz')]
    else:
        for s in srcs:
            out += [('KD-CLIP, published regime (dropout on)', 'KD-CLIP', s, L(root, f'kdclip_nat{ID}', T, s, str(r)), 'latents_target_eval.npz'),
                    ('KD-CLIP, published regime (dropout off)', 'KD-CLIP', s, L(root, f'kdclip_nat{ID}', T, s, str(r)), 'latents_target_eval_nodropout.npz')]
        out += [('ECLARE, published regime (dropout on)', 'ECLARE', 'all', L(root, f'eclare_nat{ID}', T, 'all', str(r)), 'latents_target_eval.npz'),
                ('ECLARE, published regime (dropout off)', 'ECLARE', 'all', L(root, f'eclare_nat{ID}', T, 'all', str(r)), 'latents_target_eval_nodropout.npz')]
    for s in srcs:
        out.append(('KD-CLIP, new regime', 'KD-CLIP', s, L(sr, f'kdclip_{NEW}', T, s, str(r)), 'latents_target_eval.npz'))
    out += [('ECLARE, new regime (argmax OT)', 'ECLARE', 'all', L(sr, f'eclare_{NEW}', T, 'all', str(r)), 'latents_target_eval.npz'),
            ('ECLARE, new regime, consensus OT', 'ECLARE', 'all', L(sr, f'eclare_{CONS}', T, 'all', str(r)), 'latents_target_eval.npz'),
            ('ECLARE, new regime, LOSO consensus OT', 'ECLARE', 'all', L(sr, f'eclare_{LOSO}', T, 'all', str(r)), 'latents_target_eval.npz')]
    for s in srcs:
        out.append(('KD-CLIP, clean-pass regime', 'KD-CLIP', s, L(sr, f'kdclip_{CLEAN}', T, s, str(r)), 'latents_target_eval.npz'))
    out += [('ECLARE, clean-pass regime (argmax OT)', 'ECLARE', 'all', L(sr, f'eclare_{CLEAN}', T, 'all', str(r)), 'latents_target_eval.npz'),
            ('ECLARE, clean-pass regime, consensus OT', 'ECLARE', 'all', L(sr, f'eclare_{CCONS}', T, 'all', str(r)), 'latents_target_eval.npz'),
            ('ECLARE, clean-pass regime, LOSO consensus OT', 'ECLARE', 'all', L(sr, f'eclare_{CLOSO}', T, 'all', str(r)), 'latents_target_eval.npz')]
    ## student batch-correction variants (any weight), e.g. student_regime/eclare_<CONS>+badv1
    for d in sorted(glob.glob(L(sr, '*'))):
        name = os.path.basename(d)
        meth, _, cfg = name.partition('_')
        extra = cfg.split('+')[-1]
        kind = [k for k in STUDENT_BATCH if extra.startswith(k)]
        if meth not in ('kdclip', 'eclare') or not kind or name.endswith('__drop'):
            continue
        base = cfg[:-len(extra) - 1]
        base_name = {NEW: 'new regime', CONS: 'new regime, consensus OT', LOSO: 'new regime, LOSO consensus OT', CLEAN: 'clean-pass regime',
                     CCONS: 'clean-pass regime, consensus OT', CLOSO: 'clean-pass regime, LOSO consensus OT'}.get(base, base)
        label = f"{'KD-CLIP' if meth == 'kdclip' else 'ECLARE'}, {base_name} + {STUDENT_BATCH[kind[0]]} {extra[len(kind[0]):]}"
        for s in (srcs if meth == 'kdclip' else ['all']):
            out.append((label, 'KD-CLIP' if meth == 'kdclip' else 'ECLARE', s, L(d, T, s, str(r)), 'latents_target_eval.npz'))
    for name, d, sub in BASELINES:
        out.append((name, 'baseline', sub, L(root, f'{d}_nat{ID}', T, sub, str(r)), 'latents_target_eval.npz'))
    for name, d, sub in BATCH_AWARE:
        out.append((name, 'batch-aware baseline', sub, L(root, f'{d}_nat{ID}', T, sub, str(r)), 'latents_target_eval.npz'))
    if base_only:  # methods trained without batch labels only (synthetic L0: the native runs, whose batch-aware variants used donors)
        out = [x for x in out if x[1] != 'batch-aware baseline' and '+' not in x[0]]
    ## finished leaves only (latents complete and scored: 'done' marker)
    return [x for x in out if os.path.exists(os.path.join(x[3], x[4])) and os.path.exists(os.path.join(x[3], 'done'))]


def raw_embeddings(T, r, ev, inputs_dir, cache_dir):
    """X_pre per modality (RNA PCA 50 of 2000 HVGs; ATAC LSI components 2-51), fitted on the evaluation nuclei; cached"""
    f = os.path.join(cache_dir, f'xpre_{T}_{r}.npz')
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        if all((z[f'{m}_barcodes'].astype(str) == np.asarray(ev[m], dtype=str)).all() for m in ['rna', 'atac']):
            return {m: z[m] for m in ['rna', 'atac']}
    X = {}
    for m in ['rna', 'atac']:
        a = ad.read_h5ad(raw_path(T, m, inputs_dir), backed='r')
        sub = a[pd.Index(ev[m])].to_memory(); a.file.close()
        X[m] = (SourceFittedPCA(n_components=50).fit(sub.X).transform(sub.X) if m == 'rna'
                else SourceFittedLSI(n_components=51).fit(sub.X).transform(sub.X)[:, 1:]).astype(np.float32)
        del sub
    os.makedirs(cache_dir, exist_ok=True)
    np.savez(f, rna=X['rna'], atac=X['atac'], rna_barcodes=np.asarray(ev['rna'], dtype=str), atac_barcodes=np.asarray(ev['atac'], dtype=str))
    return X


def load_leaf(path, ev):
    """latents of a leaf, rows reordered to the evaluation barcodes ev[m]; None if the barcode sets differ"""
    z = np.load(path, allow_pickle=True)
    bcs = {'rna': z['barcodes'].astype(str), 'atac': (z['atac_barcodes'] if 'atac_barcodes' in z.files else z['barcodes']).astype(str)}
    out = {}
    for m in ['rna', 'atac']:
        pos = pd.Index(bcs[m]).get_indexer(pd.Index(np.asarray(ev[m], dtype=str)))
        if (pos < 0).any() or len(bcs[m]) != len(ev[m]):
            return None
        X = np.asarray(z[m], dtype=np.float32)[pos]
        if not np.isfinite(X).all():
            return None
        out[m] = X
    return out


def harmony(X, batch, seed=0, n_pcs=50):
    """harmonypy (0.0.10) defaults, one covariate, on the first n_pcs principal components of X when X has more dimensions (Harmony's
    intended input, as in scib); returns cells x min(dims, n_pcs)"""
    from threadpoolctl import threadpool_limits
    meta = pd.DataFrame({'batch': pd.Categorical(np.asarray(batch, dtype=str))})
    X = np.array(X, dtype=np.float64)
    ## single-threaded: several OpenMP runtimes are loaded (conda, scikit-learn, torch); a multi-threaded PCA / KMeans hung once (> 2 h)
    with threadpool_limits(limits=1):
        if X.shape[1] > n_pcs:
            from sklearn.decomposition import PCA
            X = PCA(n_components=n_pcs, random_state=seed).fit_transform(X)
        zero = np.linalg.norm(X, axis=1) == 0  # all-zero latents (CLIP's final ReLU): Harmony's cosine step needs a direction
        X[zero] = 1e-6
        ho = harmonypy.run_harmony(X, meta, ['batch'], random_state=seed, verbose=False)
    return np.asarray(ho.Z_corr.T, dtype=np.float32)


def cross_modal(Z, paired, donors, k=30):
    """joint RNA + ATAC embedding (kNN k = 30): modality iLISI (scib-metrics, scaled); kbet_joint_donor = the published-style kBET
    (scib_metrics.kbet with donor labels, global, on the joint embedding: the Fig. S batch-kBET computation, here on all evaluation nuclei);
    for paired rows, 1-FOSCTTM (cosine)"""
    Xr, Xa = Z['rna'], Z['atac']
    X = np.vstack([Xr, Xa]).astype(np.float32)
    mod = np.array(['rna'] * len(Xr) + ['atac'] * len(Xa))
    d, i = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    nn = NeighborsResults(indices=i[:, 1:], distances=d[:, 1:])
    il = float(ilisi_knn(nn, mod, scale=True))
    out = {'modality_ilisi': il, 'kbet_joint_donor': float(kbet(nn, np.asarray(donors))[0])}
    if paired:
        nr = Xr / np.maximum(np.linalg.norm(Xr, axis=1, keepdims=True), 1e-12)
        na = Xa / np.maximum(np.linalg.norm(Xa, axis=1, keepdims=True), 1e-12)
        C = nr @ na.T; dg = np.diag(C)
        out['one_minus_foscttm'] = float(1 - 0.5 * ((C > dg[:, None]).mean() + (C > dg[None, :]).mean()))
    return out


RENAME = {'Isolated labels': 'isolated_labels', 'KMeans NMI': 'nmi_kmeans', 'KMeans ARI': 'ari_kmeans', 'Silhouette label': 'asw_label',
          'cLISI': 'clisi', 'Silhouette batch': 'asw_batch', 'iLISI': 'ilisi', 'KBET': 'kbet', 'Graph connectivity': 'graph_conn',
          'PCR comparison': 'pcr_comparison', 'Batch correction': 'batch_score', 'Bio conservation': 'bio_score', 'Total': 'total'}


def benchmark(obs, embs, X_pre, batch_key, full, n_jobs):
    """scib-metrics Benchmarker on one modality: obs (cell_type + batch columns), embs {key: cells x dims}; full = bio + batch metrics,
    else batch metrics only"""
    adata = ad.AnnData(X=np.zeros((len(obs), 1), dtype=np.float32), obs=obs.copy())
    adata.obsm['X_pre'] = X_pre
    keys = []
    for j, (k, X) in enumerate(embs.items()):
        adata.obsm[f'e{j}'] = X; keys.append((f'e{j}', k))
    bio = BioConservation() if full else BioConservation(isolated_labels=False, nmi_ari_cluster_labels_kmeans=False, silhouette_label=False, clisi_knn=False)
    bm = Benchmarker(adata, batch_key=batch_key, label_key='cell_type', embedding_obsm_keys=[e for e, _ in keys],
                     bio_conservation_metrics=bio, batch_correction_metrics=BatchCorrection(), pre_integrated_embedding_obsm_key='X_pre', n_jobs=n_jobs)
    bm.prepare(); bm.benchmark()
    ## raw results (get_results needs both metric classes): metric x embedding, with the metric class; aggregates as scib-metrics
    raw = bm._results.copy()
    mtype = raw['Metric Type']
    from scib_metrics.benchmark._core import metric_name_cleaner
    vals = raw.drop(columns='Metric Type').astype(float)
    vals.index = [metric_name_cleaner.get(i, i) if isinstance(metric_name_cleaner, dict) else metric_name_cleaner(i) for i in vals.index]
    res = vals.T
    for cls, col in [('Batch correction', 'Batch correction'), ('Bio conservation', 'Bio conservation')]:
        sel = (mtype == cls).values
        res[col] = vals[sel].mean(0) if sel.any() else np.nan
    res['Total'] = 0.4 * res['Batch correction'] + 0.6 * res['Bio conservation']
    res = res.rename(columns=RENAME)
    return {k: res.loc[e].astype(float).to_dict() for e, k in keys}


def run_target(T, r, a):
    """one (target, replicate), under an exclusive lock file (several instances can share the queue)"""
    out_dir = os.path.join(BB, a.tag, 'rows'); os.makedirs(out_dir, exist_ok=True)
    lock = os.path.join(out_dir, f'{T}_{r}.lock')
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            pid = int(open(lock).read().strip() or 0); os.kill(pid, 0)
            print(f'{T} rep {r}: locked by pid {pid}, skipped', flush=True); return
        except (ValueError, ProcessLookupError, PermissionError):
            os.remove(lock); fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)  # stale lock
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try:
        _run_target(T, r, a, out_dir)
    finally:
        os.remove(lock)


def _run_target(T, r, a, out_dir):
    out_csv = os.path.join(out_dir, f'{T}_{r}.csv')
    old = pd.read_csv(out_csv) if os.path.exists(out_csv) and not a.force else pd.DataFrame()
    have = set(zip(old['method'], old['source'])) if len(old) else set()
    all_leaves = method_leaves(T, r, a.root, a.sr, a.base_only)
    leaves = [x for x in all_leaves if (x[0], x[2]) not in have]
    want = [(n, g, s, p, f) for n, g, s, p, f in leaves]
    need_raw = ('raw (PCA / LSI)', '-') not in have
    ## post-hoc Harmony rows still missing, also for leaves scored earlier (their own rows are not recomputed)
    need_h = [x for x in all_leaves if x[0] in HARMONY_FOR and (x[0] + ' + Harmony', x[2]) not in have]
    if not want and not need_raw and not need_h:
        print(f'{T} rep {r}: up to date', flush=True); return
    t0 = time.time()
    _, ev, meta = native_splits(T, r, a.inputs_dir)
    ev = {m: pd.Index(np.asarray(ev[m], dtype=str)) for m in ev}
    paired = T != 'MDD'
    obs = {}
    for m in ['rna', 'atac']:
        o = meta[m].loc[ev[m], ['cell_type']].astype(str).copy()
        bl = batch_labels(T, m, a.inputs_dir).loc[ev[m]]
        for c in bl.columns:
            o[c] = bl[c].astype(str).values
        obs[m] = o
    X_pre = raw_embeddings(T, r, ev, a.inputs_dir, os.path.join(BB, a.tag, 'cache'))
    pk = {m: primary_keys(T, m, a.tag)[0] for m in ['rna', 'atac']}
    ## embeddings: name -> (group, source, {rna, atac})
    E = {}
    if need_raw:
        E[('raw (PCA / LSI)', '-')] = ('reference', None)
        E[('raw + Harmony (per modality)', '-')] = ('reference', {m: harmony(X_pre[m], obs[m][pk[m]].values) for m in ['rna', 'atac']})
    hset = {(x[0], x[2]) for x in need_h}
    wset = {(x[0], x[2]) for x in want}
    for n, g, s, p, f in want + [x for x in need_h if (x[0], x[2]) not in wset]:
        Z = load_leaf(os.path.join(p, f), ev)
        if Z is None:
            print(f'  skip {n} {s}: barcodes differ from the evaluation set or non-finite latents', flush=True); continue
        if (n, s) in wset:
            E[(n, s)] = (g, Z)
        if (n, s) in hset:
            ## joint Harmony: RNA and ATAC rows together, batch = primary key (MDD: modality-prefixed technical batches)
            b = np.concatenate([obs['rna'][pk['rna']].values, obs['atac'][pk['atac']].values])
            if not paired:
                b = np.concatenate([('rna:' + obs['rna'][pk['rna']]).values, ('atac:' + obs['atac'][pk['atac']]).values])
            H = harmony(np.vstack([Z['rna'], Z['atac']]), b)
            E[(n + ' + Harmony', s)] = (g, {'rna': H[:len(Z['rna'])], 'atac': H[len(Z['rna']):]})
    rows = []
    for m in ['rna', 'atac']:
        embs = {k: (X_pre[m] if v[1] is None else v[1][m]) for k, v in E.items()}
        for j, bk in enumerate(primary_keys(T, m, a.tag)):
            if obs[m][bk].nunique() < 2:
                continue
            res = benchmark(obs[m], embs, X_pre[m], bk, full=(j == 0), n_jobs=a.n_jobs)
            for (n, s), met in res.items():
                rows.append({'target': T, 'rep': r, 'method': n, 'group': E[(n, s)][0], 'source': s, 'modality': m, 'batch_key': bk,
                             'primary_key': j == 0, **met})
    xm = {}
    donors_joint = np.concatenate([obs['rna']['donor'].values, obs['atac']['donor'].values])
    for (n, s), (g, Z) in E.items():
        if g != 'reference':  # raw PCA / LSI: separate spaces per modality
            xm[(n, s)] = cross_modal(Z, paired, donors_joint)
    df = pd.DataFrame(rows)
    for c in ['modality_ilisi', 'one_minus_foscttm', 'kbet_joint_donor']:
        df[c] = [xm.get((n, s), {}).get(c, np.nan) for n, s in zip(df['method'], df['source'])]
    df = pd.concat([old, df], ignore_index=True) if len(old) else df
    df.to_csv(out_csv, index=False)
    print(f'{T} rep {r}: {len(E)} embeddings scored in {(time.time() - t0) / 60:.1f} min', flush=True)


def main():
    p = ArgumentParser()
    p.add_argument('--targets', nargs='+', default=DATASETS + ['MDD'])
    p.add_argument('--reps', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--tag', default='native', help="output subdirectory; 'synb<L>' = synthetic-batch inputs")
    p.add_argument('--inputs_dir', default=INPUTS_DIR)
    p.add_argument('--root', default=OUTPATH, help='root of the method directories (<method>_nat08111004)')
    p.add_argument('--sr', default=SR, help='student_regime root')
    p.add_argument('--n_jobs', type=int, default=2)
    p.add_argument('--force', action='store_true')
    p.add_argument('--base_only', action='store_true', help='skip batch-aware baselines and student batch-correction variants')
    a = p.parse_args()
    for T in a.targets:
        for r in a.reps:
            run_target(T, r, a)


if __name__ == '__main__':
    main()
