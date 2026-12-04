"""
Source-domain (LOSO) teacher weights for an ECLARE student: the SCENA_ridge analogue of
scripts/benchmark_zeroshot/students/ensemble_diagnostics.py, computed for the CLIP teachers of a package CLIP job.

Each teacher (source S, trained for target T) is evaluated on paired brain datasets V != S that it never saw, expressed in the
teacher's own input features (T coordinates): genes by name, ATAC peaks by interval overlap (first V peak overlapping each teacher
peak), missing features set to 0. V is read from its file aligned to T when one exists (same processing as the teachers' training
files), otherwise from its full processed file. On n_sub random true pairs of each V, the teacher gives an RNA x ATAC cosine matrix;
stacking coefficients beta_k >= 0 of the z-scored matrices maximise the mean log-likelihood of the true partner over all V
(rows and columns; small ridge on log beta), and the weights are beta / sum(beta), averaged over subsample seeds. No target data
and no labels are used.

  python loso_teacher_weights.py --clip_job clip_mdd_15093733 --target MDD
  python loso_teacher_weights.py --clip_job clip_cortex_velmeshev_25165730 --target Cortex_Velmeshev
With --proxy_job <clip job with source -> paired-dataset teachers> (as the harness LOSO of ensemble_diagnostics.py): source S is scored
on V by its own teacher trained for V (proxy_job/V/S), on V's nuclei aligned to S (all features present), instead of the S -> T teacher
on V mapped into T's features (whose feature coverage on V differs between sources).
Output: $OUTPATH/downstream/consensus/loso_weights_<target>_<clip_job>.json ({teacher: weight}; diagnostics under '_' keys)
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2'); os.environ.setdefault('OMP_NUM_THREADS', '2'); os.environ.setdefault('MKL_NUM_THREADS', '2')
os.environ.setdefault('MKL_THREADING_LAYER', 'GNU')
import re
import json
import glob
from argparse import ArgumentParser

import numpy as np
import pandas as pd
import anndata as ad
import torch
from scipy import sparse

ECLARE_ROOT = os.environ.get('ECLARE_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
OUTPATH = os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs')
DATAPATH = os.environ.get('DATAPATH', '/home/mcb/users/dmannk/scMultiCLIP/data')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

TARGET_DIR = {'MDD': 'mdd_data', 'Cortex_Velmeshev': 'Cortex_Velmeshev'}
## held-out paired datasets per target: file pattern ({m} = rna / atac); aligned-to-target files where they exist
VALIDATION = {
    'MDD': {'DLPFC_Anderson': 'DLPFC_Anderson/{m}_9918_by_43840_aligned_target_MDD.h5ad',
            'DLPFC_Ma': 'DLPFC_Ma/{m}_9480_by_54942_aligned_target_MDD.h5ad',
            'Midbrain_Adams': 'Midbrain_Adams/{m}_10112_by_56354_aligned_target_MDD.h5ad',
            'PFC_Zhu': 'PFC_Zhu/{m}_6816_by_55284_aligned_target_MDD.h5ad'},
    'Cortex_Velmeshev': {'PFC_Zhu': 'PFC_Zhu/{m}_6033_by_16249_aligned_target_Cortex_Velmeshev.h5ad',
                         'PFC_V1_Wang': 'PFC_V1_Wang/{m}_6124_by_19914_aligned_target_Cortex_Velmeshev.h5ad',
                         'DLPFC_Anderson': 'DLPFC_Anderson/{m}_17987_by_127358.h5ad',
                         'DLPFC_Ma': 'DLPFC_Ma/{m}_18892_by_143437.h5ad'},
}


def peak_df(names):
    parts = [re.split('[:-]', str(p)) for p in names]
    return pd.DataFrame({'chrom': [p[0] for p in parts], 'start': [int(p[1]) for p in parts], 'end': [int(p[2]) for p in parts],
                         'idx': np.arange(len(names))})


def peak_map(v_peaks, t_peaks):
    """for each teacher peak, the index of the first V peak overlapping it (-1 if none)"""
    v, t = peak_df(v_peaks), peak_df(t_peaks)
    out = np.full(len(t), -1, dtype=np.int64)
    for chrom, tg in t.groupby('chrom'):
        vg = v[v.chrom == chrom].sort_values('start')
        if len(vg) == 0:
            continue
        vs, ve, vi = vg.start.values, vg.end.values, vg.idx.values
        cummax_end = np.maximum.accumulate(ve)
        for _, row in tg.iterrows():
            ## candidate V peaks: start < teacher end; overlap requires end > teacher start
            hi = np.searchsorted(vs, row.end, side='left')
            if hi == 0 or cummax_end[hi - 1] <= row.start:
                continue
            cand = np.where(ve[:hi] > row.start)[0]
            if len(cand):
                out[row.idx] = vi[cand[np.argmin(vs[cand])]]
    return out


def to_teacher_space(X, src_idx):
    """columns of X reordered to the teacher's features; -1 -> zeros"""
    X = X.tocsc() if sparse.issparse(X) else sparse.csc_matrix(X)
    keep = src_idx >= 0
    out = np.zeros((X.shape[0], len(src_idx)), dtype=np.float32)
    out[:, keep] = X[:, src_idx[keep]].toarray()
    return out


def zs(C):
    return (C - C.mean()) / C.std().clamp_min(1e-8)


def fit_stack(sets, K, l2=1e-3):
    """as ensemble_diagnostics.fit_stack: sets = list of [(k, C)] with true pairs on the diagonal"""
    subs = [[(k, zs(C)) for k, C in Cs] for Cs in sets]
    theta = torch.zeros(K, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([theta], lr=0.5, max_iter=100, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        beta = theta.exp()
        loss = 0.
        for Cs in subs:
            Fm = sum(beta[k] * C for k, C in Cs)
            loss = loss - 0.5 * (Fm.log_softmax(1).diagonal().mean() + Fm.log_softmax(0).diagonal().mean())
        loss = loss / len(subs) + l2 * ((theta - theta.mean()) ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return theta.exp().detach()


def foscttm_pair(C):
    d = C.diagonal()
    return float(1 - 0.5 * (((C > d[:, None]).float().mean(1)) + ((C > d[None, :]).float().mean(0))).mean())


def proxy_sets(a, V, avail, src_dir, kidx, sets_by_seed, diag, Model, mlflow):
    """proxy mode: teacher S -> V of a.proxy_job on V's nuclei aligned to S (identical features)"""
    data = {}
    for t in avail:
        f = os.path.join(OUTPATH, a.proxy_job, V, src_dir[t], '0', 'model_uri.txt')
        if not os.path.exists(f):
            print(f'  no proxy teacher {t} -> {V}'); continue
        uri = open(f).read().strip().splitlines()[0]
        gbp = Model.load(uri).metadata['genes_by_peaks_str']
        m = mlflow.pytorch.load_model(uri, device=dev).eval()
        pat = os.path.join(DATAPATH, V, '{m}_' + gbp + f'_aligned_source_{t}.h5ad')
        rna, atac = ad.read_h5ad(pat.format(m='rna'), backed='r'), ad.read_h5ad(pat.format(m='atac'), backed='r')
        assert (np.asarray(rna.obs_names) == np.asarray(atac.obs_names)).all()
        data[t] = (m, rna, atac)
        diag.append(dict(V=V, teacher=t, gene_cov=1.0, peak_cov=1.0, proxy_gbp=gbp))
    ## the same nuclei for every teacher (V aligned to each source may differ in nuclei or order)
    common = None
    for t, (_, rna, _) in data.items():
        names = pd.Index(rna.obs_names.astype(str))
        common = names if common is None else common[common.isin(names)]
    for s in a.seeds:
        Cs = []
        pick = common[np.sort(np.random.default_rng(s).choice(len(common), size=min(a.n_sub, len(common)), replace=False))]
        for t, (m, rna, atac) in data.items():
            pos = pd.Index(rna.obs_names.astype(str)).get_indexer(pick)
            assert (pos >= 0).all()
            order = np.argsort(pos); back = np.argsort(order)        # read sorted (backed h5ad), then restore the order of `pick`
            dense = lambda X: np.asarray(X.toarray() if sparse.issparse(X) else X, dtype=np.float32)
            Xr = dense(rna[pos[order]].to_memory().X)[back]; Xa = dense(atac[pos[order]].to_memory().X)[back]
            with torch.no_grad():
                zr, _ = m(torch.tensor(Xr, device=dev), modality=0)
                za, _ = m(torch.tensor(Xa, device=dev), modality=1)
            C = zr @ za.T
            Cs.append((kidx[t], C))
            if s == a.seeds[0]:
                d = [x for x in diag if x['V'] == V and x['teacher'] == t][0]
                d['pair_1mfoscttm'] = foscttm_pair(C)
                d['top1'] = float((C.argmax(1) == torch.arange(len(C), device=dev)).float().mean())
        sets_by_seed[s].append(Cs)


def main():
    p = ArgumentParser()
    p.add_argument('--clip_job', required=True)
    p.add_argument('--target', required=True, choices=list(VALIDATION))
    p.add_argument('--n_sub', type=int, default=3000)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--out', default=None)
    p.add_argument('--ignore_sources', nargs='*', default=[], help='teachers left out (as eclare_run.py --ignore_sources), e.g. mouse_brain_10x pbmc_10x')
    p.add_argument('--proxy_job', default=None, help='score each source with its source -> V teacher of this CLIP job (e.g. clip_10161404)')
    a = p.parse_args()
    os.chdir(ECLARE_ROOT)  # MLflow store of the package runs: $ECLARE_ROOT/mlruns
    import mlflow.pytorch
    from mlflow.models import Model

    tdirs = sorted(glob.glob(os.path.join(OUTPATH, a.clip_job, a.target, '*', '0', 'model_uri.txt')))
    teachers, models, feats, src_dir = [], {}, {}, {}
    for f in tdirs:
        src = f.split(os.sep)[-3]
        name = src.replace('multiome', '10x')  # dataset key used by the package (teachers_setup)
        if name in a.ignore_sources:
            continue
        uri = open(f).read().strip().splitlines()[0]
        gbp = Model.load(uri).metadata['genes_by_peaks_str']
        m = mlflow.pytorch.load_model(uri, device=dev).eval()  # as eclare.setup_utils.teachers_setup
        tpath = os.path.join(DATAPATH, TARGET_DIR[a.target], '{m}_' + gbp + f'_aligned_source_{name}.h5ad')
        g = ad.read_h5ad(tpath.format(m='rna'), backed='r').var_names.astype(str)
        pk = ad.read_h5ad(tpath.format(m='atac'), backed='r').var_names.astype(str)
        teachers.append(name); models[name] = m; feats[name] = (np.asarray(g), np.asarray(pk), gbp); src_dir[name] = src
        print(f'teacher {name}: {gbp}, {len(g)} genes, {len(pk)} peaks', flush=True)
    K = len(teachers)
    kidx = {t: k for k, t in enumerate(teachers)}

    diag, sets_by_seed = [], {s: [] for s in a.seeds}
    for V, pat in VALIDATION[a.target].items():
        avail = [t for t in teachers if t != V]
        if not avail:
            continue
        if a.proxy_job:
            proxy_sets(a, V, avail, src_dir, kidx, sets_by_seed, diag, Model, mlflow)
            print(V, 'done (proxy teachers)', flush=True)
            continue
        rna = ad.read_h5ad(os.path.join(DATAPATH, pat.format(m='rna')), backed='r')
        atac = ad.read_h5ad(os.path.join(DATAPATH, pat.format(m='atac')), backed='r')
        assert (np.asarray(rna.obs_names) == np.asarray(atac.obs_names)).all(), f'{V}: RNA and ATAC nuclei not paired in order'
        vg, vp = np.asarray(rna.var_names.astype(str)), np.asarray(atac.var_names.astype(str))
        maps = {}
        for t in avail:
            gi = pd.Series(np.arange(len(vg)), index=vg).reindex(feats[t][0]).fillna(-1).astype(int).values
            pi = peak_map(vp, feats[t][1])
            maps[t] = (gi, pi)
            diag.append(dict(V=V, teacher=t, gene_cov=float((gi >= 0).mean()), peak_cov=float((pi >= 0).mean())))
        for s in a.seeds:
            idx = np.sort(np.random.default_rng(s).choice(rna.n_obs, size=min(a.n_sub, rna.n_obs), replace=False))
            Xr, Xa = rna[idx].to_memory().X, atac[idx].to_memory().X
            Cs = []
            for t in avail:
                gi, pi = maps[t]
                with torch.no_grad():
                    zr, _ = models[t](torch.tensor(to_teacher_space(Xr, gi), device=dev), modality=0)
                    za, _ = models[t](torch.tensor(to_teacher_space(Xa, pi), device=dev), modality=1)
                C = zr @ za.T
                Cs.append((kidx[t], C))
                if s == a.seeds[0]:
                    d = [x for x in diag if x['V'] == V and x['teacher'] == t][0]
                    d['pair_1mfoscttm'] = foscttm_pair(C)
                    d['top1'] = float((C.argmax(1) == torch.arange(len(C), device=dev)).float().mean())
            sets_by_seed[s].append(Cs)
        print(V, 'done', flush=True)

    W = []
    for s in a.seeds:
        beta = fit_stack(sets_by_seed[s], K)
        W.append((beta / beta.sum()).cpu().numpy())
    W = np.array(W)
    w = W.mean(0)
    out = {t: float(w[k]) for t, k in kidx.items()}
    out['_sd_over_seeds'] = {t: float(W[:, k].std()) for t, k in kidx.items()}
    out['_diagnostics'] = diag
    out['_clip_job'] = a.clip_job; out['_target'] = a.target; out['_n_sub'] = a.n_sub; out['_seeds'] = a.seeds
    out['_validation'] = VALIDATION[a.target]; out['_proxy_job'] = a.proxy_job
    path = a.out or os.path.join(OUTPATH, 'downstream', 'consensus', f'loso_weights_{a.target}_{a.clip_job}.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, 'w'), indent=1)
    print(pd.DataFrame(diag).round(3).to_string(index=False))
    print('weights:', {t: round(out[t], 3) for t in teachers}, '| SD over seeds:', {t: round(v, 3) for t, v in out['_sd_over_seeds'].items()})
    print('written', path)


if __name__ == '__main__':
    main()
