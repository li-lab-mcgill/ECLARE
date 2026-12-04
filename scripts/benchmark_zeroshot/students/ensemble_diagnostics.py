"""
Teacher-ensemble diagnostics on the teachers' cross-modal similarity matrices, without training students (user request 2026-11-11:
SCENA-style ensembling of teacher outputs; reviewer Themes A, C, G).

SCENA (Gan, Vinci & Allen 2022, J Comput Biol 29:465) combines several candidate estimates of a gene-gene correlation matrix, by plain
averaging or by stacking weights fitted where the truth is known, and compares the combinations by how closely they recover the truth.
Here the candidates are the CLIP teachers' RNA-ATAC cosine-similarity matrices on the target nuclei (and, for reference, the trained
students' matrices, the analogue of SCENA's imputation-based estimates); the truth is the target's own pairing (paired targets, used for
evaluation and for the non-admissible oracle weights only). Saved latents only; no model is trained.

Level 1, evaluation nuclei (the 5000 paired evaluation nuclei of a replicate):
  foscttm   1-FOSCTTM, ties counted half
  top1      true partner ranked first
  ct_nn     cell type of the nearest cross-modal neighbour equals the nucleus's own (mean of both directions)
  ll_e      mean log-likelihood of the true partner under the KD softmax at the logit scale used in training (e, T = 1); cosine-scale
            estimators only
  ll_opt    the same at the best single logit scale (scale-free information content)
Level 2, unpaired training-like batches (800 RNA nuclei from one random half of the evaluation nuclei, 800 ATAC nuclei from the other
  half, so that no true partner is in the batch, as in training): quality of the OT pseudo-pairs that the OT-CLIP term (weight
  1 - lambda = 0.9) trains on
  ct_acc    matched ATAC nucleus has the RNA nucleus's cell type
  sf_rna    state fidelity: percentile, among the batch's ATAC nuclei, of the matched nucleus's (true) RNA profile similarity to the RNA
            nucleus (target's own RNA PCA); 0.5 = random, 1 = the most similar nucleus of the batch
  sf_atac   the same in the target's own ATAC LSI: matched ATAC nucleus vs the RNA nucleus's true ATAC profile
  conf      1 - OT transport cost (mean cosine of the matched pairs) = ECLARE's teacher-selection criterion
Ensembles (fused similarity matrices):
  mean      uniform average of the teachers' cosine matrices (pre-softmax fusion: softmax of the mean = normalised geometric mean of
            the teachers' KD distributions, a log-linear opinion pool)
  zmean     average after standardising each teacher's matrix (SCENA_average analogue; removes scale differences between teachers)
  linpool   average of the teachers' row / column softmax distributions = ECLARE's KD target (its confidence weights are uniform to
            within 1%, because the teacher logits are multiplied by align_loss_scale ~0.07 before the softmax over teachers)
  loso      SCENA_ridge analogue: z-scored teacher matrices weighted by stacking coefficients fitted without the target, on the other
            paired datasets with the teachers that never saw them (conditional logit of the true partner; source domain only)
  triad     label- and pairing-free reliability weights from the agreement of the teachers on the target (one-factor model,
            loading_t^2 = r_tu r_tv / r_uv; factor-score weights loading / (1 - loading^2)); computed on RNA x ATAC blocks of
            disjoint nuclei, so no true pair enters
  oracle    stacking coefficients fitted on the target's own pairing (upper bound, not admissible)
  argmax    ECLARE's OT-CLIP target (align_teacher_weighting='argmax', default and as published): per batch, the OT plan of the
            teacher with the lowest transport cost
  softmax   ECLARE's alternative: the teachers' OT pseudo-labels weighted by softmax((1 - cost) / 1), i.e. the average OT plan
  oracle_ot OT on the true state similarity (Level 2 upper bound of a one-to-one matching)
MDD (unpaired): cell-type metrics only (ct_nn, ct_acc); loso fitted on the four paired brain datasets; no oracle.

  python ensemble_diagnostics.py --target DLPFC_Anderson --rep 0
Outputs: $OUTPATH/student_regime/ensemble_diag/{eval,batches}_<target>_<rep>.csv, weights_<target>_<rep>.json
"""
import os
import sys
import json
from argparse import ArgumentParser

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from io_utils import native_splits, raw_path, reference_datasets, OUTPATH, DATASETS, SourceFittedPCA, SourceFittedLSI

import numpy as np
import pandas as pd
import anndata as ad
import torch
import torch.nn.functional as F
import ot

ID = '08111004'
TEACH = os.path.join(OUTPATH, f'clip_teacher_nat{ID}')
SR = os.path.join(OUTPATH, 'student_regime')
NEW = 'p0+mmd10+mid'
SCALE = float(np.e)  # logit scale exp(1/T) at T = 1
dev = 'cuda' if torch.cuda.is_available() else 'cpu'


def load_lat(leaf, name='latents_target_eval.npz'):
    z = np.load(os.path.join(leaf, name), allow_pickle=True)
    r = F.normalize(torch.from_numpy(z['rna']).float(), dim=1)
    a = F.normalize(torch.from_numpy(z['atac']).float(), dim=1)
    bc = z['barcodes'].astype(str)
    abc = z['atac_barcodes'].astype(str) if 'atac_barcodes' in z.files else bc
    return r, a, bc, abc


def zs(C):
    return (C - C.mean()) / C.std().clamp_min(1e-8)


## ------------------------------------------------------------------ Level 1 metrics
def foscttm(Crow, Ccol=None):
    Ccol = Crow if Ccol is None else Ccol
    d = Crow.diagonal()
    r = ((Crow > d[:, None]).float().sum(1) + 0.5 * ((Crow == d[:, None]).float().sum(1) - 1)) / (Crow.shape[1] - 1)
    d = Ccol.diagonal()
    c = ((Ccol > d[None, :]).float().sum(0) + 0.5 * ((Ccol == d[None, :]).float().sum(0) - 1)) / (Ccol.shape[0] - 1)
    return float(1 - 0.5 * (r.mean() + c.mean()))


def top1(Crow, Ccol=None):
    Ccol = Crow if Ccol is None else Ccol
    n = Crow.shape[0]
    ar = torch.arange(n, device=Crow.device)
    return float(0.5 * ((Crow.argmax(1) == ar).float().mean() + (Ccol.argmax(0) == ar).float().mean()))


def ct_nn(Crow, lab_r, lab_a, Ccol=None):
    Ccol = Crow if Ccol is None else Ccol
    return float(0.5 * ((lab_a[Crow.argmax(1)] == lab_r).float().mean() + (lab_r[Ccol.argmax(0)] == lab_a).float().mean()))


def ll_at(C, s):
    S = s * C
    return float(0.5 * (S.log_softmax(1).diagonal().mean() + S.log_softmax(0).diagonal().mean()))


def ll_opt(C):
    return max(ll_at(C, s) for s in np.exp(np.linspace(np.log(0.3), np.log(300), 25)))


def eval_row(name, C, labs, paired, kind, Pcol=None):
    lab_r, lab_a = labs
    row = {'estimator': name, 'kind': kind, 'ct_nn': ct_nn(C, lab_r, lab_a, Pcol)}
    if paired:
        row.update(foscttm=foscttm(C, Pcol), top1=top1(C, Pcol))
        if Pcol is None:
            row['ll_opt'] = ll_opt(C)
            if kind in ('teacher', 'student', 'fused_cos'):
                row['ll_e'] = ll_at(C, SCALE)
    return row


def linpool(Cs, w=None):
    w = torch.full((len(Cs),), 1 / len(Cs), device=Cs[0].device) if w is None else w
    Prow = sum(wi * (SCALE * C).softmax(1) for wi, C in zip(w, Cs))
    Pcol = sum(wi * (SCALE * C).softmax(0) for wi, C in zip(w, Cs))
    return Prow, Pcol


## ------------------------------------------------------------------ ensemble weights
def fit_stack(sets, K, l2=1e-3, n_sub=3000, seed=0):
    """stacking coefficients beta_k >= 0 of z-scored teacher matrices maximising the mean log-likelihood of the true partner (rows and
    columns); sets = list of [(k, C)] with paired C (n x n, true pairs on the diagonal)"""
    g = torch.Generator().manual_seed(seed)
    subs = []
    for Cs in sets:
        n = Cs[0][1].shape[0]
        idx = torch.randperm(n, generator=g)[:min(n_sub, n)].to(dev)
        subs.append([(k, zs(C[idx][:, idx])) for k, C in Cs])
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


def factor_weights(blocks):
    """one-factor reliability weights from the correlations between teachers' (z-scored) similarity blocks"""
    X = torch.stack([zs(B).flatten() for B in blocks])
    R = torch.corrcoef(X).cpu().numpy()
    K = len(blocks)
    if K == 3:
        lam = np.array([np.sqrt(max(R[t, u] * R[t, v] / R[u, v], 1e-6)) for t, u, v in [(0, 1, 2), (1, 0, 2), (2, 0, 1)]])
    else:  # least-squares one-factor fit of the off-diagonal correlations
        lam = np.sqrt(np.clip(np.mean(R - np.eye(K), axis=1) * K / (K - 1), 1e-6, None))
        for _ in range(500):
            for t in range(K):
                o = [u for u in range(K) if u != t]
                lam[t] = np.clip(np.dot(R[t, o], lam[o]) / np.dot(lam[o], lam[o]), 1e-3, 0.995)
    lam = np.clip(lam, 1e-3, 0.995)
    w = lam / (1 - lam ** 2)
    return torch.tensor(w / w.sum(), dtype=torch.float32, device=dev), R, lam


## ------------------------------------------------------------------ Level 2: OT pseudo-pairs on unpaired batches
def emd_match(score):
    """one-to-one matching (rows -> columns) maximising the total score (exact OT, uniform marginals) and its plan"""
    n, m = score.shape
    cost = (-score).double().cpu().numpy()
    plan = ot.emd(np.full(n, 1 / n), np.full(m, 1 / m), cost - cost.min())
    return plan.argmax(1), plan


def pct_rows(T, pi):
    """percentile of T[i, pi(i)] within row i (ties half, self excluded)"""
    v = T[torch.arange(T.shape[0]), pi][:, None]
    return float((((T < v).float().sum(1) + 0.5 * ((T == v).float().sum(1) - 1)) / (T.shape[1] - 1)).mean())


def main():
    p = ArgumentParser()
    p.add_argument('--target', required=True, choices=DATASETS + ['MDD'])
    p.add_argument('--rep', type=int, required=True)
    p.add_argument('--n_batches', type=int, default=30)
    p.add_argument('--batch_size', type=int, default=800)
    p.add_argument('--outdir', default=os.path.join(SR, 'ensemble_diag'))
    p.add_argument('--deg', default=None, help='source whose teachers are replaced by degraded ones (--deg_mode), on the target and on the '
                   'validation datasets')
    p.add_argument('--deg_mode', default='shuf', help='teacher variant directory clip_teacher_<mode>08111004')
    p.add_argument('--all_mode', default=None, help='every teacher (on the target and the validation datasets) from clip_teacher_<mode>08111004')
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    T, r = a.target, a.rep
    paired = T != 'MDD'
    tag = f'_deg_{a.deg}' if a.deg else (f'_{a.all_mode}' if a.all_mode else '')
    deg_dir = os.path.join(OUTPATH, f'clip_teacher_{a.deg_mode}{ID}')
    base_dir = os.path.join(OUTPATH, f'clip_teacher_{a.all_mode}{ID}') if a.all_mode else TEACH
    tdir = lambda s: deg_dir if s == a.deg else base_dir  # teacher directory of source s
    teachers = reference_datasets(T)
    K = len(teachers)

    ## teachers' latents on the target evaluation nuclei
    lat = {s: load_lat(os.path.join(tdir(s), T, s, str(r))) for s in teachers}
    _, ev, meta = native_splits(T, r)
    bc_r, bc_a = lat[teachers[0]][2], lat[teachers[0]][3]
    for s in teachers:
        assert (lat[s][2] == bc_r).all() and (lat[s][3] == bc_a).all()
    codes = {c: i for i, c in enumerate(sorted(set(meta['rna'].loc[bc_r, 'cell_type'].astype(str)) | set(meta['atac'].loc[bc_a, 'cell_type'].astype(str))))}
    lab_r = torch.tensor([codes[c] for c in meta['rna'].loc[bc_r, 'cell_type'].astype(str)], device=dev)
    lab_a = torch.tensor([codes[c] for c in meta['atac'].loc[bc_a, 'cell_type'].astype(str)], device=dev)
    labs = (lab_r, lab_a)
    C = {s: (lat[s][0] @ lat[s][1].T).to(dev) for s in teachers}  # RNA rows x ATAC columns
    n_r, n_a = C[teachers[0]].shape

    ## stacking weights
    weights = {}
    sets, kidx = [], {s: k for k, s in enumerate(teachers)}
    for V in (teachers if paired else DATASETS):  # validation datasets: paired, never seen by the teachers used on them
        avail = [s for s in teachers if s != V and os.path.exists(os.path.join(tdir(s), V, s, str(r), 'latents_target_eval.npz'))]
        if V == T or not avail:
            continue
        Cs = []
        for s in avail:
            rv, av, _, _ = load_lat(os.path.join(tdir(s), V, s, str(r)))
            Cs.append((kidx[s], (rv @ av.T).to(dev)))
        sets.append(Cs)
    beta = fit_stack(sets, K)
    weights['loso'] = (beta / beta.sum())
    weights['loso_raw'] = beta
    del sets
    g = torch.Generator().manual_seed(1000 + r)
    perm = torch.randperm(min(n_r, n_a), generator=g).to(dev)
    h1, h2 = perm[: len(perm) // 2], perm[len(perm) // 2:]
    w_tri, R, lam = factor_weights([C[s][h1][:, h2] for s in teachers])
    weights['triad'] = w_tri
    if paired:
        beta_o = fit_stack([[(kidx[s], C[s]) for s in teachers]], K)
        weights['oracle'] = beta_o / beta_o.sum()
        weights['oracle_raw'] = beta_o
    wjson = {k: dict(zip(teachers, [float(x) for x in v.cpu()])) for k, v in weights.items()}
    wjson['teacher_corr'] = R.tolist(); wjson['triad_loadings'] = dict(zip(teachers, lam.tolist()))
    json.dump(wjson, open(os.path.join(a.outdir, f'weights_{T}_{r}{tag}.json'), 'w'), indent=1)
    print(json.dumps({k: wjson[k] for k in weights}, indent=1), flush=True)

    Z = {s: zs(C[s]) for s in teachers}
    fused = {'mean': sum(C.values()) / K, 'zmean': sum(Z.values()) / K}
    for k in ['loso', 'triad'] + (['oracle'] if paired else []):
        fused[k] = sum(weights[k][kidx[s]] * Z[s] for s in teachers)

    ## Level 1
    rows = [eval_row(f'teacher:{s}', C[s], labs, paired, 'teacher') for s in teachers]
    rows += [eval_row(k, M, labs, paired, 'fused_cos' if k == 'mean' else 'fused') for k, M in fused.items()]
    Prow, Pcol = linpool([C[s] for s in teachers])
    rows.append(eval_row('linpool', Prow, labs, paired, 'fused_prob', Pcol))
    ## trained students on the same nuclei (reference rows): new regime (dropout off, MMD) and published regime
    stud = []
    for s in ([] if (a.deg or a.all_mode) else teachers):
        stud += [(f'kdclip_new:{s}', os.path.join(SR, f'kdclip_{NEW}', T, s, str(r)), 'latents_target_eval.npz'),
                 (f'kdclip_pub_drop:{s}', os.path.join(OUTPATH, f'kdclip_nat{ID}', T, s, str(r)), 'latents_target_eval.npz'),
                 (f'kdclip_pub_nodrop:{s}', os.path.join(OUTPATH, f'kdclip_nat{ID}', T, s, str(r)), 'latents_target_eval_nodropout.npz')]
    stud += [] if (a.deg or a.all_mode) else [('eclare_new', os.path.join(SR, f'eclare_{NEW}', T, 'all', str(r)), 'latents_target_eval.npz'),
             ('eclare_pub_drop', os.path.join(OUTPATH, f'eclare_nat{ID}', T, 'all', str(r)), 'latents_target_eval.npz'),
             ('eclare_pub_nodrop', os.path.join(OUTPATH, f'eclare_nat{ID}', T, 'all', str(r)), 'latents_target_eval_nodropout.npz')]
    if not paired:
        stud = [(f'kdclip_pub_drop:{s}', os.path.join(OUTPATH, f'pub_kdclip_nat{ID}', T, s, str(r)), 'latents_target_eval.npz') for s in teachers]
        stud += [('eclare_pub_drop', os.path.join(OUTPATH, f'pub_eclare_nat{ID}', T, 'all', str(r)), 'latents_target_eval.npz'),
                 ('eclare_pub_nodrop', os.path.join(OUTPATH, f'pub_eclare_nodropout_nat{ID}', T, 'all', str(r)), 'latents_target_eval.npz')]
    kd_new = []
    for name, leaf, f in stud:
        if not os.path.exists(os.path.join(leaf, f)):
            print(f'missing {name}: {leaf}/{f}', flush=True); continue
        rs, as_, b1, b2 = load_lat(leaf, f)
        if not ((b1 == bc_r).all() and (b2 == bc_a).all()):
            print(f'barcode order differs for {name}; skipped', flush=True); continue
        Cs_ = (rs @ as_.T).to(dev)
        rows.append(eval_row(name, Cs_, labs, paired, 'student'))
        if name.startswith('kdclip_new:'):
            kd_new.append(Cs_)
        else:
            del Cs_
    if len(kd_new) == K:  # late fusion: average of the single-teacher students' matrices
        rows.append(eval_row('kdclip_new_zmean', sum(zs(M) for M in kd_new) / K, labs, paired, 'fused'))
    del kd_new
    ev_df = pd.DataFrame(rows)
    ev_df.insert(0, 'rep', r); ev_df.insert(0, 'target', T)
    ev_df.to_csv(os.path.join(a.outdir, f'eval_{T}_{r}{tag}.csv'), index=False)
    print(ev_df.to_string(), flush=True)

    ## Level 2: OT pseudo-pairs on unpaired batches
    if paired:
        full = {m: ad.read_h5ad(raw_path(T, m)) for m in ['rna', 'atac']}
        Xr = full['rna'][list(bc_r)].X; Xa = full['atac'][list(bc_a)].X
        del full
        pr = torch.from_numpy(SourceFittedPCA(n_components=50).fit(Xr).transform(Xr)).float()
        la = SourceFittedLSI(n_components=51).fit(Xa).transform(Xa)[:, 1:]
        la = torch.from_numpy(np.ascontiguousarray(la)).float()
        pr, la = F.normalize(pr, dim=1).to(dev), F.normalize(la, dim=1).to(dev)
    out = []
    gb = torch.Generator().manual_seed(2000 + r)
    bs = a.batch_size
    for b in range(a.n_batches):
        if paired:
            pm = torch.randperm(n_r, generator=gb).to(dev)
            ir, ia = pm[:bs], pm[n_r // 2: n_r // 2 + bs]  # disjoint halves: no true partner in the batch
        else:
            ir, ia = torch.randperm(n_r, generator=gb)[:bs].to(dev), torch.randperm(n_a, generator=gb)[:bs].to(dev)
        lr_, la_ = lab_r[ir], lab_a[ia]
        if paired:
            Tr = pr[ir] @ pr[ia].T   # RNA state of nucleus i vs true RNA state of ATAC nucleus k
            Ta = la[ir] @ la[ia].T   # true ATAC state of RNA nucleus i vs ATAC nucleus k

        def quality(pi):
            pi_t = torch.as_tensor(pi, device=dev)
            q = {'ct_acc': float((lr_ == la_[pi_t]).float().mean())}
            if paired:
                q.update(sf_rna=pct_rows(Tr, pi_t), sf_atac=pct_rows(Ta, pi_t))
                q['sf'] = 0.5 * (q['sf_rna'] + q['sf_atac'])
            return q
        Cb = {s: C[s][ir][:, ia] for s in teachers}
        res = {}
        for s in teachers:
            pi, plan = emd_match(Cb[s])
            cost = float(((1 - Cb[s]).double().cpu().numpy() * plan).sum())
            res[f'teacher:{s}'] = {**quality(pi), 'conf': 1 - cost}
        confs = np.array([res[f'teacher:{s}']['conf'] for s in teachers])
        t_star = teachers[int(np.argmax(confs))]
        res['argmax'] = {**{k: v for k, v in res[f'teacher:{t_star}'].items() if k != 'conf'}, 'pick': t_star}
        w_sm = np.exp(confs - confs.max()); w_sm /= w_sm.sum()
        keys = [k for k in res[f'teacher:{teachers[0]}'] if k != 'conf']
        res['softmax'] = {k: float(sum(w * res[f'teacher:{s}'][k] for w, s in zip(w_sm, teachers))) for k in keys}
        res['softmax']['w_max'] = float(w_sm.max())
        Zb = {s: zs(Cb[s]) for s in teachers}
        fb = {'mean': sum(Cb.values()) / K, 'zmean': sum(Zb.values()) / K}
        for k in ['loso', 'triad'] + (['oracle'] if paired else []):
            fb[k] = sum(weights[k][kidx[s]] * Zb[s] for s in teachers)
        for k, M in fb.items():
            res[k] = quality(emd_match(M)[0])
        if paired:
            res['oracle_ot'] = quality(emd_match(zs(Tr) + zs(Ta))[0])
        for k, q in res.items():
            out.append({'target': T, 'rep': r, 'batch': b, 'estimator': k, **q})
    bt = pd.DataFrame(out)
    bt.to_csv(os.path.join(a.outdir, f'batches_{T}_{r}{tag}.csv'), index=False)
    cols = [c for c in ['ct_acc', 'sf_rna', 'sf_atac', 'sf', 'conf'] if c in bt]
    print(bt.groupby('estimator', sort=False)[cols].mean().to_string(), flush=True)
    print('argmax picks:', bt.loc[bt.estimator == 'argmax', 'pick'].value_counts().to_dict(), flush=True)


if __name__ == '__main__':
    main()
