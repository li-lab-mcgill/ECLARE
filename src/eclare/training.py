"""Train ECLARE teachers and students on AnnData objects, embed nuclei, save and load models.

This is the training code behind the models of the revised manuscript (benchmark harness ``clip_zs.py`` for teachers and
``students/student_native.py`` for KD-CLIP / ECLARE students), packaged as functions:

* :func:`train_teacher`: a CLIP teacher on one paired multiome dataset (RNA and ATAC of the same nuclei).
* :func:`train_student`: a student on unpaired RNA and ATAC nuclei of a new dataset, distilled from one teacher (KD-CLIP) or
  several teachers (ECLARE).
* :class:`EclareModel`: a trained model with its preprocessing and input feature names; ``embed_rna`` / ``embed_atac`` embed raw
  counts, ``save`` / ``load`` use the same checkpoint format as the harness (``teacher.pt`` / ``student.pt``).

Inputs are AnnData objects whose ``.X`` (or a layer) holds raw counts. Feature names must be shared between datasets: genes by
name, peaks as ``chr:start-end`` strings on a common peak set (see :func:`eclare.preprocessing.align_features`). No MLflow.
"""
import json
import os
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from eclare.losses_and_distances_utils import Knowledge_distillation_fn, clip_loss, ot_solve
from eclare.models import CLIP
from eclare.preprocessing import EclarePrep, align_features, dense_rows

__all__ = ['EclareModel', 'train_teacher', 'train_student', 'embed', 'load_model']

RECOMMENDED_STUDENT = dict(  # settings of the revised manuscript's Fig. 2 student (ECLARE); KD-CLIP: one teacher, same settings
    distil_lambda=0.1, dropout_p=0.0, mmd_weight=10.0, mmd_sigmas=(0.02, 0.05, 0.1, 0.2, 0.35), ot_ensemble='fused', fuse_raw=True)


def _device(device):
    return device or ('cuda' if torch.cuda.is_available() else 'cpu')


def _counts(adata, layer=None):
    return adata.layers[layer] if layer else adata.X


@torch.no_grad()
def embed(model, X, modality, dropout=False, seed=0, device=None, batch_size=4096):
    """L2-normalised latents of a :class:`~eclare.models.CLIP` model for preprocessed inputs ``X`` (sparse or dense).

    modality: 'rna' / 0 or 'atac' / 1. dropout=True keeps the Dropout layers active (seeded with ``seed + 17 * modality``), as the
    original KD-CLIP / ECLARE validation did; the default embeds in eval mode."""
    m = {'rna': 0, 'atac': 1}.get(modality, modality)
    device = _device(device)
    was_training = model.training
    model.to(device).eval()
    if dropout:
        for mod in model.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.train()
        torch.manual_seed(seed + 17 * m)
    out = []
    for i in range(0, X.shape[0], batch_size):
        xb = X[i:i + batch_size]
        xb = xb.toarray() if hasattr(xb, 'toarray') else np.asarray(xb)
        out.append(model(torch.from_numpy(xb).float().to(device), modality=m)[0].cpu().numpy())
    model.train(was_training)
    return np.vstack(out) if out else np.zeros((0, model.rna_to_core[0].out_features), dtype=np.float32)


@dataclass
class EclareModel:
    """A trained teacher or student: CLIP encoders, fitted preprocessing and input feature names.

    Attributes: ``model`` (:class:`eclare.models.CLIP`), ``prep`` (:class:`eclare.preprocessing.EclarePrep`), ``genes`` / ``peaks``
    (raw input features expected by ``prep``), ``params`` (CLIP hyperparameters), ``kind`` ('teacher' or 'student'), ``info``
    (training settings, teachers and weights, training log, ...)."""
    model: CLIP
    prep: EclarePrep
    genes: list
    peaks: list
    params: dict
    kind: str = 'student'
    info: dict = field(default_factory=dict)

    def inputs(self, adata, modality, layer=None, fill_missing=True):
        """Preprocessed model inputs of raw counts in ``adata`` (features matched by name)."""
        names = self.genes if modality in ('rna', 0) else self.peaks
        X = align_features(_counts(adata, layer), adata.var_names, names, fill_missing=fill_missing,
                           what='genes' if modality in ('rna', 0) else 'peaks')
        return self.prep.rna(X) if modality in ('rna', 0) else self.prep.atac(X)

    def embed_rna(self, adata, layer=None, **kwargs):
        """Latents (n_nuclei x num_units, L2-normalised) of the raw RNA counts in ``adata``. kwargs: see :func:`embed`."""
        return embed(self.model, self.inputs(adata, 'rna', layer), 'rna', **kwargs)

    def embed_atac(self, adata, layer=None, **kwargs):
        """Latents (n_nuclei x num_units, L2-normalised) of the raw ATAC counts in ``adata``. kwargs: see :func:`embed`."""
        return embed(self.model, self.inputs(adata, 'atac', layer), 'atac', **kwargs)

    def save(self, path):
        """Save as a checkpoint readable by :func:`load_model` and by the manuscript scripts (harness format)."""
        ck = {'state_dict': {k: v.detach().cpu() for k, v in self.model.state_dict().items()}, 'params': dict(self.params),
              'prep': self.prep.state(), 'genes': np.asarray(self.genes, dtype=object), 'peaks': np.asarray(self.peaks, dtype=object),
              'n_genes': self.prep.n_genes, 'n_peaks': self.prep.n_peaks, 'kind': self.kind, 'eclare_info': _jsonable(self.info)}
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(ck, path)

    @classmethod
    def load(cls, path, device='cpu'):
        return load_model(path, device=device)


def _jsonable(d):
    return json.loads(json.dumps(d, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


def load_model(path, device='cpu'):
    """Load a checkpoint written by :meth:`EclareModel.save` or by the manuscript harness (``teacher.pt`` / ``student.pt``)."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if ck.get('prep') is None:
        raise ValueError(f'{path}: checkpoint without preprocessing state (package-input student); it cannot embed raw counts')
    prep = EclarePrep.from_state(ck['prep'])
    params = dict(ck['params'])
    params.setdefault('decoder_loss', None)
    model = CLIP(n_peaks=prep.n_peaks, n_genes=prep.n_genes, **params)
    model.load_state_dict(ck['state_dict'])
    model.to(device).eval()
    kind = ck.get('kind') or ('teacher' if 'source' in ck else 'student')
    info = ck.get('eclare_info') or {k: ck[k] for k in ('source', 'target', 'rep', 'seed', 'teachers', 'teacher_weights', 'settings')
                                     if k in ck}
    return EclareModel(model=model, prep=prep, genes=[str(g) for g in ck['genes']], peaks=[str(p) for p in ck['peaks']],
                       params=params, kind=kind, info=info)


def _log(verbose, *args):
    if verbose:
        print(*args, flush=True)


def train_teacher(rna, atac, *, layer=None, n_hvg=10000, num_units=256, num_layers=1, dropout_p=0.3, epochs=100, batch_size=800,
                  lr=1e-3, weight_decay=0.01, seed=0, device=None, verbose=True):
    """Train a CLIP teacher on a paired multiome dataset.

    Parameters
    ----------
    rna, atac : AnnData
        Raw counts of the same nuclei, in the same order (row i of ``rna`` and row i of ``atac`` are one nucleus).
    layer : str, optional
        Layer holding raw counts (default: ``.X``).
    n_hvg : int
        Highly variable genes kept by the preprocessing (all peaks are kept for teachers).
    num_units, num_layers, dropout_p : int, int, float
        Encoder width, depth and dropout (manuscript: 256, 1, 0.3).
    epochs, batch_size, lr, weight_decay : int, int, float, float
        AdamW training settings (manuscript: 100 epochs, batch 800, lr 1e-3, weight decay 0.01).
    seed : int
        Seed of the initialisation and batch order.

    Returns
    -------
    EclareModel
        ``kind='teacher'``; ``info['loss']`` holds the contrastive loss per epoch.
    """
    if rna.n_obs != atac.n_obs:
        raise ValueError('a teacher needs paired data: rna and atac must hold the same nuclei in the same order')
    device = _device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    prep = EclarePrep().fit(_counts(rna, layer), _counts(atac, layer), n_hvg=n_hvg)
    Xr, Xa = prep.rna(_counts(rna, layer)), prep.atac(_counts(atac, layer))
    params = {k: v['default'] for k, v in CLIP.get_hparams(context='teacher').items()}
    params.update(num_units=num_units, num_layers=num_layers, dropout_p=dropout_p, decoder_loss=None)
    temperature = params['teacher_temperature']
    model = CLIP(n_peaks=Xa.shape[1], n_genes=Xr.shape[1], **params).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n, losses_per_epoch = Xr.shape[0], []
    for epoch in range(epochs):
        model.train()
        perm, losses = rng.permutation(n), []
        for i in range(0, n, batch_size):
            idx = np.sort(perm[i:i + batch_size])
            zr, _ = model(dense_rows(Xr, idx, device), modality=0)
            za, _ = model(dense_rows(Xa, idx, device), modality=1)
            loss_atac, loss_rna = clip_loss(None, atac_latents=za, rna_latents=zr, temperature=temperature)
            loss = 0.5 * (loss_atac + loss_rna)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        losses_per_epoch.append(float(np.mean(losses)))
        if epoch % 10 == 0 or epoch == epochs - 1:
            _log(verbose, f'teacher epoch {epoch}: CLIP loss {losses_per_epoch[-1]:.4f}')
    model.eval()
    info = dict(n_train=int(n), n_genes=int(Xr.shape[1]), n_peaks=int(Xa.shape[1]), epochs=epochs, batch_size=batch_size, lr=lr,
                weight_decay=weight_decay, seed=seed, loss=losses_per_epoch, train_seconds=round(time.time() - t0, 1))
    return EclareModel(model=model, prep=prep, genes=list(map(str, rna.var_names)), peaks=list(map(str, atac.var_names)),
                       params=params, kind='teacher', info=info)


class _GradReverse(torch.autograd.Function):
    """Identity forward; gradient multiplied by -w backward (DANN gradient-reversal layer)."""

    @staticmethod
    def forward(ctx, x, w):
        ctx.w = w
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.w * g, None


def train_student(rna, atac, teachers, *, layer=None, student_genes=None, student_peaks=None, epochs=10, batch_size=800,
                  distil_lambda=0.1, num_units=256, num_layers=2, dropout_p=0.3, final_activation='relu', n_hvg=10000,
                  n_top_peaks=100000, temperature=1.0, learn_temperature=False, teacher_dropout=False, mmd_weight=0.0,
                  mmd_sigmas=(0.02, 0.05, 0.1, 0.2), mmd_clean=False, ot_ensemble='argmax', ot_teacher=None, fuse_raw=False,
                  kd_ensemble='mixture', teacher_weights=None, batch_key=None, batch_mmd=0.0, batch_adv=0.0, val_every=0, seed=0,
                  device=None, verbose=True):
    """Train a KD-CLIP (one teacher) or ECLARE (several teachers) student on unpaired RNA and ATAC nuclei.

    The loss is ``distil_lambda * KD + (1 - distil_lambda) * OT-CLIP [+ mmd_weight * MMD] [+ batch terms]``:

    * KD: KL divergence between the student's and each teacher's RNA-ATAC similarity distributions of a batch, mixed over teachers
      (ECLARE's confidence weights, or ``teacher_weights``), or towards the fused teacher similarities (``kd_ensemble='fused'``).
    * OT-CLIP: student cross-entropy towards optimal-transport matches between the batch's RNA and ATAC nuclei computed from the
      teachers' similarities; ``ot_ensemble`` picks how teachers are combined: 'argmax' (the teacher with the lowest transport cost,
      original ECLARE), 'softmax' (average plan), 'fused' (one plan on the weighted consensus of the teachers' similarities;
      ``fuse_raw=True`` uses the raw cosines instead of batch-standardised ones), 'fixed' (``ot_teacher`` only).
      The alignment loss is rescaled once before training so that KD and OT-CLIP start on the same scale.
    * MMD: multi-scale RBF MMD between the student's RNA and ATAC embeddings of a batch (``mmd_sigmas``: bandwidths on the unit
      sphere); ``mmd_clean=True`` computes it on a dropout-free pass.
    * batch terms (``batch_key``): ``batch_mmd`` (within-modality MMD between each batch label and the other nuclei) and ``batch_adv``
      (adversarial batch classifier through gradient reversal).

    RNA and ATAC batches are drawn independently (different nuclei). 5% of the training nuclei (at least one batch) are held out to
    set the alignment-loss scale and, with ``val_every``, for validation losses.

    Parameters
    ----------
    rna, atac : AnnData
        Raw counts of the target's RNA and ATAC training nuclei (unpaired; any numbers of nuclei). Their features must include the
        teachers' input features (missing ones are set to 0 with a warning).
    teachers : EclareModel, list of EclareModel, or dict name -> EclareModel
        Trained teachers (:func:`train_teacher` or :func:`load_model`).
    student_genes, student_peaks : list of str, optional
        Features of the student's own preprocessing (default: all features of ``rna`` / ``atac``).
    teacher_weights : None, 'uniform' or dict name -> weight
        Fixed teacher weights for the KD mixture and the fused / softmax OT modes (None: ECLARE's confidence weights for KD and
        uniform weights for the fused modes). The manuscript's ECLARE students use leave-one-source-out (LOSO) weights.
    Other parameters: see the summary above; defaults reproduce the original ECLARE student (dropout 0.3, no MMD, argmax OT).
    ``RECOMMENDED_STUDENT`` holds the settings of the revised manuscript (dropout 0, MMD 10, fused OT on raw cosines).

    Returns
    -------
    EclareModel
        ``kind='student'``; ``info`` holds the settings, teachers, weights, ``align_loss_scale`` and the per-epoch training log.
    """
    device = _device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    if isinstance(teachers, EclareModel):
        teachers = {'teacher': teachers}
    elif isinstance(teachers, (list, tuple)):
        teachers = {f'teacher{i}': t for i, t in enumerate(teachers)}
    names = list(teachers)
    K = len(names)
    if ot_ensemble == 'fixed' and ot_teacher not in names:
        raise ValueError(f"ot_ensemble='fixed' needs ot_teacher in {names}")
    W = None
    if isinstance(teacher_weights, str) and teacher_weights == 'uniform':
        W = torch.full((K,), 1 / K, device=device)
    elif isinstance(teacher_weights, dict):
        W = torch.tensor([float(teacher_weights[t]) for t in names], dtype=torch.float32, device=device)
        W = W / W.sum()
    elif teacher_weights is not None:
        raise ValueError("teacher_weights must be None, 'uniform' or a dict name -> weight")
    Wf = W if W is not None else torch.full((K,), 1 / K, device=device)
    _log(verbose, 'teachers:', names, '| weights:', None if W is None else [round(float(x), 4) for x in W])

    ## student inputs: own preprocessing fitted on the target's training nuclei
    s_genes = list(map(str, rna.var_names if student_genes is None else student_genes))
    s_peaks = list(map(str, atac.var_names if student_peaks is None else student_peaks))
    Xr_raw = align_features(_counts(rna, layer), rna.var_names, s_genes, fill_missing=False, what='student genes')
    Xa_raw = align_features(_counts(atac, layer), atac.var_names, s_peaks, fill_missing=False, what='student peaks')
    prep = EclarePrep().fit(Xr_raw, Xa_raw, n_hvg=n_hvg, n_top_peaks=n_top_peaks)
    S = {'rna': prep.rna(Xr_raw), 'atac': prep.atac(Xa_raw)}
    del Xr_raw, Xa_raw
    BATCH = None
    if batch_key is not None and (batch_mmd > 0 or batch_adv > 0):
        BATCH = {m: pd.factorize(a.obs[batch_key].values, sort=True) for m, a in (('rna', rna), ('atac', atac))}
        BATCH = {m: (torch.as_tensor(c, dtype=torch.long, device=device), list(u)) for m, (c, u) in BATCH.items()}
    ## teachers: frozen copies on the device; each sees the same nuclei in its own feature view
    models, T = {}, {}
    for s in names:
        t = teachers[s]
        model = CLIP(n_peaks=t.prep.n_peaks, n_genes=t.prep.n_genes, **t.params)
        model.load_state_dict(t.model.state_dict())
        model.to(device).eval()
        if teacher_dropout:
            model.train()
        for p in model.parameters():
            p.requires_grad_(False)
        models[s] = model
        T[s] = {'rna': t.inputs(rna, 'rna', layer), 'atac': t.inputs(atac, 'atac', layer)}

    idx = {m: rng.permutation(S[m].shape[0]) for m in ['rna', 'atac']}
    n_val = {m: max(batch_size, int(0.05 * S[m].shape[0])) for m in ['rna', 'atac']}
    if any(S[m].shape[0] < n_val[m] + batch_size for m in S):
        raise ValueError(f'too few nuclei for batch_size {batch_size}: need at least {2 * batch_size} per modality')
    val_idx = {m: idx[m][:n_val[m]] for m in idx}
    train_idx = {m: idx[m][n_val[m]:] for m in idx}

    T1 = float(np.log(np.expm1(1.)))
    Tp = float(np.log(np.expm1(temperature)))
    student = CLIP(n_peaks=S['atac'].shape[1], n_genes=S['rna'].shape[1], num_units=num_units, num_layers=num_layers,
                   dropout_p=dropout_p, decoder_loss=None, final_activation=final_activation).to(device)
    kd = Knowledge_distillation_fn(device=device, paired=False, student_temperature=Tp, teacher_temperature=Tp, weights_temperature=T1,
                                   weigh_distil_by_align_type='batch', learn_temperatures=learn_temperature,
                                   align_teacher_weighting='argmax')
    disc = None
    if BATCH is not None and batch_adv > 0:
        disc = torch.nn.ModuleDict({m: torch.nn.Sequential(torch.nn.Linear(num_units, 128), torch.nn.ReLU(),
                                                           torch.nn.Linear(128, len(BATCH[m][1]))) for m in ['rna', 'atac']}).to(device)
    optimizer = torch.optim.AdamW(list(student.parameters()) + list(kd.parameters()) + (list(disc.parameters()) if disc is not None else []),
                                  lr=1e-3, weight_decay=0.01)

    def dense(X, i):
        return dense_rows(X, np.sort(i), device)

    def scales():
        return (torch.exp(1 / kd.get_temperature_scaling(kd.student_temperature)),
                torch.exp(1 / kd.get_temperature_scaling(kd.teacher_temperature)))

    def mmd_loss(zr, za):
        def k(x, y):
            d = (2 - 2 * x @ y.T).clamp_min(0)
            return sum(torch.exp(-d / (2 * s * s)) for s in mmd_sigmas) / len(mmd_sigmas)
        krr, kaa = k(zr, zr), k(za, za)
        n, m = len(zr), len(za)
        return (krr.sum() - krr.diagonal().sum()) / (n * (n - 1)) + (kaa.sum() - kaa.diagonal().sum()) / (m * (m - 1)) - 2 * k(zr, za).mean()

    def batch_terms(zr, za, ir, ia):
        zero = torch.zeros((), device=zr.device)
        out = {'adv': zero, 'adv_acc': float('nan'), 'bmmd': zero}
        if BATCH is None:
            return out
        ys = {'rna': BATCH['rna'][0][torch.as_tensor(ir, device=zr.device)], 'atac': BATCH['atac'][0][torch.as_tensor(ia, device=zr.device)]}
        zs = {'rna': zr, 'atac': za}
        if disc is not None:
            ce, acc = [], []
            for m in ['rna', 'atac']:
                logits = disc[m](_GradReverse.apply(zs[m], batch_adv))
                ce.append(F.cross_entropy(logits, ys[m]))
                acc.append(float((logits.argmax(1) == ys[m]).float().mean()))
            out['adv'], out['adv_acc'] = 0.5 * (ce[0] + ce[1]), float(np.mean(acc))
        if batch_mmd > 0:
            tot = []
            for m in ['rna', 'atac']:
                y, z = ys[m], zs[m]
                num, den = zero, 0
                for b in torch.unique(y):
                    sel = y == b
                    nb_ = int(sel.sum())
                    if nb_ < 8 or len(y) - nb_ < 8:
                        continue
                    num = num + nb_ * mmd_loss(z[sel], z[~sel])
                    den += nb_
                tot.append(num / den if den else zero)
            out['bmmd'] = 0.5 * (tot[0] + tot[1])
        return out

    def batch_losses(ir, ia):
        ir, ia = np.sort(ir), np.sort(ia)
        zr, _ = student(dense(S['rna'], ir), modality=0)
        za, _ = student(dense(S['atac'], ia), modality=1)
        distil, distil_T, align, align_T, off, off_T, tC = [], [], [], [], [], [], []
        for s in names:
            with torch.no_grad():
                tr_, _ = models[s](dense(T[s]['rna'], ir), modality=0)
                ta_, _ = models[s](dense(T[s]['atac'], ia), modality=1)
            tC.append(ta_ @ tr_.T)
            d, dT, a, aT, o, oT = kd(zr, za, tr_.detach(), ta_.detach(), 'teacher')
            distil.append(d); distil_T.append(dT); align.append(a); align_T.append(aT); off.append(o); off_T.append(oT)
        distil, distil_T, align, align_T, off, off_T = map(torch.stack, [distil, distil_T, align, align_T, off, off_T])
        mean_distil, w, w_T = kd.distil_loss_weighting(distil, distil_T, off - align, off_T - align_T)
        w_log = w.mean(1).detach().cpu().numpy()
        pick = int(torch.argmin(torch.stack(kd.all_teacher_ot_values)))
        if kd_ensemble == 'fused':
            s_scale, t_scale = scales()
            dl, dlT = kd.kl_forward(s_scale * (za @ zr.T), t_scale * sum(Wf[k] * tC[k] for k in range(K)))
            mean_distil = 0.5 * (dl.mean() + dlT.mean())
            w_log = Wf.cpu().numpy()
        elif W is not None:
            mean_distil = sum(W[k] * 0.5 * (distil[k].mean() + distil_T[k].mean()) for k in range(K))
            w_log = W.cpu().numpy()
        if ot_ensemble == 'fused':
            s_scale, _ = scales()
            if fuse_raw:
                Cz = sum(Wf[k] * tC[k] for k in range(K))
            else:
                Cz = sum(Wf[k] * (tC[k] - tC[k].mean()) / tC[k].std().clamp_min(1e-8) for k in range(K))
            plan = ot_solve(Cz.max() - Cz).plan
            logits = s_scale * (za @ zr.T)
            align_student = kd.align_loss_scale * 0.5 * (F.cross_entropy(logits, plan.argmax(1)) + F.cross_entropy(logits.T, plan.T.argmax(1)))
            kd.all_teacher_ot_plans, kd.all_teacher_ot_values = [], []
        elif ot_ensemble == 'fixed':
            ot_w = torch.zeros(K, device=zr.device)
            ot_w[names.index(ot_teacher)] = 1.0
            _, _, align_student, _, _, _ = kd(zr, za, tr_.detach(), ta_.detach(), 'student', ot_clip_loss_weights=ot_w)
        elif ot_ensemble in ('argmax', 'softmax'):
            ot_w = None
            if ot_ensemble == 'softmax':
                kd.align_teacher_weighting = 'softmax'
                ot_w = W
            _, _, align_student, _, _, _ = kd(zr, za, tr_.detach(), ta_.detach(), 'student', ot_clip_loss_weights=ot_w)
        else:
            raise ValueError(f'unknown ot_ensemble {ot_ensemble!r}')
        zr_c = za_c = None
        if mmd_weight > 0 and mmd_clean:
            was_training = student.training
            student.eval()
            zr_c, _ = student(dense(S['rna'], ir), modality=0)
            za_c, _ = student(dense(S['atac'], ia), modality=1)
            student.train(was_training)
            mmd = mmd_loss(zr_c, za_c)
        elif mmd_weight > 0:
            mmd = mmd_loss(zr, za)
        else:
            mmd = torch.zeros((), device=zr.device)
        bterms = batch_terms(zr_c, za_c, ir, ia) if (mmd_weight > 0 and mmd_clean) else batch_terms(zr, za, ir, ia)
        return mean_distil, align_student, w_log, mmd, pick, bterms

    def batches(index, rng_):
        r, a = rng_.permutation(index['rna']), rng_.permutation(index['atac'])
        nb = min(len(r), len(a)) // batch_size
        for b in range(nb):
            yield r[b * batch_size:(b + 1) * batch_size], a[b * batch_size:(b + 1) * batch_size]

    ## alignment-loss scale from the held-out training nuclei, before training
    with torch.no_grad():
        d_sum, a_sum, nb = 0.0, 0.0, 0
        for ir, ia in batches(val_idx, np.random.default_rng(seed)):
            dl, al, *_ = batch_losses(ir, ia)
            d_sum += dl.item(); a_sum += al.item(); nb += 1
    kd.align_loss_scale = (d_sum / nb) / (a_sum / nb)
    _log(verbose, f'align_loss_scale = {kd.align_loss_scale:.4f}')
    log = []
    for epoch in range(epochs):
        student.train()
        tot, dsum, asum, msum, wsum, nb = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        bsum = {'adv': 0.0, 'adv_acc': 0.0, 'bmmd': 0.0}
        picks = np.zeros(K)
        for ir, ia in batches(train_idx, rng):
            dl, al, w, mm, pk, bt = batch_losses(ir, ia)
            picks[pk] += 1
            loss = distil_lambda * dl + (1 - distil_lambda) * al
            if mmd_weight > 0:
                loss = loss + mmd_weight * mm
            if disc is not None:
                loss = loss + bt['adv']
            if batch_mmd > 0 and BATCH is not None:
                loss = loss + batch_mmd * bt['bmmd']
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tot += loss.item(); dsum += dl.item(); asum += al.item(); msum += mm.item(); wsum = wsum + w; nb += 1
            for k_ in bsum:
                bsum[k_] += float(bt[k_]) if k_ == 'adv_acc' else bt[k_].item()
        log.append({'epoch': epoch, 'loss': tot / nb, 'distil': dsum / nb, 'align': asum / nb, 'mmd': msum / nb,
                    **({f'batch_{k_}': v / nb for k_, v in bsum.items()} if BATCH is not None else {}),
                    **{f'w_{s}': float(x) for s, x in zip(names, wsum / nb)},
                    **{f'pick_{s}': float(x) for s, x in zip(names, picks / nb)},
                    'T_student': float(kd.get_temperature_scaling(kd.student_temperature))})
        if val_every and (epoch + 1) % val_every == 0:
            student.eval()
            vd, va, vm, vn = 0.0, 0.0, 0.0, 0
            with torch.no_grad():
                for ir, ia in batches(val_idx, np.random.default_rng(seed)):
                    dl, al, _, mm, _, _ = batch_losses(ir, ia)
                    vd += dl.item(); va += al.item(); vm += mm.item(); vn += 1
            vd, va, vm = vd / vn, va / vn, vm / vn
            log[-1].update({'val_loss': distil_lambda * vd + (1 - distil_lambda) * va + (mmd_weight * vm if mmd_weight > 0 else 0.0),
                            'val_distil': vd, 'val_align': va, 'val_mmd': vm})
            student.train()
        _log(verbose, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in log[-1].items()})
    student.eval()
    settings = dict(epochs=epochs, batch_size=batch_size, distil_lambda=distil_lambda, num_units=num_units, num_layers=num_layers,
                    dropout_p=dropout_p, final_activation=final_activation, n_hvg=n_hvg, n_top_peaks=n_top_peaks, temperature=temperature,
                    learn_temperature=learn_temperature, teacher_dropout=teacher_dropout, mmd_weight=mmd_weight,
                    mmd_sigmas=list(mmd_sigmas), mmd_clean=mmd_clean, ot_ensemble=ot_ensemble, ot_teacher=ot_teacher, fuse_raw=fuse_raw,
                    kd_ensemble=kd_ensemble, batch_key=batch_key, batch_mmd=batch_mmd, batch_adv=batch_adv, seed=seed)
    info = dict(method='KD-CLIP' if K == 1 else 'ECLARE', teachers=names,
                teacher_weights=None if W is None else {t: float(x) for t, x in zip(names, W.cpu())},
                align_loss_scale=float(kd.align_loss_scale), n_train={m: int(len(train_idx[m])) for m in train_idx},
                n_genes=int(S['rna'].shape[1]), n_peaks=int(S['atac'].shape[1]), settings=settings, training_log=log,
                train_seconds=round(time.time() - t0, 1))
    params = {'num_units': num_units, 'num_layers': num_layers, 'dropout_p': dropout_p, 'final_activation': final_activation,
              'decoder_loss': None}
    return EclareModel(model=student, prep=prep, genes=s_genes, peaks=s_peaks, params=params, kind='student', info=info)
