# %% [markdown]
# # Tutorial 2 — Student options: KD-CLIP vs ECLARE, teacher weighting, the MMD term, batch effects
#
# This notebook compares the main options of `eclare.train_student` on the data of Tutorial 1 (target `PFC_Zhu`, teachers trained
# on `DLPFC_Anderson` and `DLPFC_Ma`). It reuses the teachers saved by Tutorial 1 (`tutorial_outputs/`) and retrains them if they
# are missing. Each student takes about a minute on a GPU.

# %%
import os
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib.pyplot as plt
import torch
import eclare
from eclare.metrics import foscttm_score, modality_mixing, label_transfer_accuracy

DATA = os.environ.get('ECLARE_TUTORIAL_DATA', 'eclare_tutorial_data')
OUT = os.environ.get('ECLARE_TUTORIAL_OUT', 'tutorial_outputs')
os.makedirs(OUT, exist_ok=True)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
load = lambda name: (ad.read_h5ad(f'{DATA}/{name}_rna.h5ad'), ad.read_h5ad(f'{DATA}/{name}_atac.h5ad'))
target = 'PFC_Zhu'
t_rna, t_atac = load(target)
teachers = {}
for name in ['DLPFC_Anderson', 'DLPFC_Ma']:
    path = f'{OUT}/teacher_{name}.pt'
    if os.path.exists(path):
        teachers[name] = eclare.load_model(path, device=DEVICE)
    else:  # same steps as Tutorial 1
        rna, atac = load(name)
        rna = rna[:, rna.var_names.intersection(t_rna.var_names)].copy()
        atac = eclare.harmonize_peaks(atac, t_atac.var_names)
        atac = atac[:, np.asarray(atac.X.sum(axis=0)).ravel() > 0].copy()
        teachers[name] = eclare.train_teacher(rna, atac, epochs=30, seed=0, device=DEVICE, verbose=False)
        teachers[name].save(path)
rng = np.random.default_rng(0)
rna_u, atac_u = t_rna[rng.permutation(t_rna.n_obs)].copy(), t_atac[rng.permutation(t_atac.n_obs)].copy()
labels = t_rna.obs['cell_type'].astype(str).values


def evaluate(model):
    zr, za = model.embed_rna(t_rna), model.embed_atac(t_atac)
    return {'1-FOSCTTM': foscttm_score(zr, za), 'modality mixing': modality_mixing(zr, za),
            'label transfer': label_transfer_accuracy(zr, labels, za, labels)}

# %% [markdown]
# ## The loss and its options
#
# The student minimises `distil_lambda × KD + (1 − distil_lambda) × OT-CLIP [+ mmd_weight × MMD] [+ batch terms]`.
#
# | option | default | meaning |
# |---|---|---|
# | `distil_lambda` | 0.1 | weight of the KD term (matching the teachers' similarity distributions) vs the OT-CLIP term (matching nuclei paired by optimal transport on the teachers' similarities) |
# | `ot_ensemble` | `'argmax'` | how several teachers give the OT-CLIP targets: `'argmax'` the teacher with the lowest transport cost in each batch (original ECLARE); `'softmax'` the average of the teachers' plans; `'fused'` one plan on the weighted consensus of the teachers' similarities; `'fixed'` one chosen teacher (`ot_teacher`) |
# | `fuse_raw` | False | with `'fused'`: average the raw cosine similarities (True) or batch-standardised ones (False) |
# | `kd_ensemble` | `'mixture'` | KD towards a weighted mixture of the teachers' distributions, or `'fused'`: towards the distribution of their averaged similarities |
# | `teacher_weights` | None | None: ECLARE's confidence weights (KD) and uniform weights (fused modes); `'uniform'`; or a dict `{teacher: weight}` |
# | `mmd_weight`, `mmd_sigmas` | 0, (0.02–0.2) | maximum mean discrepancy between the student's RNA and ATAC embeddings in a batch: pulls the two distributions together without using any pairing or label; bandwidths on the unit sphere |
# | `mmd_clean` | False | compute the MMD on a dropout-free pass (useful when `dropout_p > 0`) |
# | `dropout_p` | 0.3 | dropout of the student encoders; the revised manuscript uses 0 with the MMD term |
# | `batch_key`, `batch_mmd`, `batch_adv` | None, 0, 0 | optional batch-correction terms on the student: within-modality MMD between each batch label and the rest, or an adversarial batch classifier |
# | `epochs`, `batch_size` | 10, 800 | training length; RNA and ATAC batches are drawn independently (unpaired) |
#
# `eclare.RECOMMENDED_STUDENT` = `dict(distil_lambda=0.1, dropout_p=0, mmd_weight=10, mmd_sigmas=(0.02, 0.05, 0.1, 0.2, 0.35),
# ot_ensemble='fused', fuse_raw=True)`, the settings of the revised manuscript.

# %% [markdown]
# ## Compare students
#
# * **KD-CLIP**: one teacher. Its quality depends on which paired dataset is chosen.
# * **ECLARE, original settings**: both teachers, dropout 0.3, argmax OT targets, no MMD (as published in 2025).
# * **ECLARE, revised settings**: `RECOMMENDED_STUDENT`, with uniform weights or weights favouring one teacher.
# * **ECLARE + batch term**: the revised settings plus a donor-level batch MMD.

# %%
variants = {
    'KD-CLIP (DLPFC_Anderson)': dict(teachers={'DLPFC_Anderson': teachers['DLPFC_Anderson']}, **eclare.RECOMMENDED_STUDENT),
    'KD-CLIP (DLPFC_Ma)': dict(teachers={'DLPFC_Ma': teachers['DLPFC_Ma']}, **eclare.RECOMMENDED_STUDENT),
    'ECLARE, original settings': dict(teachers=teachers),
    'ECLARE, revised settings': dict(teachers=teachers, **eclare.RECOMMENDED_STUDENT),
    'ECLARE, revised, weights 0.8 / 0.2': dict(teachers=teachers, teacher_weights={'DLPFC_Anderson': 0.8, 'DLPFC_Ma': 0.2},
                                               **eclare.RECOMMENDED_STUDENT),
    'ECLARE, revised + donor batch MMD': dict(teachers=teachers, batch_key='donor', batch_mmd=1.0, **eclare.RECOMMENDED_STUDENT),
}
rows, students = [], {}
for name, kw in variants.items():
    tch = kw.pop('teachers')
    students[name] = eclare.train_student(rna_u, atac_u, tch, epochs=10, seed=0, device=DEVICE, verbose=False, **kw)
    rows.append({'student': name, **evaluate(students[name])})
    print(f'{name}: done in {students[name].info["train_seconds"]:.0f} s', flush=True)
res = pd.DataFrame(rows).set_index('student')
res.round(3)

# %%
ax = res.plot.barh(figsize=(8, 4.5), width=0.8)
ax.set_xlim(0, 1); ax.invert_yaxis(); ax.set_xlabel('score'); ax.legend(loc='lower right', fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# On this small example the differences are modest and single runs vary with the seed; the manuscript compares variants over
# several targets and seeds (Figs. 2 and S3–S5). Two general points hold: combining teachers removes the need to choose one paired
# dataset, and the MMD term keeps the RNA and ATAC embeddings mixed when dropout is off.
#
# ## Teacher weights
#
# With fixed `teacher_weights`, the KD mixture and the consensus OT use these weights. The manuscript's ECLARE students use
# leave-one-source-out (LOSO) weights: stacking weights fitted on the *other* paired datasets, each scored only by the teachers that
# never saw it (`scripts/benchmark_zeroshot/students/ensemble_diagnostics.py`). This needs at least three paired datasets; with two
# teachers, uniform weights (the default of the fused modes) are the natural choice.
#
# ## Applying ECLARE to your own data
#
# 1. **Raw counts** in `.X` (or pass `layer=`) for the target and for every paired dataset. RNA and ATAC files of a paired dataset
#    must list the same nuclei in the same order.
# 2. **Features.** Genes as symbols. Peaks as `chr:start-end` (or `chr-start-end`) on the same genome build. Re-express each paired
#    dataset's ATAC counts on the target's peaks with `eclare.harmonize_peaks(atac, target_atac.var_names)`, and keep the genes it
#    shares with the target. Features a teacher expects but the target lacks are set to zero (with a warning).
# 3. **Teachers:** `eclare.train_teacher(rna, atac)` per paired dataset (manuscript: 100 epochs).
# 4. **Student:** `eclare.train_student(target_rna, target_atac, teachers, **eclare.RECOMMENDED_STUDENT)`. At least 1,600 nuclei
#    per modality with the default batch size of 800.
# 5. **Embed:** `student.embed_rna(adata)`, `student.embed_atac(adata)`; save with `student.save(path)`, reload with
#    `eclare.load_model(path)`.
#
# The models of the manuscript are deposited with the reproducibility bundle (see `reproducibility/README.md`); harness
# checkpoints (`teacher.pt`, `student.pt`) load directly with `eclare.load_model`. The original training scripts based on dataset
# setups and MLflow (`scripts/clip_scripts`, `scripts/eclare_scripts`) remain available for the manuscript's Fig. 4 and Fig. 5
# models.
