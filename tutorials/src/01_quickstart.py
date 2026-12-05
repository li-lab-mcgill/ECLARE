# %% [markdown]
# # Tutorial 1 — ECLARE quickstart: teachers on paired data, a student on unpaired data
#
# ECLARE integrates single-nucleus RNA (snRNA-seq) and chromatin accessibility (snATAC-seq) measured in **different** nuclei
# ("diagonal" integration). It works in two steps:
#
# 1. **Teachers.** A contrastive (CLIP) model is trained on each available *paired* multiome dataset, where RNA and ATAC come from
#    the same nuclei, so the true RNA–ATAC pairs are known.
# 2. **Student.** A new model is trained on the *unpaired* target data. It learns from the teachers: they score how similar each
#    target RNA nucleus is to each target ATAC nucleus, and the student imitates these similarities (knowledge distillation, KD) and
#    the RNA–ATAC matches obtained from them by optimal transport (OT-CLIP). With one teacher the student is called KD-CLIP; with
#    several, ECLARE.
#
# This notebook runs both steps on small subsets of three public paired datasets of human prefrontal cortex. We use `PFC_Zhu` as
# the target and hide its pairing from the student; because the target is in fact paired, we can then measure how well the student
# matches each RNA nucleus to its true ATAC partner. Runtime: a few minutes on a GPU (longer on CPU).
#
# **Data.** The tutorial dataset (raw counts; see its README) is on Zenodo. Download and unpack it, and point
# `ECLARE_TUTORIAL_DATA` to the folder (default: `./eclare_tutorial_data`).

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
print('eclare', eclare.__version__, '| torch', torch.__version__, '| device', DEVICE)


def load(name):
    """RNA and ATAC AnnData of one dataset (raw counts; rows are the same nuclei in both files)."""
    return ad.read_h5ad(f'{DATA}/{name}_rna.h5ad'), ad.read_h5ad(f'{DATA}/{name}_atac.h5ad')


data = {name: load(name) for name in ['DLPFC_Anderson', 'DLPFC_Ma', 'PFC_Zhu']}
for name, (rna, atac) in data.items():
    print(f'{name:15s} {rna.n_obs:6d} nuclei | {rna.n_vars:6d} genes | {atac.n_vars:7d} peaks | {rna.obs.cell_type.nunique()} cell types')

# %% [markdown]
# ## 1. Put every dataset on the target's features
#
# A teacher must read the target nuclei with the same features it was trained on. Genes are matched by name. Peaks differ between
# datasets (each study called its own peaks), so we re-express each source dataset's ATAC counts on the **target's peak set**:
# `eclare.harmonize_peaks` assigns every source peak to the target peak it overlaps most and sums the counts; target peaks that no
# source peak overlaps carry no information for that teacher and are dropped. The target itself is left untouched.

# %%
target = 'PFC_Zhu'
t_rna, t_atac = data[target]
sources = {}
for name in ['DLPFC_Anderson', 'DLPFC_Ma']:
    rna, atac = data[name]
    genes = rna.var_names.intersection(t_rna.var_names)          # genes shared with the target
    atac_h = eclare.harmonize_peaks(atac, t_atac.var_names)      # ATAC counts on the target's peaks
    atac_h = atac_h[:, np.asarray(atac_h.X.sum(axis=0)).ravel() > 0].copy()  # drop target peaks this dataset never covers
    sources[name] = (rna[:, genes].copy(), atac_h)
    info = atac_h.uns['harmonize_peaks']
    print(f'{name}: {len(genes)} shared genes; {info["n_peaks_mapped"]} of {info["n_peaks_in"]} peaks mapped onto '
          f'{info["n_reference_peaks_covered"]} target peaks')

# %% [markdown]
# ## 2. Train one teacher per paired dataset
#
# `eclare.train_teacher` fits ECLARE's preprocessing on the teacher's nuclei (RNA: library-size normalisation, log1p, 10,000 highly
# variable genes; ATAC: TF-IDF, normalisation, log1p; both scaled per feature) and trains a CLIP model whose RNA and ATAC encoders
# map paired nuclei close together. The manuscript trains teachers for 100 epochs; 30 are enough for this small example.

# %%
teachers = {}
for name, (rna, atac) in sources.items():
    teachers[name] = eclare.train_teacher(rna, atac, epochs=30, seed=0, device=DEVICE, verbose=False)
    teachers[name].save(f'{OUT}/teacher_{name}.pt')
    print(f'{name}: final contrastive loss {teachers[name].info["loss"][-1]:.3f} '
          f'({teachers[name].prep.n_genes} genes, {teachers[name].prep.n_peaks} peaks)')

# %% [markdown]
# ## 3. Make the target unpaired
#
# The student must not see which RNA nucleus goes with which ATAC nucleus. We shuffle the two modalities independently and keep
# the original barcodes aside, only to evaluate the result.

# %%
rng = np.random.default_rng(0)
rna_u = t_rna[rng.permutation(t_rna.n_obs)].copy()
atac_u = t_atac[rng.permutation(t_atac.n_obs)].copy()
print('RNA and ATAC rows still aligned?', bool((rna_u.obs_names == atac_u.obs_names).all()))

# %% [markdown]
# ## 4. Train the ECLARE student
#
# `eclare.train_student` takes the unpaired target counts and the teachers. `eclare.RECOMMENDED_STUDENT` holds the settings of the
# revised manuscript's student: no dropout, an MMD term that pulls the RNA and ATAC embedding distributions together
# (`mmd_weight=10`), and OT-CLIP targets computed from the teachers' **consensus** similarity (`ot_ensemble='fused'`,
# `fuse_raw=True`). Tutorial 2 explains these options.

# %%
print(eclare.RECOMMENDED_STUDENT)
student = eclare.train_student(rna_u, atac_u, teachers, **eclare.RECOMMENDED_STUDENT, epochs=10, seed=0, device=DEVICE,
                               verbose=False)
log = pd.DataFrame(student.info['training_log'])
log[['epoch', 'loss', 'distil', 'align', 'mmd']].round(4)

# %% [markdown]
# ## 5. Embed and evaluate
#
# The student embeds raw counts of any nucleus of this dataset. Because `PFC_Zhu` is truly paired, three checks are possible:
#
# * **1 − FOSCTTM**: for each nucleus, the fraction of the other modality's nuclei that are *farther* than its true partner,
#   averaged (1 = every true partner is the nearest; 0.5 = random).
# * **Modality mixing**: the fraction of each nucleus's 30 nearest neighbours that come from the other modality (0.5 = perfect
#   mixing when both modalities have the same number of nuclei).
# * **Label transfer**: cell types of ATAC nuclei predicted from their nearest RNA nuclei, compared with the published labels.

# %%
z_rna, z_atac = student.embed_rna(t_rna), student.embed_atac(t_atac)  # original order: row i of both = the same nucleus
labels = t_rna.obs['cell_type'].astype(str).values
results = {'ECLARE (2 teachers)': (z_rna, z_atac)}
for name, t in teachers.items():  # teachers applied directly to the target, for reference
    results[f'teacher {name} (zero-shot)'] = (t.embed_rna(t_rna), t.embed_atac(t_atac))
rows = []
for k, (zr, za) in results.items():
    rows.append({'model': k, '1-FOSCTTM': foscttm_score(zr, za), 'modality mixing': modality_mixing(zr, za),
                 'label transfer RNA->ATAC': label_transfer_accuracy(zr, labels, za, labels)})
pd.DataFrame(rows).set_index('model').round(3)

# %% [markdown]
# The student pairs nuclei about as well as the better of the two teachers applied directly to the target, mixes the two modalities at least as well, and preserves cell types better (label transfer). Which teacher is better is not known in advance on truly unpaired data; combining them removes that choice.

# %% [markdown]
# ## 6. Visualise the joint embedding

# %%
import umap
Z = np.vstack([z_rna, z_atac])
xy = umap.UMAP(metric='cosine', random_state=0).fit_transform(Z)
mod = np.r_[['RNA'] * len(z_rna), ['ATAC'] * len(z_atac)]
ct = np.r_[labels, labels]
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for m, c in [('RNA', '#1f77b4'), ('ATAC', '#ff7f0e')]:
    axes[0].scatter(*xy[mod == m].T, s=2, c=c, label=m, alpha=0.5, rasterized=True)
axes[0].legend(markerscale=5); axes[0].set_title('modality')
cats = pd.Categorical(ct)
cmap = plt.get_cmap('tab20', len(cats.categories))
for i, cat in enumerate(cats.categories):
    sel = cats == cat
    axes[1].scatter(*xy[sel].T, s=2, color=cmap(i), label=cat, rasterized=True)
axes[1].legend(markerscale=5, fontsize=7, loc='center left', bbox_to_anchor=(1, 0.5)); axes[1].set_title('cell type')
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7. Save and reload
#
# A saved model contains the encoders, the fitted preprocessing and the input feature names, so it can embed new raw counts later.

# %%
student.save(f'{OUT}/student_{target}.pt')
reloaded = eclare.load_model(f'{OUT}/student_{target}.pt')
print(reloaded.kind, reloaded.info['method'], '| identical embeddings after reload:',
      np.allclose(reloaded.embed_rna(t_rna[:500]), z_rna[:500], atol=1e-6))

# %% [markdown]
# **Next:** Tutorial 2 covers the student's options (KD-CLIP vs ECLARE, teacher weights, the MMD term, batch effects) and how to
# apply ECLARE to your own data; Tutorial 3 uses the embedding for downstream analyses (cross-modal pairing, label transfer and
# enhancer–gene links).
