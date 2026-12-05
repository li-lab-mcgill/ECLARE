# %% [markdown]
# # Tutorial 3 — Downstream analyses with an ECLARE embedding
#
# Once RNA and ATAC nuclei share an embedding, analyses that normally need paired multiome data become possible on unpaired data:
#
# 1. **Cross-modal pairing**: each ATAC nucleus is matched to RNA nuclei close to it in the embedding.
# 2. **Label transfer**: cell types annotated in one modality are carried to the other.
# 3. **Enhancer–gene links**: the accessibility of a peak near a gene is correlated with the gene's expression across groups of
#    matched nuclei (metacells). In the manuscript, links supported this way connected immediate-early transcription factors to
#    their targets in MDD (Fig. 3E), and were checked against genuinely paired data (Fig. S14).
#
# The target (`PFC_Zhu`) is truly paired, so every result can be compared with the true pairing. The notebook reuses the student of
# Tutorial 1 (`tutorial_outputs/student_PFC_Zhu.pt`); run Tutorial 1 first.

# %%
import os
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib.pyplot as plt
import scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.cluster import KMeans
import eclare
from eclare.preprocessing import normalize_log1p, parse_peaks

DATA = os.environ.get('ECLARE_TUTORIAL_DATA', 'eclare_tutorial_data')
OUT = os.environ.get('ECLARE_TUTORIAL_OUT', 'tutorial_outputs')
t_rna, t_atac = ad.read_h5ad(f'{DATA}/PFC_Zhu_rna.h5ad'), ad.read_h5ad(f'{DATA}/PFC_Zhu_atac.h5ad')
student = eclare.load_model(f'{OUT}/student_PFC_Zhu.pt')
z_rna, z_atac = student.embed_rna(t_rna), student.embed_atac(t_atac)
labels = t_rna.obs['cell_type'].astype(str).values
print(student.info['method'], 'student |', z_rna.shape, z_atac.shape)

# %% [markdown]
# ## 1. Cross-modal pairing
#
# For each ATAC nucleus we take the RNA nucleus with the highest cosine similarity. With unpaired data the "true partner" does not
# exist; here we can check how often the match is the true partner (an exact match is not expected: nuclei of the same cell state
# are interchangeable) and how often it has the same cell type.

# %%
S = z_atac @ z_rna.T  # embeddings are L2-normalised: dot product = cosine
match = S.argmax(1)
print(f'nearest RNA nucleus is the true partner: {np.mean(match == np.arange(len(match))):.3f} (random: {1 / len(match):.4f})')
print(f'nearest RNA nucleus has the same cell type: {np.mean(labels[match] == labels):.3f}')
rank_true = (S > S[np.arange(len(S)), np.arange(len(S))][:, None]).sum(1)
print(f'median rank of the true partner among {len(S)} RNA nuclei: {int(np.median(rank_true))}')

# %% [markdown]
# ## 2. Label transfer RNA → ATAC
#
# A 15-nearest-neighbour vote of RNA labels predicts each ATAC nucleus's cell type.

# %%
k = 15
nn = np.argpartition(-S, k, axis=1)[:, :k]
pred = np.array([pd.Series(labels[row]).value_counts().index[0] for row in nn])
print(f'label transfer accuracy: {np.mean(pred == labels):.3f}')
conf = pd.crosstab(pd.Series(labels, name='published label'), pd.Series(pred, name='transferred label'), normalize='index')
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(conf.values, cmap='Blues', vmin=0, vmax=1)
ax.set_xticks(range(conf.shape[1])); ax.set_xticklabels(conf.columns, rotation=90, fontsize=8)
ax.set_yticks(range(conf.shape[0])); ax.set_yticklabels(conf.index, fontsize=8)
ax.set_xlabel('transferred label'); ax.set_ylabel('published label'); plt.colorbar(im, ax=ax, fraction=0.04)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 3. Enhancer–gene links on metacells
#
# We group RNA and ATAC nuclei together into 150 metacells by k-means on the joint embedding, average the normalised expression of
# each metacell's RNA nuclei and the normalised accessibility of its ATAC nuclei, and correlate (Spearman), across metacells, each
# highly variable gene with every peak within 50 kb of its transcription start site. Two references:
#
# * **true pairing**: the same metacells, but each metacell's accessibility is taken from the true ATAC partners of its RNA nuclei;
# * **random pairing**: ATAC nuclei assigned to metacells at random (same sizes).
#
# If the embedding pairs nuclei of the same cell state, its link correlations should agree with the true-pairing ones far better
# than random pairing does.

# %%
km = KMeans(n_clusters=150, n_init=4, random_state=0).fit(np.vstack([z_rna, z_atac]))
c_rna, c_atac = km.labels_[:len(z_rna)], km.labels_[len(z_rna):]
X_rna = normalize_log1p(t_rna.X)
X_atac = normalize_log1p(t_atac.X)
hvg = eclare.preprocessing.seurat_hvg(X_rna, 2000)
genes = t_rna.var_names[hvg]
coords = pd.read_csv(f'{DATA}/gene_coords_grch38.tsv', sep='\t').drop_duplicates('gene_name').set_index('gene_name')
coords = coords.loc[coords.index.intersection(genes)]
tss = np.where(coords['strand'] == '+', coords['chromStart'], coords['chromEnd'])
p_chr, p_start, p_end = parse_peaks(t_atac.var_names)
p_mid = (p_start + p_end) // 2
pairs = []  # (gene, peak index)
for g, c, t in zip(coords.index, coords['chrom'], tss):
    sel = np.flatnonzero((p_chr == c) & (np.abs(p_mid - t) <= 50_000))
    pairs += [(g, j) for j in sel]
pairs = pd.DataFrame(pairs, columns=['gene', 'peak'])
print(f'{len(coords)} genes with coordinates, {len(pairs)} gene-peak pairs within 50 kb')


def group_means(X, groups, n):
    G = sp.csr_matrix((np.ones(len(groups)), (groups, np.arange(len(groups)))), shape=(n, len(groups)))
    size = np.asarray(G.sum(1)).ravel()
    return np.asarray((G @ X).todense()) / np.maximum(size, 1)[:, None], size


def link_correlations(rna_groups, atac_groups, n=150, min_size=5):
    R, nr = group_means(X_rna[:, t_rna.var_names.get_indexer(pairs['gene'].unique())], rna_groups, n)
    A, na = group_means(X_atac[:, np.unique(pairs['peak'])], atac_groups, n)
    ok = (nr >= min_size) & (na >= min_size)
    gi = pd.Index(pairs['gene'].unique()).get_indexer(pairs['gene'])
    pi = pd.Index(np.unique(pairs['peak'])).get_indexer(pairs['peak'])
    Rr = rankdata(R[ok], axis=0); Ar = rankdata(A[ok], axis=0)
    Rr = (Rr - Rr.mean(0)) / (Rr.std(0) + 1e-12); Ar = (Ar - Ar.mean(0)) / (Ar.std(0) + 1e-12)
    return (Rr[:, gi] * Ar[:, pi]).mean(0), int(ok.sum())


r_eclare, n_ok = link_correlations(c_rna, c_atac)
r_true, _ = link_correlations(c_rna, c_rna)  # ATAC nucleus i is the true partner of RNA nucleus i
r_random, _ = link_correlations(c_rna, np.random.default_rng(0).permutation(c_atac))
agree = lambda x, y: pd.Series(x).corr(pd.Series(y), method='spearman')
print(f'{n_ok} metacells with >= 5 RNA and >= 5 ATAC nuclei')
print(f'agreement of link correlations with the true pairing: ECLARE {agree(r_eclare, r_true):.3f}, random pairing {agree(r_random, r_true):.3f}')
strong = np.abs(r_true) > 0.5
print(f'links with |r_true| > 0.5: {strong.sum()}; same sign under ECLARE pairing: {np.mean(np.sign(r_eclare[strong]) == np.sign(r_true[strong])):.3f}, '
      f'under random pairing: {np.mean(np.sign(r_random[strong]) == np.sign(r_true[strong])):.3f}')

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)
for ax, (name, r) in zip(axes, [('ECLARE pairing', r_eclare), ('random pairing', r_random)]):
    ax.hexbin(r_true, r, gridsize=60, bins='log', cmap='viridis')
    ax.plot([-1, 1], [-1, 1], 'w--', lw=1)
    ax.set_xlabel('link correlation, true pairing'); ax.set_title(f'{name} (agreement {agree(r, r_true):.2f})')
axes[0].set_ylabel('link correlation')
plt.tight_layout(); plt.show()

# %% [markdown]
# The manuscript applies the same idea at scale with SEACells metacells, brainSCOPE enhancer–gene links and sc-compReg
# (`scripts/downstream/`), and validates the links against paired multiome data with a permutation null (Fig. S14).
