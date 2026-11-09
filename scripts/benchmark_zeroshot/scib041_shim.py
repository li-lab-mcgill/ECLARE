"""
scib-metrics 0.4.1 behaviour for eclare.eval_utils.align_metrics, which was written for (and produced the published Fig. 2a CSVs with)
scib-metrics 0.4.1: ilisi_knn and nmi_ari_cluster_labels_leiden take the sparse kNN *distance* matrix built in align_metrics.
eclare_env has scib-metrics 0.5.1, where both functions expect a NeighborsResults object, and Leiden runs on UMAP connectivities instead
of that matrix. The functions below are copied from scib-metrics 0.4.1 (scib_metrics/_lisi.py, _nmi_ari.py, utils/_lisi.py,
utils/_utils.py; BSD 3-Clause License, Copyright (c) 2022 Adam Gayoso et al.), so that every method - and the published CLIP latents in
the evaluator self-test - is scored exactly as in the original benchmark. patch() swaps them into eclare.eval_utils.
"""
import warnings
from functools import partial

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import csr_matrix, spmatrix
from sklearn.metrics.cluster import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import check_array


## ---------------------------------------------------------------- utils/_utils.py
def check_square(X):
    if X.shape[0] != X.shape[1]:
        raise ValueError("X must be a square matrix")


def convert_knn_graph_to_idx(X: csr_matrix):
    check_array(X, accept_sparse="csr")
    check_square(X)
    n_neighbors = np.unique(X.nonzero()[0], return_counts=True)[1]
    if len(np.unique(n_neighbors)) > 1:
        raise ValueError("Each cell must have the same number of neighbors.")
    n_neighbors = int(np.unique(n_neighbors)[0])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Precomputed sparse input")
        nn_obj = NearestNeighbors(n_neighbors=n_neighbors, metric="precomputed").fit(X)
        kneighbors = nn_obj.kneighbors(X)
    return kneighbors


## ---------------------------------------------------------------- utils/_lisi.py
@chex.dataclass
class _NeighborProbabilityState:
    H: float
    P: chex.ArrayDevice
    Hdiff: float
    beta: float
    betamin: float
    betamax: float
    tries: int


@jax.jit
def _Hbeta(knn_dists_row, beta):
    P = jnp.exp(-knn_dists_row * beta)
    sumP = jnp.nansum(P)
    H = jnp.where(sumP == 0, 0, jnp.log(sumP) + beta * jnp.nansum(knn_dists_row * P) / sumP)
    P = jnp.where(sumP == 0, jnp.zeros_like(knn_dists_row), P / sumP)
    return H, P


@jax.jit
def _get_neighbor_probability(knn_dists_row, perplexity, tol):
    beta = 1
    betamin = -jnp.inf
    betamax = jnp.inf
    H, P = _Hbeta(knn_dists_row, beta)
    Hdiff = H - jnp.log(perplexity)

    def _step(state):
        Hdiff, beta, betamin, betamax, tries = state.Hdiff, state.beta, state.betamin, state.betamax, state.tries
        new_betamin = jnp.where(Hdiff > 0, beta, betamin)
        new_betamax = jnp.where(Hdiff > 0, betamax, beta)
        new_beta = jnp.where(Hdiff > 0, jnp.where(betamax == jnp.inf, beta * 2, (beta + betamax) / 2),
                             jnp.where(betamin == -jnp.inf, beta / 2, (beta + betamin) / 2))
        new_H, new_P = _Hbeta(knn_dists_row, new_beta)
        return _NeighborProbabilityState(H=new_H, P=new_P, Hdiff=new_H - jnp.log(perplexity), beta=new_beta, betamin=new_betamin, betamax=new_betamax, tries=tries + 1)

    def _not_converged(state):
        return jnp.logical_and(jnp.abs(state.Hdiff) > tol, state.tries < 50)

    init = _NeighborProbabilityState(H=H, P=P, Hdiff=Hdiff, beta=beta, betamin=betamin, betamax=betamax, tries=0)
    final = jax.lax.while_loop(_not_converged, _step, init)
    return final.H, final.P


def _compute_simpson_index_cell(knn_dists_row, knn_labels_row, n_batches, perplexity, tol):
    H, P = _get_neighbor_probability(knn_dists_row, perplexity, tol)

    def _non_zero_H_simpson():
        sumP = jnp.bincount(knn_labels_row, weights=P, length=n_batches)
        return jnp.where(knn_labels_row.shape[0] == P.shape[0], jnp.dot(sumP, sumP), 1)

    return jnp.where(H == 0, -1, _non_zero_H_simpson())


def compute_simpson_index(knn_dists, knn_idx, labels, n_labels, perplexity=30, tol=1e-5):
    knn_dists, knn_idx, labels = jnp.array(knn_dists), jnp.array(knn_idx), jnp.array(labels)
    knn_labels = labels[knn_idx]
    simpson_fn = partial(_compute_simpson_index_cell, n_batches=n_labels, perplexity=perplexity, tol=tol)
    return np.array(jax.device_get(jax.vmap(simpson_fn)(knn_dists, knn_labels)))


## ---------------------------------------------------------------- _lisi.py
def lisi_knn(X: csr_matrix, labels, perplexity=None):
    labels = np.asarray(pd.Categorical(labels).codes)
    knn_dists, knn_idx = convert_knn_graph_to_idx(X)
    if perplexity is None:
        perplexity = np.floor(knn_idx.shape[1] / 3)
    n_labels = len(np.unique(labels))
    simpson = compute_simpson_index(knn_dists, knn_idx, labels, n_labels, perplexity=perplexity)
    return 1 / simpson


def ilisi_knn(X: csr_matrix, batches, perplexity=None, scale=True):
    batches = np.asarray(pd.Categorical(batches).codes)
    lisi = lisi_knn(X, batches, perplexity=perplexity)
    ilisi = np.nanmedian(lisi)
    if scale:
        nbatches = len(np.unique(batches))
        ilisi = (ilisi - 1) / (nbatches - 1)
    return ilisi


## ---------------------------------------------------------------- _nmi_ari.py
def _compute_clustering_leiden(connectivity_graph: spmatrix, resolution: float):
    g = sc._utils.get_igraph_from_adjacency(connectivity_graph)
    clustering = g.community_leiden(objective_function="modularity", weights="weight", resolution_parameter=resolution)
    return np.asarray(clustering.membership)


def _compute_nmi_ari_cluster_labels(X, labels, resolution=1.0):
    labels_pred = _compute_clustering_leiden(X, resolution)
    return normalized_mutual_info_score(labels, labels_pred, average_method="arithmetic"), adjusted_rand_score(labels, labels_pred)


def nmi_ari_cluster_labels_leiden(X: spmatrix, labels, optimize_resolution=True, resolution=1.0, n_jobs=1):
    X = check_array(X, accept_sparse=True, ensure_2d=True)
    check_square(X)
    if optimize_resolution:
        n = 10
        resolutions = np.array([2 * x / n for x in range(1, n + 1)])
        out = [_compute_nmi_ari_cluster_labels(X, labels, r) for r in resolutions]
        nmi_ari = np.array(out)
        nmi, ari = nmi_ari[np.argmax(nmi_ari[:, 0]), :]
        return {"nmi": nmi, "ari": ari}
    nmi, ari = _compute_nmi_ari_cluster_labels(X, labels, resolution)
    return {"nmi": nmi, "ari": ari}


def patch():
    """Use the scib-metrics 0.4.1 functions inside eclare.eval_utils.align_metrics"""
    import eclare.eval_utils as eu
    eu.ilisi_knn = ilisi_knn
    eu.nmi_ari_cluster_labels_leiden = nmi_ari_cluster_labels_leiden
