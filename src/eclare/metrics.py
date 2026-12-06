"""Simple, dependency-light metrics of RNA / ATAC embeddings (numpy only).

* :func:`foscttm_score`: 1 - FOSCTTM for paired nuclei (higher is better; 0.5 = random).
* :func:`modality_mixing`: fraction of each nucleus's nearest neighbours that come from the other modality.
* :func:`label_transfer_accuracy`: k-NN label transfer from one modality to the other.

The full metric set of the manuscript (NMI / ARI after Leiden clustering, ASW, iLISI, kBET) is in :mod:`eclare.eval_utils`
(extra ``metrics``).
"""
import numpy as np

__all__ = ['foscttm_score', 'modality_mixing', 'label_transfer_accuracy']


def _unit(z):
    z = np.asarray(z, dtype=np.float32)
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)


def foscttm_score(rna_latents, atac_latents, block=4096):
    """1 - FOSCTTM of paired embeddings (row i of both matrices is the same nucleus), with cosine similarity.

    FOSCTTM is the mean, over nuclei and both directions, of the fraction of other-modality nuclei closer than the true partner."""
    r, a = _unit(rna_latents), _unit(atac_latents)
    n = len(r)
    closer_r = closer_a = 0.0
    for i in range(0, n, block):
        rows = np.arange(min(block, n - i))
        C = r[i:i + block] @ a.T  # rna rows vs all atac; true partners on the shifted diagonal (same products, same rounding)
        closer_r += (C > C[rows, i + rows][:, None]).sum()
        C = a[i:i + block] @ r.T
        closer_a += (C > C[rows, i + rows][:, None]).sum()
    return float(1 - 0.5 * (closer_r + closer_a) / (n * n))


def modality_mixing(rna_latents, atac_latents, k=30, block=4096):
    """Mean fraction of the k nearest neighbours (cosine, RNA and ATAC pooled) that belong to the other modality."""
    X = np.vstack([_unit(rna_latents), _unit(atac_latents)])
    mod = np.r_[np.zeros(len(rna_latents)), np.ones(len(atac_latents))]
    fr = []
    for i in range(0, len(X), block):
        S = X[i:i + block] @ X.T
        S[np.arange(len(S)), np.arange(i, i + len(S))] = -np.inf
        nn = np.argpartition(-S, k, axis=1)[:, :k]
        fr.append((mod[nn] != mod[i:i + len(S), None]).mean(1))
    return float(np.concatenate(fr).mean())


def label_transfer_accuracy(source_latents, source_labels, target_latents, target_labels, k=15, block=4096):
    """Accuracy of k-NN majority-vote label transfer from source nuclei (e.g. RNA) to target nuclei (e.g. ATAC), cosine similarity."""
    s, t = _unit(source_latents), _unit(target_latents)
    source_labels, target_labels = np.asarray(source_labels), np.asarray(target_labels)
    pred = []
    for i in range(0, len(t), block):
        nn = np.argpartition(-(t[i:i + block] @ s.T), k, axis=1)[:, :k]
        for row in source_labels[nn]:
            u, c = np.unique(row, return_counts=True)
            pred.append(u[np.argmax(c)])
    return float((np.asarray(pred) == target_labels).mean())
