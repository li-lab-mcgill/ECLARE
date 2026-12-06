"""
ECLARE-style preprocessing of CLIP teachers and students, fitted on training nuclei and applied unchanged to any other nuclei:
  RNA:  normalize_total (1e4) + log1p, highly variable genes (Seurat flavor) of the training nuclei
  ATAC: TF-IDF (scale factor 1e4, IDF of the training nuclei) + normalize_total + log1p
  both: per-feature scaling without centering by the training standard deviation, clipped at 10 (sc.pp.scale(zero_center=False, max_value=10))
Used by clip_zs.py (teachers: fitted on source nuclei) and student_native.py (students: fitted on target training nuclei).
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from io_utils import normalize_log1p, seurat_hvg

import numpy as np
import scipy.sparse as sp


def dense_rows(X, idx, device):
    """rows idx of a CSR matrix as a dense float32 torch tensor on device, densified on the device (bit-identical to
    torch.from_numpy(X[idx].toarray()), about 4x faster for batches of 800 nuclei x 1e5 peaks)"""
    import torch
    s = sp.csr_matrix(X[idx], dtype=np.float32)
    t = torch.sparse_csr_tensor(torch.from_numpy(s.indptr).long(), torch.from_numpy(s.indices).long(), torch.from_numpy(s.data), size=s.shape)
    return t.to(device).to_dense()


def _std(X):
    X = sp.csr_matrix(X)
    mean = np.asarray(X.mean(axis=0)).ravel()
    sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
    sd = np.sqrt(np.maximum(sq - mean ** 2, 0) * X.shape[0] / max(X.shape[0] - 1, 1))
    sd[sd == 0] = 1
    return sd.astype(np.float32)


class EclarePrep:
    def fit(self, rna_counts, atac_counts, n_hvg=10000, n_top_peaks=None):
        self.hvg = seurat_hvg(normalize_log1p(rna_counts), n_hvg)
        colsum = np.asarray(sp.csr_matrix(atac_counts).sum(axis=0)).ravel()
        self.peak_keep = np.ones(len(colsum), dtype=bool)
        if n_top_peaks and n_top_peaks < len(colsum):  # most accessible peaks of the training nuclei
            self.peak_keep[:] = False
            self.peak_keep[np.argsort(-colsum)[:n_top_peaks]] = True
        self.idf = np.where(colsum > 0, atac_counts.shape[0] / np.maximum(colsum, 1), 0).astype(np.float32)
        self.rna_sd = _std(self._rna(rna_counts))
        self.atac_sd = _std(self._atac(atac_counts))
        return self

    def _rna(self, X):
        return normalize_log1p(X)[:, self.hvg]

    def _atac(self, X):
        X = sp.csr_matrix(X, dtype=np.float32)
        rowsum = np.asarray(X.sum(axis=1)).ravel(); rowsum[rowsum == 0] = 1
        X = (sp.diags(1e4 / rowsum) @ X @ sp.diags(self.idf)).tocsr()
        return normalize_log1p(X)[:, self.peak_keep]

    @staticmethod
    def _scaled(X, sd):
        X = (sp.csr_matrix(X) @ sp.diags(1 / sd)).tocsr()
        X.data = np.minimum(X.data, 10).astype(np.float32)
        return X

    def rna(self, counts):
        return self._scaled(self._rna(counts), self.rna_sd)

    def atac(self, counts):
        return self._scaled(self._atac(counts), self.atac_sd)

    def state(self):
        return {k: getattr(self, k) for k in ['hvg', 'peak_keep', 'idf', 'rna_sd', 'atac_sd']}

    @classmethod
    def from_state(cls, state):
        p = cls()
        for k, v in state.items():
            setattr(p, k, np.asarray(v))
        return p
