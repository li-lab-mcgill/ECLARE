"""Preprocessing of raw RNA and ATAC counts for ECLARE teachers and students.

:class:`EclarePrep` is fitted on the training nuclei of a model and then applied unchanged to any other nuclei:

* RNA: library-size normalisation to 10,000 counts and log1p; highly variable genes (Seurat flavour) of the training nuclei.
* ATAC: TF-IDF (scale factor 10,000, inverse document frequency of the training nuclei), library-size normalisation and log1p;
  optionally only the most accessible peaks of the training nuclei.
* Both: per-feature scaling without centring by the training standard deviation, clipped at 10.

These are the formulas used for every model of the revised manuscript (benchmark harness ``clip_prep.EclarePrep``).
"""
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp

__all__ = ['EclarePrep', 'normalize_log1p', 'seurat_hvg', 'align_features', 'dense_rows']


def normalize_log1p(X, target_sum=1e4):
    """Per-nucleus library-size normalisation to ``target_sum`` and log1p. Returns a CSR float32 matrix."""
    X = sp.csr_matrix(X, dtype=np.float32)
    lib = np.asarray(X.sum(axis=1)).ravel()
    lib[lib == 0] = 1
    X = sp.diags(target_sum / lib) @ X
    X.data = np.log1p(X.data)
    return X.tocsr()


def seurat_hvg(X_log, n_top=2000):
    """Highly variable genes (Seurat flavour: dispersion normalised within 20 mean bins) of log-normalised data.

    Returns a boolean mask over the columns of ``X_log``."""
    X_exp = X_log.copy()
    X_exp.data = np.expm1(X_exp.data)
    mean = np.asarray(X_exp.mean(axis=0)).ravel()
    mean_sq = np.asarray(X_exp.multiply(X_exp).mean(axis=0)).ravel()
    var = (mean_sq - mean ** 2) * X_exp.shape[0] / max(X_exp.shape[0] - 1, 1)
    mean[mean == 0] = 1e-12
    dispersion = np.log(np.maximum(var / mean, 1e-12))
    log_mean = np.log1p(mean)
    bins = pd.cut(log_mean, bins=20)
    disp = pd.Series(dispersion)
    grouped = disp.groupby(bins, observed=False)
    norm = (disp - grouped.transform('mean')) / grouped.transform('std').replace(0, 1).fillna(1)
    norm = norm.fillna(-np.inf).values
    mask = np.zeros(X_log.shape[1], dtype=bool)
    mask[np.argsort(-norm)[:n_top]] = True
    return mask


def _std(X):
    X = sp.csr_matrix(X)
    mean = np.asarray(X.mean(axis=0)).ravel()
    sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
    sd = np.sqrt(np.maximum(sq - mean ** 2, 0) * X.shape[0] / max(X.shape[0] - 1, 1))
    sd[sd == 0] = 1
    return sd.astype(np.float32)


class EclarePrep:
    """Preprocessing fitted on training nuclei (see the module docstring).

    Example::

        prep = EclarePrep().fit(rna.X, atac.X, n_hvg=10000, n_top_peaks=100000)
        X_rna, X_atac = prep.rna(rna.X), prep.atac(atac.X)

    The input matrices hold raw counts (nuclei x features, dense or sparse). After fitting, ``hvg`` and ``peak_keep`` are boolean
    masks over the input genes and peaks, ``n_genes`` / ``n_peaks`` the model input sizes.
    """

    def fit(self, rna_counts, atac_counts, n_hvg=10000, n_top_peaks=None):
        """Fit on raw counts of the training nuclei (RNA and ATAC may come from different nuclei)."""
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

    @property
    def n_genes(self):
        return int(self.hvg.sum())

    @property
    def n_peaks(self):
        return int(self.peak_keep.sum())

    def _rna(self, X):
        return normalize_log1p(X)[:, self.hvg]

    def _atac(self, X):
        X = sp.csr_matrix(X, dtype=np.float32)
        rowsum = np.asarray(X.sum(axis=1)).ravel()
        rowsum[rowsum == 0] = 1
        X = (sp.diags(1e4 / rowsum) @ X @ sp.diags(self.idf)).tocsr()
        return normalize_log1p(X)[:, self.peak_keep]

    @staticmethod
    def _scaled(X, sd):
        X = (sp.csr_matrix(X) @ sp.diags(1 / sd)).tocsr()
        X.data = np.minimum(X.data, 10).astype(np.float32)
        return X

    def rna(self, counts):
        """Model input of raw RNA counts (columns = the genes the preprocessing was fitted on)."""
        return self._scaled(self._rna(counts), self.rna_sd)

    def atac(self, counts):
        """Model input of raw ATAC counts (columns = the peaks the preprocessing was fitted on)."""
        return self._scaled(self._atac(counts), self.atac_sd)

    def state(self):
        """Fitted statistics as a dict of arrays (stored in model checkpoints)."""
        return {k: getattr(self, k) for k in ['hvg', 'peak_keep', 'idf', 'rna_sd', 'atac_sd']}

    @classmethod
    def from_state(cls, state):
        """Rebuild a fitted preprocessing from :meth:`state`."""
        p = cls()
        for k, v in state.items():
            setattr(p, k, np.asarray(v))
        return p


def align_features(X, var_names, features, fill_missing=True, what='features'):
    """Columns of ``X`` (raw counts, nuclei x ``var_names``) reordered to ``features``.

    Features absent from ``var_names`` are filled with zeros (with a warning giving their number) when ``fill_missing`` is True,
    otherwise a KeyError is raised. Returns a CSR float32 matrix with ``len(features)`` columns."""
    var_names = pd.Index(np.asarray(var_names).astype(str))
    features = pd.Index(np.asarray(features).astype(str))
    if var_names.equals(features):
        return sp.csr_matrix(X, dtype=np.float32)
    pos = var_names.get_indexer(features)
    missing = pos < 0
    if missing.any():
        if not fill_missing:
            raise KeyError(f'{int(missing.sum())} of {len(features)} {what} are absent from the data')
        warnings.warn(f'{int(missing.sum())} of {len(features)} {what} are absent from the data and set to 0')
    Xc = sp.csc_matrix(X, dtype=np.float32)
    if not missing.any():
        return Xc[:, pos].tocsr()
    present = np.flatnonzero(~missing)
    sub = Xc[:, pos[present]].tocsr()
    out = sp.hstack([sub, sp.csr_matrix((X.shape[0], int(missing.sum())), dtype=np.float32)]).tocsr()
    order = np.argsort(np.concatenate([present, np.flatnonzero(missing)]), kind='stable')
    return out[:, order].tocsr()


def dense_rows(X, idx, device):
    """Rows ``idx`` of a sparse matrix as a dense float32 torch tensor, densified on ``device`` (bit-identical to
    ``torch.from_numpy(X[idx].toarray())`` and faster for large batches)."""
    import torch
    s = sp.csr_matrix(X[idx], dtype=np.float32)
    t = torch.sparse_csr_tensor(torch.from_numpy(s.indptr).long(), torch.from_numpy(s.indices).long(), torch.from_numpy(s.data),
                                size=s.shape)
    return t.to(device).to_dense()
