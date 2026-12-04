import numpy as np
import scipy.sparse as sp
import pytest

from eclare.preprocessing import EclarePrep, align_features, normalize_log1p


def test_prep_shapes_and_state(datasets):
    rna, atac = datasets['src1']
    prep = EclarePrep().fit(rna.X, atac.X, n_hvg=50, n_top_peaks=150)
    assert prep.n_genes == 50 and prep.n_peaks == 150
    Xr, Xa = prep.rna(rna.X), prep.atac(atac.X)
    assert Xr.shape == (rna.n_obs, 50) and Xa.shape == (atac.n_obs, 150)
    assert Xr.max() <= 10 and Xa.max() <= 10 and Xr.min() >= 0
    prep2 = EclarePrep.from_state(prep.state())
    assert (prep2.rna(rna.X) != Xr).nnz == 0 and (prep2.atac(atac.X) != Xa).nnz == 0


def test_normalize_log1p_library_size():
    X = sp.csr_matrix(np.array([[1, 3, 0], [0, 0, 0]], dtype=np.float32))
    Y = normalize_log1p(X).toarray()
    assert np.allclose(np.expm1(Y[0]).sum(), 1e4) and np.all(Y[1] == 0)


def test_align_features_order_and_missing():
    X = sp.csr_matrix(np.arange(12, dtype=np.float32).reshape(3, 4))
    names = ['a', 'b', 'c', 'd']
    out = align_features(X, names, ['c', 'a']).toarray()
    assert np.array_equal(out, X.toarray()[:, [2, 0]])
    with pytest.warns(UserWarning):
        out = align_features(X, names, ['d', 'zz', 'b']).toarray()
    assert np.array_equal(out[:, 0], X.toarray()[:, 3]) and np.all(out[:, 1] == 0) and np.array_equal(out[:, 2], X.toarray()[:, 1])
    with pytest.raises(KeyError):
        align_features(X, names, ['zz'], fill_missing=False)


def test_harmonize_peaks():
    import anndata as ad, pandas as pd
    from eclare.preprocessing import harmonize_peaks
    q = ['chr1:100-200', 'chr1:150-260', 'chr1:1000-1100', 'chr2:50-80', 'chr3:10-20']
    ref = ['chr1:120-180', 'chr1:190-300', 'chr2:0-100', 'chr1:5000-5100']
    X = sp.csr_matrix(np.array([[1, 2, 4, 8, 16], [0, 1, 0, 0, 1]], dtype=np.float32))
    a = ad.AnnData(X, var=pd.DataFrame(index=q))
    h = harmonize_peaks(a, ref)
    # chr1:100-200 overlaps ref0 by 60 and ref1 by 10 -> ref0; chr1:150-260 overlaps ref0 by 30, ref1 by 70 -> ref1; chr2 -> ref2
    assert list(h.var_names) == ref
    assert np.array_equal(h.X.toarray(), np.array([[1, 2, 8, 0], [0, 1, 0, 0]], dtype=np.float32))
    assert h.uns['harmonize_peaks']['n_peaks_mapped'] == 3
