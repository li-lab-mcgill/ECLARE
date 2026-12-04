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
