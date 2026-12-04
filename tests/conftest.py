import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

N_TYPES = 3


def _paired(n, n_genes, n_peaks, seed, gene_offset=0, peak_offset=0):
    """Synthetic paired multiome counts: cell types with distinct gene / peak programmes, Poisson noise."""
    import anndata as ad
    rng = np.random.default_rng(seed)
    types = rng.integers(0, N_TYPES, n)
    g_rate = rng.gamma(0.5, 1.0, (N_TYPES, n_genes)) * 2
    p_rate = rng.gamma(0.3, 1.0, (N_TYPES, n_peaks)) * 0.5
    lib = rng.uniform(0.5, 1.5, n)[:, None]
    rna = sp.csr_matrix(rng.poisson(g_rate[types] * lib).astype(np.float32))
    atac = sp.csr_matrix(rng.poisson(p_rate[types] * lib).astype(np.float32))
    obs = pd.DataFrame({'cell_type': pd.Categorical([f't{t}' for t in types]), 'batch': rng.choice(['b0', 'b1'], n)},
                       index=[f'cell{i}' for i in range(n)])
    genes = [f'G{i + gene_offset}' for i in range(n_genes)]
    peaks = [f'chr1:{(i + peak_offset) * 1000}-{(i + peak_offset) * 1000 + 500}' for i in range(n_peaks)]
    return ad.AnnData(rna, obs=obs.copy(), var=pd.DataFrame(index=genes)), ad.AnnData(atac, obs=obs.copy(), var=pd.DataFrame(index=peaks))


@pytest.fixture(scope='session')
def datasets():
    """Two paired source datasets and one target (whose RNA and ATAC are then treated as unpaired)."""
    return {'src1': _paired(600, 120, 200, 1), 'src2': _paired(600, 120, 200, 2, gene_offset=10, peak_offset=20),
            'target': _paired(700, 130, 220, 3)}


@pytest.fixture(scope='session')
def teachers(datasets):
    from eclare.training import train_teacher
    kw = dict(n_hvg=80, num_units=16, epochs=3, batch_size=100, device='cpu', verbose=False)
    return {s: train_teacher(*datasets[s], seed=0, **kw) for s in ['src1', 'src2']}
