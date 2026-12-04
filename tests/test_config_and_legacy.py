import numpy as np
import pandas as pd
import pytest
import scipy.stats


def test_config_resolution(monkeypatch, tmp_path):
    from eclare import config
    for v in ['ECLARE_DATAPATH', 'DATAPATH', 'ECLARE_OUTPATH', 'OUTPATH']:
        monkeypatch.delenv(v, raising=False)
    cfg = tmp_path / 'config.yaml'
    cfg.write_text('datapath: /from/file  # comment\noutpath: "/out/file"\n')
    monkeypatch.setenv('ECLARE_CONFIG', str(cfg))
    assert config.datapath() == '/from/file' and config.outpath() == '/out/file'
    monkeypatch.setenv('DATAPATH', '/legacy')
    assert config.datapath() == '/legacy'
    monkeypatch.setenv('ECLARE_DATAPATH', '/new')
    assert config.datapath() == '/new'
    monkeypatch.setenv('ECLARE_CONFIG', str(tmp_path / 'absent.yaml'))
    monkeypatch.delenv('OUTPATH', raising=False)
    with pytest.raises(RuntimeError, match='ECLARE_OUTPATH'):
        config.outpath()


def test_peak_gene_correlation_spearman_default():
    pytest.importorskip('h5py')
    import torch
    from eclare.data_utils import peak_tg_correlation
    rng = np.random.default_rng(0)
    peaks = torch.from_numpy(rng.poisson(2, (40, 5)).astype(np.float32))
    tg = torch.from_numpy(rng.normal(size=40).astype(np.float32))
    r = peak_tg_correlation(peaks, tg)[0]
    expected = [scipy.stats.spearmanr(peaks[:, j].numpy(), tg.numpy())[0] for j in range(5)]
    assert np.allclose(r, expected, atol=1e-6)
    legacy = peak_tg_correlation(peaks, tg, method='argsort')[0]
    assert not np.allclose(legacy, expected)


def test_match_sex():
    pytest.importorskip('SEACells')
    from eclare.post_hoc_utils import _match_sex
    labels = pd.Series(['Male', 'female', 'male', 'Female'])
    assert _match_sex(labels, 'male').tolist() == [True, False, True, False]
    assert _match_sex(labels, 'male', 'substring').tolist() == [True, True, True, True]
