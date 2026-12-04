import numpy as np
import pytest

from eclare.training import EclareModel, load_model, train_student, RECOMMENDED_STUDENT
from eclare.metrics import foscttm_score, modality_mixing, label_transfer_accuracy

STUDENT_KW = dict(num_units=16, epochs=2, batch_size=100, n_hvg=80, n_top_peaks=150, device='cpu', verbose=False)


def _unpaired(target):
    rna, atac = target
    rng = np.random.default_rng(5)
    return rna[rng.permutation(rna.n_obs)].copy(), atac[rng.permutation(atac.n_obs)[:650]].copy()


def test_teacher(teachers, datasets):
    t = teachers['src1']
    assert t.kind == 'teacher' and len(t.info['loss']) == 3
    z = t.embed_rna(datasets['src1'][0])
    assert z.shape == (600, 16) and np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-4)


@pytest.mark.parametrize('kw', [{}, dict(RECOMMENDED_STUDENT, teacher_weights={'src1': 0.7, 'src2': 0.3}),
                                dict(ot_ensemble='softmax', kd_ensemble='fused', teacher_weights='uniform'),
                                dict(ot_ensemble='fixed', ot_teacher='src2', mmd_weight=1.0, mmd_clean=True),
                                dict(batch_key='batch', batch_mmd=1.0, batch_adv=0.1, val_every=1)])
def test_student_variants(teachers, datasets, kw):
    rna, atac = _unpaired(datasets['target'])
    st = train_student(rna, atac, teachers, seed=0, **STUDENT_KW, **kw)
    assert st.kind == 'student' and st.info['method'] == 'ECLARE' and len(st.info['training_log']) == 2
    zr, za = st.embed_rna(rna), st.embed_atac(atac)
    assert zr.shape == (rna.n_obs, 16) and za.shape == (atac.n_obs, 16)
    assert np.isfinite(zr).all() and np.isfinite(za).all()


def test_student_deterministic_and_roundtrip(teachers, datasets, tmp_path):
    rna, atac = _unpaired(datasets['target'])
    a = train_student(rna, atac, teachers, seed=3, **STUDENT_KW)
    b = train_student(rna, atac, teachers, seed=3, **STUDENT_KW)
    assert np.array_equal(a.embed_rna(rna), b.embed_rna(rna)) and np.array_equal(a.embed_atac(atac), b.embed_atac(atac))
    a.save(tmp_path / 'student.pt')
    c = load_model(tmp_path / 'student.pt')
    assert isinstance(c, EclareModel) and c.kind == 'student' and c.info['settings']['seed'] == 3
    assert np.allclose(a.embed_rna(rna), c.embed_rna(rna), atol=1e-6)
    teachers['src1'].save(tmp_path / 'teacher.pt')
    t = load_model(tmp_path / 'teacher.pt')
    assert t.kind == 'teacher' and np.allclose(t.embed_atac(datasets['src1'][1]), teachers['src1'].embed_atac(datasets['src1'][1]), atol=1e-6)


def test_kdclip_single_teacher(teachers, datasets):
    rna, atac = _unpaired(datasets['target'])
    st = train_student(rna, atac, teachers['src1'], seed=0, **STUDENT_KW)
    assert st.info['method'] == 'KD-CLIP'


def test_dropout_embedding_is_seeded(teachers, datasets):
    rna = datasets['src1'][0]
    t = teachers['src1']
    a, b = t.embed_rna(rna, dropout=True, seed=1), t.embed_rna(rna, dropout=True, seed=1)
    assert np.array_equal(a, b) and not np.array_equal(a, t.embed_rna(rna))


def test_metrics():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(300, 8))
    assert foscttm_score(z, z) == 1.0
    assert 0.4 < foscttm_score(z, rng.normal(size=(300, 8))) < 0.6
    assert modality_mixing(z, z + 1e-3 * rng.normal(size=z.shape), k=1) > 0.95
    labels = rng.integers(0, 3, 300)
    centers = rng.normal(size=(3, 8)) * 5
    zr, za = centers[labels] + rng.normal(size=(300, 8)), centers[labels] + rng.normal(size=(300, 8))
    assert label_transfer_accuracy(zr, labels, za, labels) > 0.9


def test_missing_teacher_features_warn(teachers, datasets):
    rna, atac = _unpaired(datasets['target'])
    rna = rna[:, rna.var_names[5:]].copy()  # drop genes G0-G4 that teacher src1 uses
    with pytest.warns(UserWarning, match='absent from the data'):
        st = train_student(rna, atac, teachers['src1'], seed=0, **STUDENT_KW)
    assert st.embed_rna(rna).shape == (rna.n_obs, 16)
