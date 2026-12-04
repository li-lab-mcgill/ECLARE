"""ECLARE: multi-teacher contrastive learning via ensemble distillation for diagonal integration of single-cell multi-omic data.

Main entry points (imported on first use):

* :func:`eclare.train_teacher`: CLIP teacher on a paired multiome dataset.
* :func:`eclare.train_student`: KD-CLIP / ECLARE student on unpaired RNA and ATAC nuclei of a new dataset.
* :func:`eclare.load_model`, :class:`eclare.EclareModel`: trained models (embed raw counts, save / load).
* :class:`eclare.EclarePrep`: preprocessing fitted on training nuclei.
* :mod:`eclare.metrics`: 1-FOSCTTM and modality mixing of embeddings.

Submodules of the original package (dataset setups, MLflow-based training, analyses) are documented in the repository README.
"""
import os
import warnings

__version__ = "1.1.0"

_LAZY = {
    'EclareModel': 'eclare.training', 'train_teacher': 'eclare.training', 'train_student': 'eclare.training',
    'load_model': 'eclare.training', 'embed': 'eclare.training', 'RECOMMENDED_STUDENT': 'eclare.training',
    'EclarePrep': 'eclare.preprocessing', 'align_features': 'eclare.preprocessing', 'harmonize_peaks': 'eclare.preprocessing',
    'CLIP': 'eclare.models',
}

__all__ = sorted(list(_LAZY) + ['config', 'metrics', 'set_env_variables', '__version__'])


def __getattr__(name):
    if name in _LAZY:
        import importlib
        return getattr(importlib.import_module(_LAZY[name]), name)
    if name in ('config', 'metrics', 'preprocessing', 'training', 'models'):
        import importlib
        return importlib.import_module(f'eclare.{name}')
    raise AttributeError(f"module 'eclare' has no attribute {name!r}")


def set_env_variables(config_path='config'):
    """Legacy helper of the original scripts: make sure ECLARE_ROOT, OUTPATH and DATAPATH are set.

    Uses :mod:`eclare.config` (environment variables or ~/.config/eclare/config.yaml). If they are still missing and a legacy
    ``<config_path>/config.yaml`` with host-specific blocks exists, falls back to ``config/export_env_variables``."""
    from eclare import config
    found = {k: config.get_path(k, required=False) for k in ('eclare_root', 'outpath', 'datapath')}
    if all(found.values()):
        config.set_paths(**found)
        return found
    legacy = os.path.join(config_path, 'config.yaml')
    if os.path.exists(legacy):
        import sys
        sys.path.insert(0, config_path)
        from export_env_variables import export_env_variables
        export_env_variables(config_path)
        return {k: config.get_path(k, required=False) for k in found}
    missing = [k for k, v in found.items() if not v]
    raise RuntimeError(f'ECLARE paths not set: {missing}. Set ECLARE_DATAPATH / ECLARE_OUTPATH (or DATAPATH / OUTPATH) or write '
                       f'{config.config_file()}')


## silence two known third-party warnings without importing their packages
warnings.filterwarnings("ignore", message=".*'nopython' keyword argument was not supplied to the 'numba.jit' decorator.*")
warnings.filterwarnings("ignore", category=UserWarning, message=".*Choices for a categorical distribution should be a tuple.*")
