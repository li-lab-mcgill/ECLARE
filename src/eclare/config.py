"""Folder locations used by the dataset setups, the original package training route and the analysis scripts.

The core library (:mod:`eclare.preprocessing`, :mod:`eclare.models`, :mod:`eclare.training`) needs none of them: it works on
AnnData objects and file paths you pass explicitly.

Each location is resolved, in order, from

1. the environment variable ``ECLARE_DATAPATH`` / ``ECLARE_OUTPATH`` / ``ECLARE_ROOT``;
2. the legacy variable ``DATAPATH`` / ``OUTPATH`` / ``ECLARE_ROOT`` (used throughout the manuscript scripts);
3. a configuration file: the path in ``ECLARE_CONFIG``, else ``~/.config/eclare/config.yaml``, with lines ``datapath: /path``,
   ``outpath: /path`` and ``eclare_root: /path``;
4. for ``eclare_root`` only: the repository that contains this installed source tree, if any.

``datapath`` holds the input datasets, ``outpath`` receives run outputs, and ``eclare_root`` is the repository root (MLflow store
``mlruns/`` of the original training scripts).
"""
import os

_ENV = {
    'datapath': ('ECLARE_DATAPATH', 'DATAPATH'),
    'outpath': ('ECLARE_OUTPATH', 'OUTPATH'),
    'eclare_root': ('ECLARE_ROOT', 'ECLARE_ROOT'),
}


def config_file():
    """Path of the configuration file that is read (it may not exist)."""
    return os.environ.get('ECLARE_CONFIG') or os.path.expanduser(os.path.join('~', '.config', 'eclare', 'config.yaml'))


def _read_file(key):
    path = config_file()
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        for line in f:
            line = line.split('#', 1)[0].strip()
            if ':' in line:
                k, v = line.split(':', 1)
                if k.strip() == key and v.strip():
                    return os.path.expanduser(v.strip().strip('"').strip("'"))
    return None


def _repo_root():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))  # <root>/src/eclare/config.py
    return root if os.path.isdir(os.path.join(root, 'scripts')) else None


def get_path(key, required=True):
    """Resolve one location ('datapath', 'outpath' or 'eclare_root'); raise a RuntimeError naming the variables to set when it is
    required and cannot be found."""
    if key not in _ENV:
        raise KeyError(f'unknown location {key!r}; expected one of {list(_ENV)}')
    new, legacy = _ENV[key]
    value = os.environ.get(new) or os.environ.get(legacy) or _read_file(key)
    if value is None and key == 'eclare_root':
        value = _repo_root()
    if value is None and required:
        raise RuntimeError(f'ECLARE needs the {key} location: set the environment variable {new} (or {legacy}), or add '
                           f'"{key}: /path" to {config_file()}')
    return value


def datapath():
    """Folder of the input datasets (``ECLARE_DATAPATH`` / ``DATAPATH``)."""
    return get_path('datapath')


def outpath():
    """Folder of run outputs (``ECLARE_OUTPATH`` / ``OUTPATH``)."""
    return get_path('outpath')


def eclare_root():
    """Repository root (``ECLARE_ROOT``)."""
    return get_path('eclare_root')


def set_paths(datapath=None, outpath=None, eclare_root=None):
    """Set locations for this process and its subprocesses (both the new and the legacy variable names)."""
    for key, value in (('datapath', datapath), ('outpath', outpath), ('eclare_root', eclare_root)):
        if value is not None:
            for name in set(_ENV[key]):
                os.environ[name] = str(value)
