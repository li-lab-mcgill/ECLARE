# Installation

```bash
pip install "eclare-sc[metrics,tutorials] @ git+https://github.com/li-lab-mcgill/ECLARE"
# or with uv
uv pip install "eclare-sc[metrics,tutorials] @ git+https://github.com/li-lab-mcgill/ECLARE"
```

The package is imported as `eclare`. Requirements: Python ≥ 3.9, PyTorch ≥ 2.0 (install the build matching your CUDA first if
needed). Extras: `metrics`, `package` (original MLflow-based training scripts), `analysis` (manuscript analyses), `tutorials`,
`docs`, `dev`.

The exact environment used for the manuscript (Python 3.9.6, PyTorch 2.0.1, CUDA 11.7) and the baseline environments are in the
repository's `envs/` folder.

## Paths

Scripts of the repository read data and output folders from `ECLARE_DATAPATH` / `ECLARE_OUTPATH` (or `DATAPATH` / `OUTPATH`), or
from `~/.config/eclare/config.yaml`:

```yaml
datapath: /path/to/datasets
outpath: /path/to/outputs
```

The library functions (`eclare.train_teacher`, `eclare.train_student`, ...) need neither.
