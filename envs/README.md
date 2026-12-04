# Environments

## Using ECLARE as a library

Any recent Python (3.9–3.12) with PyTorch works. From GitHub:

```bash
pip install "eclare-sc[metrics,tutorials] @ git+https://github.com/li-lab-mcgill/ECLARE"
# or, with uv
uv pip install "eclare-sc[metrics,tutorials] @ git+https://github.com/li-lab-mcgill/ECLARE"
```

From a clone (editable): `pip install -e ".[metrics,tutorials,dev]"`. Install PyTorch for your CUDA version first if the default
wheel does not match it (https://pytorch.org/get-started/locally/). Extras:

| extra | for |
|---|---|
| (none) | `eclare.train_teacher`, `eclare.train_student`, `eclare.load_model`, embedding, `eclare.metrics` |
| `metrics` | the full metric set of `eclare.eval_utils` (scanpy, Leiden, scib-metrics, jax) |
| `package` | the original training scripts (`scripts/clip_scripts`, `scripts/eclare_scripts`; MLflow, Optuna, muon, pybedtools) |
| `analysis` | the manuscript's downstream analyses (`scripts/downstream`; SEACells, gseapy, pydeseq2, ...) |
| `tutorials`, `docs`, `dev` | notebooks, documentation site, tests |

## Reproducing the manuscript: `manuscript/`

The results of the revised manuscript were produced on Linux x86-64 with NVIDIA RTX 2080 Ti GPUs (CUDA 11.7 wheels) in the conda
environment `eclare_env` (Python 3.9.6, PyTorch 2.0.1). Its exact specification is exported in three forms:

* `eclare_env.yml`: `conda env export --no-builds` (versions of every conda and pip package).
* `eclare_env.conda-explicit.txt`: exact conda builds (`conda list --explicit`), for `conda create --file`.
* `eclare_env.pip-only.txt`: packages installed with pip on top of the conda ones.

```bash
# exact builds
conda create -n eclare_env --file envs/manuscript/eclare_env.conda-explicit.txt
conda activate eclare_env
pip install -r envs/manuscript/eclare_env.pip-only.txt
pip install -e . --no-deps
# or, version-pinned
conda env create -f envs/manuscript/eclare_env.yml && conda activate eclare_env && pip install -e . --no-deps
```

The benchmark harness re-runs the student of the stored Fig. 2 results bit for bit in this environment on the same GPU model
(see `reproducibility/README.md`). Other GPUs or library versions give numerically close but not identical models.

## Baseline methods: `baselines/`

Exports (`conda env export --no-builds`) of the environments in which the baselines of Fig. 2 and Fig. 4 were run: GLUE
(`glue_env`), scJoint (`scjoint_env`), scDART (`scdart_env`), MOJITOO (`mojitoo_env`), Cobolt (`cobolt_env`), scButterfly
(`scbutterfly_env`), scCross (`sccross_env`), Seurat v5 bridge integration (`seurat5_env`), multiVI (`scvi_env`), rGREAT
(`rgreat_env`) and SCENIC+ (`scenicplus`). `scripts/benchmark_zeroshot/setup_envs.sh` rebuilds the scButterfly, scCross and Cobolt
environments from scratch. scJoint, scDART and MOJITOO are installed from source with
`scripts/benchmark_zeroshot/third_party/install_third_party.sh` (pinned upstream commits plus small patches).
