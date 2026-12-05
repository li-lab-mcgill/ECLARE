# Changelog

## 1.1.0 (revision release)

### Library
- Distributed as `eclare-sc` (import name `eclare`) with `pyproject.toml`; core dependencies reduced to torch, numpy, scipy, pandas,
  anndata, h5py, scikit-learn, POT and tqdm; optional extras `metrics`, `package`, `analysis`, `tutorials`, `docs`, `dev`.
- New training API on AnnData objects (`eclare.train_teacher`, `eclare.train_student`, `eclare.load_model`, `EclareModel`),
  built from the benchmark harness used for the revised manuscript; it reproduces the manuscript's harness students bit for bit
  and reads their checkpoints. Revision options: MMD overlap term, consensus (fused) optimal-transport targets, fixed teacher
  weights (e.g. leave-one-source-out), fused KD, batch MMD and adversary. `eclare.RECOMMENDED_STUDENT` holds the revised settings.
- `eclare.preprocessing` (`EclarePrep`, `harmonize_peaks`, `align_features`), `eclare.metrics` (1-FOSCTTM, modality mixing,
  label transfer), `eclare.config` (path resolution).
- Heavy dependencies (MLflow, Optuna, scglue, pybedtools, POT backends, celltypist, coral-pytorch) are imported on first use;
  importing the package needs no path variables.

### Corrected defaults (legacy behaviour available)
- sc-compReg peak–gene correlation: Spearman (legacy `argsort`, a Pearson correlation of sorting permutations).
- Sex matching in the GRN / DESeq2 helpers: exact (legacy `substring`, where 'male' also matched 'female').
- `get_pseudo_replicates_counts` matches genes by name (legacy `legacy_positional_var=True`).
- The excitatory-neuron-lineage filter of the PFC_Zhu / PFC_V1_Wang setups is opt-in (`--en_lineage_only`).
- `run_ECLARE` validates in eval mode and returns an eval-mode student (`--legacy_train_mode_validation`).

### Repository
- Code of the revised manuscript: benchmark harness (`scripts/benchmark_zeroshot/`), downstream analyses (`scripts/downstream/`),
  figure-by-figure reproduction (`reproducibility/`), environments (`envs/`), tutorials (`tutorials/`), tests (`tests/`).
- Third-party baselines are fetched from upstream at pinned commits with small patches instead of being copied into the repository.
- Exploratory and superseded scripts were removed from `main`; they remain in the history (tag `revision-workbench-2026-12-04`).
- Licence: BSD-3-Clause.

## 1.0 (published preprint version)
- Tags `v1.0-main`, `v1.0-fig2-benchmark`, `v1.0-fig2-og`, `v1.0-fig4-dev`.
