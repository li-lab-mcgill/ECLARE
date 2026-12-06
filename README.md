# ECLARE: multi-teacher contrastive learning via ensemble distillation for diagonal integration of single-cell multi-omic data

**E**nsemble knowledge distillation for **C**ontrastive **L**earning of **A**TAC and **R**NA **E**mbeddings (ECLARE) integrates
single-nucleus RNA-seq and ATAC-seq measured in *different* nuclei. Contrastive teacher models are trained on paired multiome
datasets, where both modalities come from the same nuclei; a student model then learns, from the teachers' cross-modal
similarities, to embed the RNA and ATAC nuclei of an unpaired dataset in one space. It combines soft distillation of the
teachers' similarity distributions with an optimal-transport alignment computed on the teachers' consensus.

<p align="center"><img src="docs/images/eclare_overview.png" alt="ECLARE overview" width="900"/></p>

Preprint: Mann-Krzisnik D., Chawla A., Turecki G., Nagy C., Li Y. *bioRxiv* (2025), https://doi.org/10.1101/2025.01.24.634799

## Installation

```bash
pip install "eclare-sc @ git+https://github.com/li-lab-mcgill/ECLARE"          # core: train, embed, save / load
pip install "eclare-sc[metrics,tutorials] @ git+https://github.com/li-lab-mcgill/ECLARE"
# uv users: uv pip install "eclare-sc[...] @ git+https://github.com/li-lab-mcgill/ECLARE"
```

The package is imported as `eclare`. It needs Python ≥ 3.9 and PyTorch ≥ 2.0 (install the PyTorch build that matches your CUDA
first if needed). Optional extras: `metrics` (full metric set), `package` (original MLflow-based training scripts), `analysis`
(the manuscript's downstream analyses), `tutorials`, `docs`, `dev`. The exact environment of the manuscript is in
[`envs/`](envs/README.md).

## Quick start

```python
import anndata as ad
import eclare

# unpaired target: RNA and ATAC nuclei need not correspond (raw counts)
target_rna, target_atac = ad.read_h5ad("target_rna.h5ad"), ad.read_h5ad("target_atac.h5ad")

# paired multiome datasets (raw counts; RNA and ATAC rows are the same nuclei) -> one teacher each
teachers = {}
for name in ["DLPFC_Anderson", "DLPFC_Ma"]:
    rna, atac = ad.read_h5ad(f"{name}_rna.h5ad"), ad.read_h5ad(f"{name}_atac.h5ad")
    atac = eclare.harmonize_peaks(atac, target_atac.var_names)    # express peaks on the target's peak set
    teachers[name] = eclare.train_teacher(rna, atac)

student = eclare.train_student(target_rna, target_atac, teachers, **eclare.RECOMMENDED_STUDENT)
z_rna, z_atac = student.embed_rna(target_rna), student.embed_atac(target_atac)   # joint embedding
student.save("student.pt")                                                          # eclare.load_model("student.pt")
```

With one teacher the student is KD-CLIP; with several, ECLARE. `eclare.RECOMMENDED_STUDENT` holds the settings of the revised
manuscript (no dropout, an MMD term between the RNA and ATAC embeddings, optimal-transport targets from the teachers' consensus).
`eclare.metrics` provides 1-FOSCTTM, modality mixing and label-transfer accuracy.

## Tutorials

Executed notebooks in [`tutorials/`](tutorials/README.md), on a small raw-count dataset of three public paired datasets of human
prefrontal cortex:

1. [Quickstart](tutorials/01_quickstart.ipynb): feature harmonisation, teachers, an ECLARE student, evaluation, visualisation.
2. [Student options](tutorials/02_student_options.ipynb): KD-CLIP vs ECLARE, teacher weighting, the MMD term, batch effects,
   applying ECLARE to your own data.
3. [Downstream analyses](tutorials/03_downstream.ipynb): cross-modal pairing, label transfer, enhancer–gene links.

## Reproducing the manuscript

[`reproducibility/`](reproducibility/README.md) maps every figure panel, supplementary figure and table of the revised manuscript
to the script and command that produce it, and regenerates them from the deposited intermediate files
(`python reproducibility/run_tier1.py --all`; all 47 steps verified against the stored results). The models can be retrained with the
documented drivers: in the manuscript environment, retraining one model per figure family gave the stored models exactly, and the
library function `eclare.train_student` reproduces a stored Fig. 2 student bit for bit.

## Repository layout

| Path | Content |
|---|---|
| `src/eclare/` | the library: `training` (teachers, students, embedding, checkpoints), `preprocessing`, `models`, `losses_and_distances_utils`, `metrics`, `eval_utils`, `config`; original package modules (`run_utils`, `setup_utils`, `data_utils`, `post_hoc_utils`) |
| `tutorials/` | notebooks (sources in `tutorials/src/`) |
| `reproducibility/` | figure-by-figure reproduction of the manuscript (Tier 1 steps, Tier 2 retraining, deposit manifest) |
| `scripts/benchmark_zeroshot/` | benchmark harness: zero-shot and model-native benchmarks, baselines, KD-CLIP / ECLARE students (`students/`), batch-effect benchmark (`batch/`) |
| `scripts/downstream/` | analyses and figures of the MDD GRN (Fig. 3), developmental (Fig. 4) and developmental-MDD (Fig. 5) studies |
| `scripts/clip_scripts/`, `scripts/eclare_scripts/`, `scripts/kd_clip_scripts/`, `scripts/ordinal_scripts/` | original package training drivers (MLflow) |
| `scripts/processing_scripts/` | preprocessing of the public datasets |
| `envs/` | manuscript and baseline environments |
| `tests/` | unit tests (`pytest`) |

Paths used by the scripts are read from `ECLARE_DATAPATH` / `ECLARE_OUTPATH` (or `DATAPATH` / `OUTPATH`), or from
`~/.config/eclare/config.yaml` (see `src/eclare/config.py`).

## Citation

If you use ECLARE, please cite the article (see [`CITATION.cff`](CITATION.cff)).

## License

BSD 3-Clause (see [`LICENSE`](LICENSE)). Third-party baselines fetched by `scripts/benchmark_zeroshot/third_party/` keep their own
licences.

## Contact

Yue Li (yueli@cs.mcgill.ca), Dylan Mann-Krzisnik.
