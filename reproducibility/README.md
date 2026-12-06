# Reproducing the revised ECLARE manuscript

Two levels:

* **Tier 1 — figures, tables and quoted numbers from deposited intermediate files.** `run_tier1.py` runs the 47 steps of
  [`tier1/steps.tsv`](tier1/steps.tsv). Each step is one command of the analysis scripts, with the arguments that produced the
  final display item. From the bundle, all steps run in about one hour on a workstation (CPU, 8 threads).
* **Tier 2 — retraining and upstream analyses.** [`tier2.md`](tier2.md) lists the commands that produced the intermediate files,
  from the public datasets onwards (benchmarks, teachers, students, GRN runs, developmental models).

## Tier 1

1. Install the manuscript environment ([`envs/manuscript/`](../envs/README.md)) and this repository (`pip install -e . --no-deps`).
   The GREAT step also needs the `rgreat_env` R environment (`envs/baselines/rgreat_env.yml`).
2. Obtain the reproducibility bundle (31 GiB) and unpack it. Its deposit on Zenodo is forthcoming; until then, the bundle is
   available from the lead contact of the article upon request. Its `outputs/` folder has the layout of the original output folder and `data/` holds the processed
   public data files that some steps read (gene-set files, GENCODE annotation, MDD and Cortex_Velmeshev matrices); `MANIFEST.tsv`
   lists every file with its size, SHA-256 checksum and role (with the first step that reads it).
3. Run

   ```bash
   export OUTPATH=/path/to/bundle/outputs DATAPATH=/path/to/bundle/data
   export RSCRIPT=/path/to/rgreat_env/bin/Rscript          # only for step si_great_r
   python reproducibility/run_tier1.py --list               # steps and the items they produce
   python reproducibility/run_tier1.py --all                # or --group fig2 / fig3 / fig4 / fig5 / si / tab, or --steps ...
   ```

   Outputs are written next to the files they reproduce, under `$OUTPATH`; logs go to `$OUTPATH/tier1_logs/`.

### Verification

Two checks, both in a copy-on-write sandbox (the original files could not be modified), comparing every file a step wrote with the
original: tables numerically (relative tolerance 1e-9), figures by rasterising them (mean absolute pixel difference ≤ 0.5 on a
0–255 scale) and by their text.

1. **Per step, against the original output folder** (table below; the input files each step reads were traced with `strace` to
   define the bundle).
2. **End to end, from the bundle alone, with the release code** (original output, data and archive folders hidden inside the
   sandbox, so nothing outside the bundle could be read): all 47 steps ran in order without error (52 min) and wrote 246
   files that exist in the original output folder: 163 byte-identical, 5 equal, 78 within tolerance. The remaining 4 differ only by
   the absolute run-folder paths recorded in the two benchmark runtime tables and by the wording of two benchmark summary files
   (internal notes removed from the code).

| Step | Items | Files compared | Result | Time (s) |
|---|---|---|---|---|
| `fig2_summary_zeroshot` | Fig. 2A, S1 (inputs) | 3 (equal 1, identical 2) | reproduced | 80 |
| `fig2_summary_native` | Fig. 2B, 2C, S2 (inputs) | 3 (equal 1, identical 2) | reproduced (after restricting the runtime summary to the benchmark targets) | 48 |
| `fig2a` | Fig. 2A, S1 | 4 (close 2, identical 2) | reproduced | 35 |
| `fig2bc` | Fig. 2B, 2C, S2 | 10 (close 5, identical 5) | reproduced | 46 |
| `si_variants_lambda` | S3, S5 | 19 (close 9, identical 10) | reproduced | 124 |
| `si_teachers` | S4, Table S4 (A values) | 3 (close 2, identical 1) | reproduced | 34 |
| `si_celltype_withheld` | S6 | 3 (close 1, identical 2) | reproduced | 25 |
| `si_bad_teacher` | S7 | 7 (close 3, identical 4) | reproduced | 21 |
| `si_batch` | S8, S9 | 11 (close 3, identical 8) | reproduced | 33 |
| `tab_variant_selection` | Table S7 | 6 (identical 6) | reproduced | 10 |
| `tab_variability_spread` | Table S4 (B) | 5 (close 2, identical 3) | reproduced | 33 |
| `tab_labelfree_selection` | Table S6 | 4 (identical 4) | reproduced | 4 |
| `tab_variability_loso` | Table S4 (A) | 1 (new 1) | reproduced (new text output (values printed before); matches Table S4 (A)) | 22 |
| `num_seed_wins` | quoted number: ECLARE from seeds of one source vs KD-CLIP | 1 (new 1) | reproduced (new text output; matches the quoted number) | 11 |
| `fig3a_umap` | Fig. 3A (coordinates) | 1 (equal 1) | reproduced | 57 |
| `fig3a` | Fig. 3A | 2 (close 1, identical 1) | reproduced | 31 |
| `fig3_runs_eval` | Fig. 3B-3D (run-level evidence, consensus) | 3 (identical 3) | reproduced | 901 |
| `fig3_runs_summary` | Fig. 3B-3D (numbers) | 7 (close 1, identical 6) | reproduced | 72 |
| `fig3b` | Fig. 3B | 3 (close 1, identical 2) | reproduced | 99 |
| `fig3c` | Fig. 3C | 4 (close 1, equal 2, identical 1) | reproduced (genes within enrichment cells listed in another order (set order)) | 67 |
| `fig3d` | Fig. 3D | 6 (close 2, identical 4) | reproduced | 23 |
| `si_modules` | S12 | 6 (close 2, identical 4) | reproduced | 35 |
| `fig3e` | Fig. 3E | 4 (close 2, identical 2) | reproduced | 43 |
| `tab_network` | Table S9 (CSV) | 2 (identical 2) | reproduced | 6 |
| `si_enrichr` | S10 | 3 (close 1, identical 2) | reproduced | 73 |
| `si_great_prep` | S11 (inputs) | 17 (identical 17) | reproduced | 59 |
| `si_great_r` | S11 (rGREAT) | 0 (no files written) | reproduced (skips groups whose GREAT tables exist (they are deposited)) | 309 |
| `si_great` | S11 | 5 (close 2, identical 3) | reproduced | 60 |
| `si_grn_robustness` | S13 | 4 (close 1, identical 3) | reproduced | 20 |
| `si_paired_validation` | S14 | 3 (close 1, identical 2) | reproduced | 18 |
| `fig4_values` | Fig. 4B, 4C (values) | 2 (close 1, equal 1) | reproduced | 33 |
| `fig4ad` | Fig. 4A, 4D | 5 (close 2, identical 3) | reproduced | 35 |
| `fig4bc` | Fig. 4B, 4C | 30 (close 13, identical 17) | reproduced | 33 |
| `si_dev_latents` | S15 | 3 (close 1, identical 2) | reproduced | 44 |
| `si_dev_ages` | S17 | 2 (close 1, identical 1) | reproduced | 26 |
| `fig5_main` | Fig. 5B, 5E, 5G, cluster tests, tier 3 | 24 (close 11, equal 1, identical 12) | reproduced | 383 |
| `fig5_tiers` | Fig. 5 tiers 1-2 (donor-level) | 9 (close 1, identical 8) | reproduced | 394 |
| `fig5c` | Fig. 5C | 3 (close 1, identical 2) | reproduced | 31 |
| `fig5d_female` | Fig. 5D | 2 (close 1, identical 1) | reproduced | 7 |
| `fig5d_male` | S21A | 2 (close 1, identical 1) | reproduced | 6 |
| `fig5eg` | Fig. 5E, 5G (final panel sizes) | 14 (close 6, equal 1, identical 7) | reproduced | 349 |
| `fig5f` | Fig. 5F (title of the stored SVG) | 1 (identical 1) | reproduced | 1 |
| `si_devmdd_densities` | S19-S20 | 3 (close 1, identical 2) | reproduced | 33 |
| `si_devmdd_stats` | S22, S23 (inputs) | 8 (identical 8) | reproduced | 1390 |
| `si_donor_estimates` | S22 | 3 (close 1, identical 2) | reproduced | 12 |
| `si_age_references` | S23 | 4 (close 1, identical 3) | reproduced | 14 |
| `tab_cluster_tests` | Table S10 | 1 (identical 1) | reproduced | 5 |

"identical" = byte-identical; "equal" = same values (e.g. rows in another order, gzip header timestamp, genes listed in another
order within a cell); "close" = floating-point differences within tolerance, or a PDF that renders identically but differs in
embedded metadata (creation date).

### Items that are deposited rather than regenerated

| Item | Why | Deposited file |
|---|---|---|
| Fig. 1, Fig. 5A, Fig. 4D network drawing | schematics drawn by hand | – |
| Main figure composites | assembled by hand from the panel files produced by the steps | – |
| Fig. S16, S18 (CORAL ordinal pseudotime), S24 (k-means gene clusters), S25 (GO terms of cluster km3), S26 (pychromVAR), the DESeq2 / enrichment base figure of Fig. 5F | produced by interactive analysis scripts (`scripts/ordinal_post_hoc.py`, `scripts/cluster_dev_genes_by_km.py`, `scripts/pydeseq2_developmental_analysis.py`) whose stored outputs are deposited; panel letters of S16, S18 and S26 were set with `helpers/pdf_uppercase_letters.py` | final PDF / SVG files in the bundle (`final_figures/`) |
| Tables S1, S2, S3, S5, S8, S11, S12 | written by hand from run records and from summaries regenerated by the Tier-1 steps (`fig2_summary_*`, `si_teachers`, …) | LaTeX tables in the SI |

### Models

The bundle also holds the models behind the figures, readable with `eclare.load_model` (harness checkpoints) or MLflow (package
students): the Fig. 3 students (`downstream/harness_students/P0lB/MDD/<seed>/student.pt`), the Fig. 4 students
(`eclare_cortex_velmeshev_dvclnl{0,1,2}`) and the Fig. 5 student (`kd_clip_mdd_dmLw01e8s0`).

## Tier 2 spot checks

Retraining one model per family, in the manuscript environment on the same GPU model (NVIDIA RTX 2080 Ti):

| Model | Command | Result |
|---|---|---|
| Fig. 2 ECLARE student (DLPFC_Anderson, replicate 0) | harness `students/student_native.py` (settings of the stored leaf) | embeddings of the 5,000 evaluation nuclei bit-identical to the stored leaf |
| same | library `eclare.train_student(..., **RECOMMENDED_STUDENT, teacher_weights=<LOSO>)` | bit-identical to the stored leaf (alignment-loss scale 0.06711870893644288, 1-FOSCTTM 0.9291) |
| Fig. 3 student P0lB, seed 0 (MDD, all non-evaluation nuclei, 4 epochs) | `student_native.py ... --mdd_pool all --epochs 4 --student_seed 0` | embeddings and weights bit-identical |
| Fig. 2 ECLARE student, modern environment (Python 3.11, PyTorch 2.14 with CUDA 12.6, NumPy 2.4, anndata 0.12) | library `eclare.train_student`, same settings | not bit-identical (different library versions), same quality: 1-FOSCTTM 0.9294 vs 0.9291 stored, modality mixing 0.420 vs 0.403 |
| Fig. 4 student `dvclnl1` (seed 1; Fig. 4A, 4D) | `train_student.sh dvclnl1 ... --seed 1 --legacy_train_mode_validation` | weights identical |
| Fig. 5 KD-CLIP student `dmLw01e8s0` | `train_student.sh dmLw01e8s0 ... --seed 0 --en_lineage_only --legacy_train_mode_validation` | weights identical |

## Building the tutorial dataset and the bundle

* `make_tutorial_data.py` builds the tutorial dataset (raw-count subsets of three public paired datasets).
* The bundle's file list is the union of the files read by the Tier-1 steps (traced with `strace`), minus the files that earlier
  steps produce, plus the models above and the deposited final figures.
