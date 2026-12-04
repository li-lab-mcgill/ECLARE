# Downstream analyses: headless pipelines

These scripts re-run the student-dependent downstream analyses of the manuscript (Figs 3–5) for **any** KD-CLIP / ECLARE
student. They make explicit the choices that the original notebook-style scripts left implicit: which checkpoint, the
dropout mode at inference, the random seed, and a few analysis settings. The computations call the same
`eclare.post_hoc_utils` / `eclare.data_utils` functions that produced the published figures; nothing is re-implemented
except bookkeeping (which nuclei, which model, which seed) and small numerical utilities.

| Script | Manuscript | Original script | What it does |
|---|---|---|---|
| `mdd_grn.py` | Fig. 3 (GRN, `ssubsec:enrichr_mdd`, `fig3:grn`), SI enrichment figures | `scripts/enrichment_analyses.py` | Per sex × cell type × condition: embed, two-step OT pairing (or random pairing), SEACells, sc-compReg; per sex × cell type: gene-level LR, gamma null, Enrichr (Brain.GMT), TF–TG pruning; summary: MDD-DN enrichment, NR4A2→ABHD17B, ABHD17B in-degree, Fig. 3e subnetwork |
| `dev_velmeshev.py` | Fig. 4b–c (`fig:dev`) | `scripts/developmental_post_hoc.py` (Cortex_Velmeshev config) | Re-embeds the published nuclei; PAGA/DPT; Spearman(DPT, ordinal pseudotime / age); iLISI, cLISI, NMI/ARI; compares with the stored scJoint / GLUE embeddings |
| `dev_mdd.py` | Fig. 5b–e (`fig5:devmdd`) | `scripts/developmental_post_hoc.py` (MDD config) | Re-embeds the published PFC_Zhu + MDD ExN nuclei; 200-NN graph, Leiden; kNN label transfer; per-cluster case–control pseudotime tests; donor-level test |
| `scompreg_recompute.py` | Fig. 3 (sc-compReg) | `eclare.data_utils.get_scompreg_loglikelihood[_full]`, `post_hoc_utils.compute_LR_grns` | Recomputes the gene- and triplet-level sc-compReg statistics from the saved SEACells pseudobulks of `mdd_grn.py`, with the published per-condition weights (reproduces the pipeline exactly) or weights shared by both conditions; adds a TFRP–TG coupling test and an RNA-only control |
| `compare_grn.py` | Fig. 3 | — | Per-arm claims and pairwise overlaps of the `mdd_grn.py` outputs |
| `mdd_enrichment.py` | Fig. 3b–c | `scripts/enrichment_analyses.py` (Enrichr, two-step Enrichr) | MDD-DN enrichment per group with the published and the tested-gene background; two-step enrichment vs random MDD-DN subsets; `--deg`: MDD-DN among donor-level DE genes, with the published pyDESeq2 results relabelled to their true gene names |
| `mdd_modules.py` | Fig. 3d, SI module panels | `scripts/enrichment_analyses.py` (module scores), `scripts/enrichment_plots.py` | Published SEACell module-score test per arm (`--arms`, `P0` = published outputs), the same with SEACells as units, and a donor-level test independent of the pairing (`--donor`) |
| `train_student.sh` | — | `scripts/eclare_scripts/*.sh` | Trains one student with `eclare_run.py` from an existing CLIP teacher job |
| `common.py`, `mdd_data.py` | — | — | Model loading and embedding (dropout explicit), OT and random pairing, MDD group selection |
| `run_grn_arms*.sh`, `run_grn_null.sh`, `run_fig4.sh`, `run_fig5.sh`, `run_retrain_seeds*.sh` | — | — | Drivers for the comparisons below |

Outputs go to `$OUTPATH/downstream/<analysis>/`.

## Student models

`--model` / `--students` take `<job dir>:<target>[/<source>]:<replicate>`, e.g. `eclare_mdd_16103846:0` or
`kd_clip_mdd_07185908:MDD/PFC_Zhu:0` (the folder of `model_uri.txt` under `$OUTPATH`). The encoders are rebuilt from the
logged weights as an `eclare.models.CLIP` module and embedded with dropout explicitly on (`train()`, seeded) or off (`eval()`).

Published models behind each figure:

| Figure | Student | Teachers | Notes |
|---|---|---|---|
| Fig. 3 | `eclare_mdd_16103846` rep 0 (2025-04-16) | `clip_mdd_15093733`: DLPFC_Anderson, DLPFC_Ma, Midbrain_Adams, PFC_Zhu, mouse brain, PBMC | 256 × 2, dropout 0.3, T = 1, λ = 0.1, 10 epochs; embedded with dropout **on** for the pairing |
| Fig. 4 | `eclare_cortex_velmeshev_04164533` rep 0 | `clip_cortex_velmeshev_25165730`: PFC_Zhu, PFC_V1_Wang | 256 × 2, dropout 0.3, λ = 0.1, 10 epochs; stored embedding = dropout **off** |
| Fig. 5 | `kd_clip_mdd_07185908` (PFC_Zhu → MDD) | `clip_mdd_04163347` PFC_Zhu | 64 × 3, dropout 0.3, λ = 0.006, 100 epochs, ExN only; embedded with dropout **on** |

## Analysis options of `mdd_grn.py`

| Option | Published analysis | Alternative | Why it matters |
|---|---|---|---|
| `--dropout` | `on` | `off` | dropout at inference makes the pairing stochastic (unseeded in the original script) |
| `--sex_match` | `substring` | `exact` | `'female'` contains `'male'`: with substring matching the male groups also contain the female nuclei |
| `--peak_gene_corr` | `argsort` | `spearman` | the peak–gene "Spearman" correlation was the Pearson correlation of `argsort` outputs, which are not ranks |
| `--pairing` | `ot` | `random` | random pairing within each group is the negative control for the contribution of the embedding |

## Environment notes (`eclare_env`)

- numpy's bundled OpenBLAS is built with `MAX_THREADS=2`; more threads make LAPACK calls hang.
- MKL (Intel OpenMP) and scikit-learn (GNU OpenMP) are both loaded. Without `MKL_THREADING_LAYER=GNU`, LAPACK calls made
  after `import scanpy` crash, hang, or fail with `ARPACK error 3`.
- The scripts set both at the top; set them too when running `scripts/enrichment_analyses.py` or `developmental_post_hoc.py`.
