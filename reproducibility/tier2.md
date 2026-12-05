# Tier 2: retraining the models and re-running the upstream analyses

Tier 1 (`run_tier1.py`) starts from deposited intermediate files. This page lists the commands that produced those files, from the
public datasets onwards. Commands are given as run for the manuscript; run them from the folder of the script, in the manuscript
environment (`envs/manuscript/`), with `OUTPATH`, `DATAPATH` (and for the harness `ZS_INPUTS`, default `$OUTPATH/zeroshot_inputs`)
set. GPU jobs ran on NVIDIA RTX 2080 Ti cards. Several steps take hours to days on 8 GPUs.

**Determinism.** The benchmark harness (`scripts/benchmark_zeroshot/`) is seeded and deterministic: re-running a stored Fig. 2
student leaf gave bit-identical embeddings, and `eclare.train_student` (the library) reproduces it bit for bit (see the
verification table in `README.md`). The original package scripts (`scripts/eclare_scripts/eclare_run.py`) are seeded but use
GPU operations that are not guaranteed to be deterministic; their retrains are expected to be close, not identical. SEACells
partitions are seeded but not bit-reproducible, so the GRN analyses of Fig. 3 should be re-run from the deposited SEACells
outputs to reproduce the exact numbers.

**Options that reproduce the original code.** Defaults of the library were corrected for the release; pass these flags to
reproduce models trained with the earlier code:

| flag | where | reproduces |
|---|---|---|
| `--en_lineage_only` | `clip_run.py`, `eclare_run.py`, `ordinal_run.py` | the excitatory-neuron-lineage restriction applied to every preprocessed PFC_Zhu / PFC_V1_Wang load between 2025-10-06 and the release (Fig. 5 teacher `clip_mdd_04163347` and student `kd_clip_mdd_dmLw01e8s0`, CORAL models trained on these datasets in that window) |
| `--legacy_train_mode_validation` | `eclare_run.py` | validation (and the alignment-loss scale) computed with dropout active, and a train-mode student returned (Fig. 4 and Fig. 5 package students) |
| `--peak_gene_corr argsort --sex_match substring` | `scripts/downstream/mdd_grn.py` (defaults) | the original sc-compReg settings ("manuscript settings" runs; the final Fig. 3B–3D consensus re-scores them with `mdd_grn_rescore.py --peak_gene_corr spearman` and exact sex matching) |
| `legacy_positional_var=True` | `eclare.post_hoc_utils.get_pseudo_replicates_counts` | the positional relabelling of the 2025 DESeq2 tables (the revision relabels them by name: `scripts/downstream/mdd_enrichment.py`, `relabelled_deseq2`) |

## Inputs

* Public datasets (Table S11): processed with `scripts/processing_scripts/` into `$DATAPATH/<dataset>/`.
* Benchmark inputs: `scripts/benchmark_zeroshot/prepare_inputs.py` (raw counts, splits, feature maps of the four paired datasets),
  `prepare_native.py` (MDD), `prepare_velmeshev.py` (Cortex_Velmeshev, Fig. 4 back-up), `gene_coords.py`.
* Baseline environments: `envs/baselines/`, `scripts/benchmark_zeroshot/setup_envs.sh`,
  `scripts/benchmark_zeroshot/third_party/install_third_party.sh`.

## Fig. 2 and the benchmark supplementary items

| Output | Command (folder `scripts/benchmark_zeroshot/` unless stated) |
|---|---|
| Zero-shot benchmark `zeroshot_benchmark_06084010` (Fig. 2A, S1, Table S1) | `bash tmux_zeroshot_benchmark.sh <GPU_IDS> --id 06084010` (driver `zeroshot_driver.py`; one leaf per method / source / target / replicate) |
| Model-native benchmark `native_benchmark_08111004`, CLIP teachers `clip_teacher_nat08111004` (Fig. 2B, 2C, S2, Table S2) | `bash tmux_native_benchmark.sh 1,2,3,4,5,7,8,9 --id 08111004 --busy_mb 6000` (driver `native_driver.py`; MDD published-model rows: `mdd/reembed_published_mdd.py`) |
| Teacher weights (LOSO, uniform, ...) `student_regime/ensemble_diag/weights_<target>_<rep>.json` | `bash students/run_ensemble_diagnostics.sh <GPUs>` (`students/ensemble_diagnostics.py`) |
| Fig. 2 students: ECLARE `student_regime/eclare_p0+mmd10+mid+otfused+fraw+wloso`, KD-CLIP `student_regime/kdclip_p0+mmd10+mid` | `students/regime_sweep.py --configs <config> --methods eclare|kdclip` (configuration tokens in `regime_sweep.py`: `p0` no dropout, `mmd10` MMD weight 10, `mid` bandwidths 0.02–0.35, `otfused` consensus OT, `fraw` raw cosines, `wloso` LOSO weights) → `students/student_native.py` per target and replicate |
| λ sweep (S5), MMD tuning (Table S5), variants (S3), withheld cell types (S6), bad teacher (S7) | `students/run_lam_mdd.sh`, `students/run_mmd_tuning.sh`, `students/regime_sweep.py` configurations, `students/celltype_withheld.py`, `students/train_teacher_variants.py` + `scripts/downstream/rule_figures.py badteacher badweights` |
| Batch-effect benchmark (S8, S9) | `batch/run_scib_eval.sh native $OUTPATH/zeroshot_inputs $OUTPATH $OUTPATH/student_regime`, `batch/run_loso_bmmd.sh`, `batch/run_synthetic.sh`, `batch/run_synthetic_loso.sh` |

## Fig. 3 (MDD gene regulation) and S10–S14

| Output | Command (folder `scripts/downstream/`) |
|---|---|
| Fig. 3 students `downstream/harness_students/P0lB/MDD/<seed>` (seeds 0–4), GRN arms `downstream/mdd_grn/H4B<seed>`, rebase arm `H4B0pub` | `bash run_harness_fig3_B.sh <GPUs>`: `student_native.py --target MDD --rep 0 --teacher_dir $OUTPATH/clip_teacher_nat08111004 --dropout_p 0 --mmd_weight 10 --mmd_sigmas 0.02 0.05 0.1 0.2 0.35 --ot_ensemble fused --fuse_raw --teacher_weights loso --mdd_pool all --epochs 4 --save_model --student_seed <s>`, then `mdd_grn.py --name H4B<s> --model harness:downstream/harness_students/P0lB/MDD/<s> --dropout off ...` |
| 15-run consensus (`consh4c`): manuscript-settings runs, exact-sex male runs, Spearman re-scoring | `bash run_consensus_h4.sh`, `bash run_consensus_h4x.sh` (`--sex_match exact`), `bash run_consensus_h4s.sh` (`mdd_grn_rescore.py --peak_gene_corr spearman`) |
| Random-pairing arms C0–C4 | `bash run_grn_arms.sh` (C0), `bash run_grn_null.sh` (C1–C4) |
| Enhancer–target links and network (Fig. 3E, Table S9) | `fig3e_substitute.py` (link caches from `consensus_links_vs_paired.py`), `fig3e_network_tables.py` |
| GREAT (S11) | `bash setup_rgreat_env.sh` (R environment `rgreat_env`), then the Tier-1 steps `si_great_*` |
| Paired-data validation (S14): part B students, part A permutation null | `bash run_paired_students.sh`, `paired_grn_validation.py --targets <T> --reps <r> --regimes nl --classes ExN InN Oli Ast`; `bash run_perm_null.sh` |

## Fig. 4 (development) and S15–S17

| Output | Command |
|---|---|
| CLIP teachers `clip_cortex_velmeshev_25165730` (PFC_Zhu, PFC_V1_Wang → Cortex_Velmeshev) | `scripts/clip_scripts/clip_run.py`, launched by a copy of `clip_mdd.sh` with target Cortex_Velmeshev (copy kept in the run folder; trained 2025-08-26, before the EN-lineage filter existed: no `--en_lineage_only`) |
| LOSO teacher weights | `scripts/downstream/loso_teacher_weights.py --clip_job clip_cortex_velmeshev_25165730 --target Cortex_Velmeshev` |
| Students `eclare_cortex_velmeshev_dvclnl{0,1,2}` (Fig. 4; 4A/4D seed 1) | `scripts/downstream/train_student.sh dvclnl<s> <gpu> Cortex_Velmeshev 25165730 9584_by_66620 10 --num_units 256 --num_layers 2 --distil_lambda 0.1 --dropout_p 0.3 --mmd_weight 10 --mmd_clean --mmd_sigmas 0.02 0.05 0.1 0.2 0.35 --fixed_temperatures --align_teacher_weighting consensus --teacher_weights_json $OUTPATH/downstream/consensus/loso_weights_Cortex_Velmeshev_clip_cortex_velmeshev_25165730.json --seed <s> --legacy_train_mode_validation` (`run_dropclean_dv.sh`, `run_kl_seeds.sh`; ~37 min and ~75 GB RAM each) |
| Layout, DPT, metrics | `fig4a_resemblance.py --stage 2 --recipes pca50_k15_faw_r1_s0 --arms KL1`, `fig4a_resemblance.py --final KL1:pca50_k15_faw_r1_s0:<tag> --root_rule junction`, `fig4_consensus.py` |
| CORAL ordinal model `ordinal_27204131` (pseudotime of 4A, 4C, S15) | `scripts/ordinal_scripts/ordinal.sh` → `ordinal_run.py` |
| scJoint and GLUE embeddings | `scripts/benchmark_diagonal/scJoint/scJoint_latents.py`, `scripts/benchmark_vertical/glue/glue_latents.py` (the GLUE run folder was not kept: its stored embedding is deposited) |

## Fig. 5 (development and MDD) and S18–S27

| Output | Command |
|---|---|
| CLIP teacher `clip_mdd_04163347` (PFC_Zhu → MDD) | `scripts/clip_scripts/clip_mdd.sh` → `clip_run.py ... --en_lineage_only` |
| KD-CLIP student `kd_clip_mdd_dmLw01e8s0` | `scripts/downstream/train_student.sh dmLw01e8s0 <gpu> MDD 04163347 6816_by_55284 8 --source_dataset PFC_Zhu --mdd_exn_only --mmd_weight 0.1 --mmd_clean --mmd_sigmas 0.02 0.05 0.1 0.2 0.35 --seed 0 --en_lineage_only --legacy_train_mode_validation` |
| Student embedding (dropout off) | `scripts/downstream/fig5_branch.py --arms Lw01e8s0_off=kd_clip_mdd_dmLw01e8s0:off` |
| CORAL ordinal model `ordinal_14112531` (trained 2025-10-14 on PFC_Zhu: pass `--en_lineage_only`), reference nuclei and published labels (`dev_post_hoc_results/source_target_adata_PFC_Zhu_MDD.h5ad`), EGR1 eRegulon scores (`dev_fig3_signatures.h5ad`) | `scripts/ordinal_scripts/ordinal.sh`; `scripts/developmental_post_hoc.py` and `scripts/scenicplus_post_hoc.py` (interactive scripts; their stored outputs are deposited) |
| Gene modules, pychromVAR, DESeq2 of Fig. 5F, S24–S26 | `scripts/cluster_dev_genes_by_km.py`, `scripts/pydeseq2_developmental_analysis.py` (interactive; stored outputs deposited) |
| Aging references (S23) | `scripts/downstream/aging_references.py`, `dev_mdd_stats.py --aging` (Tier 1 step `si_devmdd_stats`) |
