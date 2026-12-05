# Downstream analyses (Figs. 3–5 and their supplementary items)

Run from this folder in the manuscript environment, with `OUTPATH`, `DATAPATH` and `ECLARE_ROOT` set. The exact commands and
arguments behind every panel are in `reproducibility/tier1/steps.tsv`; the commands that train the models and produce the
intermediate files are in `reproducibility/tier2.md`. Outputs go to `$OUTPATH/downstream/<analysis>/`.

| Analysis | Scripts |
|---|---|
| Shared | `common.py` (load a package student from its `model_uri.txt` and embed with dropout on or off), `harness_student.py` (load and embed harness students `student.pt`), `train_student.sh` (train one package student with `eclare_run.py`), `hpo_selection.py`, `rule_figures.py`, `supfig_bad_teacher.py` |
| Fig. 3: MDD pairing and sc-compReg | `mdd_data.py` (sex × cell type × condition groups), `mdd_grn.py` (pairing, SEACells, sc-compReg per group), `mdd_grn_rescore.py` (re-scoring with Spearman peak–gene correlations), `scompreg_recompute.py`, `compare_grn.py`; chains `run_harness_fig3_B.sh`, `run_consensus_h4*.sh`, `run_grn_arms*.sh`, `run_grn_null.sh` |
| Fig. 3A–D: embedding, enrichment, modules | `fig3a_harness_umap.py`, `fig3a_panel.py`, `fig3a_umap.py`, `mdd_enrichment.py` (consensus targets, DESeq2 relabelled by gene name), `fig3b_panel.py`, `fig3c_panel.py`, `fig3bcd_runs_eval.py`, `fig3bcd_runs_summary.py`, `fig3b_consensus_sweep.py`, `fig3c_inherited.py`, `mdd_modules.py`, `fig3d_from_runs.py`, `fig3d_panel.py`, `supfig_enrichr.py`, `mdd_great_hmagma.py` + `mdd_great.R` (`setup_rgreat_env.sh`) |
| Fig. 3E: enhancer–target network | `fig3e_substitute.py`, `fig3e_networks.py`, `fig3e_blend.py`, `fig3e_network_tables.py`, `fig3e_robustness.py` |
| Fig. S14: paired-data validation | `consensus_links_vs_paired.py`, `mdd_links_vs_paired.py`, `paired_grn_validation.py`, `run_paired_students.sh`, `part_a_permutation_null.py` + `run_perm_null.sh`, `supfig_paired_validation.py` |
| Fig. 4: development (Cortex_Velmeshev) | `loso_teacher_weights.py`, `run_dropclean_dv.sh`, `run_kl_seeds.sh`, `dev_velmeshev.py`, `fig4a_resemblance.py`, `fig4_consensus.py`, `fig4_sensitivity.py`, `fig4a_new_regime.py`, `fig4ad_final.py`, `fig4c_final.py`, `fig4d_velmeshev_eregulons.py`, `pi_brief_figures.py` (writes the layout file used by 4A / 4D), `supfig_dev_rebuild.py` |
| Fig. 5: development and MDD | `dev_mdd.py`, `fig5_branch.py`, `fig5_final.py`, `fig5_final_tiers.py`, `fig5_candidates.py`, `fig5eg_branch.py`, `fig5eg_panels.py`, `fig5c_panel.py`, `fig5d_effects.py`, `fig5f_svg_title.py`, `tiered_inference.py`, `dev_mdd_stats.py`, `aging_references.py`, `mdd_ordinal_scores.py`, `fig5_results_tables.py`, `fig5_pooled_sex.py`, `supfig_donor_estimates.py`, `supfig_age_references.py`, `suptab_cluster_tests.py`; queue `run_fig5_queue.sh`, `run_fig5_branch_*.sh` |

## Student models

`--model` / `--students` take `<job dir>:<target>[/<source>]:<replicate>` for package students, e.g.
`kd_clip_mdd_dmLw01e8s0:MDD/PFC_Zhu:0` (the folder of `model_uri.txt` under `$OUTPATH`), or `harness:<folder>` for harness
students (`student.pt`). Encoders are rebuilt as `eclare.models.CLIP` modules and embed with dropout explicitly off (`eval`) or on
(`train`, seeded).

## Settings that reproduce the original analysis

`mdd_grn.py` keeps the original sc-compReg settings as defaults (`--sex_match substring --peak_gene_corr argsort`), so that its runs
reproduce the "manuscript settings" arms; the final Fig. 3B–3D consensus combines them with exact-sex male runs
(`--sex_match exact`) and Spearman re-scoring (`mdd_grn_rescore.py --peak_gene_corr spearman`).
