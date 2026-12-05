#!/bin/bash -l
#SBATCH --job-name=get_peak_gene_links
#SBATCH --account=<your-allocation>
#SBATCH --time=0-1:30:0
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=187G

## (activate the eclare environment here)
# (activate the eclare environment here)
cd $ECLARE_ROOT

## Perform celltyping analysis on Tabula Sapiens RNA data
srun python get_peak_gene_links.py \
--feature='Get peak-gene links from MDD data, trained on AD data' \
--slurm_id='34887192'