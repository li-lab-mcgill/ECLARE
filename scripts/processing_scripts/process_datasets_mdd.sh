#!/bin/bash -l
#SBATCH --job-name=process_datasets_mdd
#SBATCH --account=<your-allocation>
#SBATCH --time=1:00:0
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=249G

## (activate the eclare environment here)
# (activate the eclare environment here)
cd $ECLARE_ROOT

## Align to MDD
target_dataset='MDD'
echo "=== Target dataset: $target_dataset ==="

## Define paired datasets to align to MDD
datasets=("mouse_brain_10x" "pbmc_10x")  # exclude SEA-AD

for source_dataset in "${datasets[@]}"; do

    feature="Align nuclei from $source_dataset data to $target_dataset data."
    echo "~~ $feature ~~"
    
    #srun python process_datasets.py \
    python ${ECLARE_ROOT}/scripts/processing_scripts/process_datasets.py \
    --feature="$feature" \
    --source_dataset="$source_dataset" \
    --target_dataset="$target_dataset"
done

<< IGNORE
## MDD data only
feature="Process $target_dataset data, without alignment."
echo "~~ $feature ~~"
srun python process_datasets.py \
--feature=$feature \
--target_dataset=$target_dataset

## SEA-AD
source_dataset='SEA-AD'
feature="Align nuclei from $source_dataset data to $target_dataset data."
echo "~~ $feature ~~"
srun python process_datasets.py \
--feature=$feature \
--source_dataset=$source_dataset \
--target_dataset=$target_dataset
IGNORE