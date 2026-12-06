#!/bin/bash -l
#SBATCH --job-name=388_human_brains_to_h5ad
#SBATCH --account=<your-allocation>
#SBATCH --time=0-1:30:0
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --mem=30G

## (activate the eclare environment here)
# (activate the eclare environment here)
cd "$(dirname "$0")"

srun python save_388_human_brains_to_h5ad.py --batch_correction None --save_type 'individual'