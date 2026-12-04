#!/bin/bash
## Harness CLIP teachers for native MDD students (saved teacher.pt): same code and seeds as clip_nat08111004/MDD (Exp 2 CLIP),
## written to clip_teacher_nat08111004/MDD/<S>/<rep> and scored with the shared evaluator (check: equals clip_nat08111004/MDD).
GPU=${1:-6}; ID=08111004; B=/home/mcb/users/dmannk/scMultiCLIP/ECLARE/scripts/benchmark_zeroshot
export OUTPATH=/home/mcb/users/dmannk/scMultiCLIP/outputs DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data ZS_INPUTS=/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=$HOME/.conda/envs/eclare_env/bin/python; O=$OUTPATH
for S in DLPFC_Anderson Midbrain_Adams DLPFC_Ma PFC_Zhu; do for r in 0 1 2; do
  L=$O/clip_teacher_nat$ID/MDD/$S/$r; mkdir -p $L
  [ -f $L/teacher.pt ] || CUDA_VISIBLE_DEVICES=$GPU $PY $B/clip/clip_zs.py --source $S --target MDD --rep $r --outdir $L --save_teacher > $L/log_run.txt 2>&1 || { echo "FAILED $S $r"; continue; }
  [ -f $L/done ] || JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= $PY $B/evaluate_latents.py --leaf $L --method clip_teacher --native > $L/log_eval.txt 2>&1
  echo "$S $r: $(tail -n 1 $L/log_eval.txt)"
done; done
echo "mdd teachers: all done $(date)"
