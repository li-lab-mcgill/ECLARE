#!/bin/bash
## R2.7: ECLARE students on paired targets (teachers = the 3 other brain datasets, pairing hidden), saving latents of every
## nucleus for paired_grn_validation.py. Two regimes: published (dropout 0.3, pairing with dropout on, as the MDD GRN) and
## new (p0+mmd10+mid, eval mode). Four queues, one GPU each; finished leaves (latents_target_all.npz) are skipped.
##   bash run_paired_students.sh "1 2 3 4"
set -u
GPUS=(${1:-1 2 3 4})
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../config/export_env_variables.sh" "$HERE/../../config/config.yaml" > /dev/null 2>&1
PY=$HOME/.conda/envs/eclare_env/bin/python
SN=$HERE/../benchmark_zeroshot/students/student_native.py
ROOT=$OUTPATH/downstream/paired_grn/students
export ZS_INPUTS=$OUTPATH/zeroshot_inputs PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_DEVICE_ORDER=PCI_BUS_ID
MMD="--mmd_weight 10 --mmd_sigmas 0.02 0.05 0.1 0.2 0.35"; LOSO="--ot_ensemble fused --fuse_raw --teacher_weights loso"
## cl: clean-pass family (dropout 0.3, MMD on a dropout-free pass), LOSO consensus OT; nl: no-dropout family, LOSO consensus OT (eval mode)
declare -A FLAGS=([pub]="--inference_dropout" [new]="--dropout_p 0 $MMD" [cl]="--mmd_clean $MMD $LOSO" [nl]="--dropout_p 0 $MMD $LOSO")
REGIMES=${REGIMES:-pub new}

JOBS=()
for rep in 0 1 2; do for T in DLPFC_Anderson DLPFC_Ma; do for R in $REGIMES; do JOBS+=("$R $T $rep"); done; done; done

run_queue() {
  local q=$1 gpu=$2 i=0
  for job in "${JOBS[@]}"; do
    if (( i % ${#GPUS[@]} == q )); then
      read -r R T rep <<< "$job"
      out=$ROOT/$R/$T/$rep
      if [ ! -f "$out/latents_target_all.npz" ]; then
        mkdir -p "$out"
        echo "$(date '+%F %T') start $R $T $rep gpu $gpu"
        CUDA_VISIBLE_DEVICES=$gpu $PY "$SN" --target "$T" --rep "$rep" --teacher_dir "$OUTPATH/clip_teacher_nat08111004" \
          --outdir "$out" --save_all_latents ${FLAGS[$R]} > "$out/log.txt" 2>&1
        echo "$(date '+%F %T') end $R $T $rep exit $?"
      fi
    fi
    i=$((i + 1))
  done
}
for q in "${!GPUS[@]}"; do run_queue "$q" "${GPUS[$q]}" & done
wait
echo "$(date '+%F %T') all done"
