#!/bin/bash
# Train one CLIP teacher with scripts/clip_scripts/clip_run.py, in the layout KD-CLIP / ECLARE students expect
# ($OUTPATH/clip_<target>_<job_id>/<target>/<source>/0/model_uri.txt; students use it with train_student.sh ... <job_id> ...).
#   train_teacher.sh <job_id> <gpu> <target> <source> <genes_by_peaks_str> <epochs> [clip_run.py arguments, e.g. --dropout_p 0 --mmd_weight 10 --seed 0]
set -euo pipefail
JOB_ID=$1; GPU=$2; TARGET=$3; SOURCE=$4; GBP=$5; EPOCHS=$6; shift 6
export ECLARE_ROOT=${ECLARE_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
export DATAPATH=${DATAPATH:-/home/mcb/users/dmannk/scMultiCLIP/data}
PY=${PY:-$HOME/.conda/envs/eclare_env/bin/python}
TARGET_LC=$(echo "$TARGET" | tr '[:upper:]' '[:lower:]')
RUNDIR=${OUTPATH}/clip_${TARGET_LC}_${JOB_ID}
OUTDIR=${RUNDIR}/${TARGET}/${SOURCE}/0
mkdir -p "$OUTDIR"
cp "$ECLARE_ROOT/scripts/clip_scripts/clip_run.py" "$0" "$RUNDIR/"
echo "$0 $JOB_ID $GPU $TARGET $SOURCE $GBP $EPOCHS $*" > "$RUNDIR/command.txt"
cd "$ECLARE_ROOT"   # MLflow store: $ECLARE_ROOT/mlruns
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MKL_THREADING_LAYER=GNU \
"$PY" scripts/clip_scripts/clip_run.py \
    --outdir "$OUTDIR" \
    --source_dataset "$SOURCE" \
    --target_dataset "$TARGET" \
    --genes_by_peaks_str "$GBP" \
    --total_epochs "$EPOCHS" \
    --batch_size 800 \
    --feature "${SOURCE}-to-${TARGET}" \
    --metric_to_optimize 1-foscttm \
    --job_id "$JOB_ID" \
    "$@" 2>&1 | tee "$RUNDIR/log.txt"
