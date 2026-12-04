#!/bin/bash
# Train one KD-CLIP / ECLARE student with scripts/eclare_scripts/eclare_run.py, with the teachers of an existing CLIP job.
# Used to retrain the students behind the downstream analyses under a given training regime (see scripts/downstream/README.md).
#
#   train_student.sh <job_id> <gpu> <target> <clip_job_id> <genes_by_peaks_str> <epochs> [eclare_run.py arguments]
#
# With --source_dataset among the extra arguments the student has a single teacher (KD-CLIP), otherwise all teachers of the
# CLIP job are used (ECLARE; --ignore_sources drops some). Outputs: $OUTPATH/<eclare|kd_clip>_<target>_<job_id>/<target>/[<source>/]0
set -euo pipefail

JOB_ID=$1; GPU=$2; TARGET=$3; CLIP_JOB_ID=$4; GBP=$5; EPOCHS=$6; shift 6

export ECLARE_ROOT=${ECLARE_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
export DATAPATH=${DATAPATH:-/home/mcb/users/dmannk/scMultiCLIP/data}
PY=${PY:-$HOME/.conda/envs/eclare_env/bin/python}

SOURCE=""
ARGS=("$@")
for i in "${!ARGS[@]}"; do
    if [ "${ARGS[$i]}" = "--source_dataset" ]; then SOURCE="${ARGS[$((i+1))]}"; fi
    if [ "${ARGS[$i]}" = "--hparams_json" ]; then ARGS[$((i+1))]=$(realpath "${ARGS[$((i+1))]}"); fi  # relative to the caller's directory
done
set -- "${ARGS[@]}"
if [ -n "$SOURCE" ]; then METHOD=kd_clip; else METHOD=eclare; fi

TARGET_LC=$(echo "$TARGET" | tr '[:upper:]' '[:lower:]')
RUNDIR=${OUTPATH}/${METHOD}_${TARGET_LC}_${JOB_ID}
OUTDIR=${RUNDIR}/${TARGET}${SOURCE:+/$SOURCE}/0
mkdir -p "$OUTDIR"
cp "$ECLARE_ROOT/scripts/eclare_scripts/eclare_run.py" "$0" "$RUNDIR/"
echo "$0 $JOB_ID $GPU $TARGET $CLIP_JOB_ID $GBP $EPOCHS $*" > "$RUNDIR/command.txt"

cd "$ECLARE_ROOT"   # MLflow store: $ECLARE_ROOT/mlruns
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MKL_THREADING_LAYER=GNU \
"$PY" scripts/eclare_scripts/eclare_run.py \
    --outdir "$OUTDIR" \
    --replicate_idx 0 \
    --clip_job_id "$CLIP_JOB_ID" \
    --experiment_job_id "$JOB_ID" \
    --target_dataset "$TARGET" \
    --genes_by_peaks_str "$GBP" \
    --total_epochs "$EPOCHS" \
    --batch_size 800 \
    "$@" 2>&1 | tee "$RUNDIR/log.txt"
