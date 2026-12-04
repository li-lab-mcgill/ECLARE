#!/bin/bash
# Theme H students after the pilot (2026-11-13): ECLARE (new regime, consensus OT) + batch MMD 3 / + adversary 0.3 on replicates 1-2, then
# KD-CLIP (new regime) + batch MMD 3 on replicate 0; 4 paired targets (batch = donor) + MDD (batch = sequencing batch). Waits for the pilot.
#   bash run_students_grid.sh GPU [GPU ...]
cd "$(dirname "$0")/../students"
export OUTPATH=/home/mcb/users/dmannk/scMultiCLIP/outputs ZS_INPUTS=/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs
PY=$HOME/.conda/envs/eclare_env/bin/python; NEW=p0+mmd10+mid; CONS=$NEW+otfused+fraw
T="MDD DLPFC_Anderson Midbrain_Adams DLPFC_Ma PFC_Zhu"
while tmux has-session -t =thm_students 2>/dev/null; do sleep 60; done
$PY -u regime_sweep.py --configs $CONS+bmmd3 $CONS+badv0.3 --methods eclare --targets $T --reps 1 2 --gpus "$@" --max_cpu 2
$PY -u regime_sweep.py --configs $NEW+bmmd3 --methods kdclip --targets $T --reps 0 --gpus "$@" --max_cpu 2
echo "$(date '+%F %T') run_students_grid finished"
