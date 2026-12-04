#!/bin/bash
## Midbrain-free lambda / MMD-weight check (user 2026-11-30: "launch once the other background tasks are done").
## Cortical targets (DLPFC_Anderson, DLPFC_Ma, PFC_Zhu), reps 0-2, teachers = the two other cortical datasets (no Midbrain_Adams),
## no dropout, LOSO consensus, 10 epochs; configurations lambda {0, 0.1} x MMD weight {3, 10} (lambda 0.1 / weight 10 leaves already exist).
## 27 new leaves, about 14 min each on up to 8 GPUs (~1 h). Waits for: valcurves (tmux `valcurves`, log "valcurves finished") and
## the Velmeshev package-input students (tmux `vel_pkginputs`). Then runs midbrain_free_check.py.
## Log: $OUTPATH/student_regime/midbrain_free.log ; results: $OUTPATH/student_regime/selection/midbrain_free/summary.md
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
PY=/home/mcb/users/dmannk/.conda/envs/eclare_env/bin/python
LOG=$OUTPATH/student_regime/midbrain_free.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
say "waiting for valcurves and vel_pkginputs"
until grep -q "valcurves finished" $OUTPATH/student_regime/valcurves.log 2>/dev/null || ! tmux has-session -t =valcurves 2>/dev/null; do sleep 120; done
say "valcurves done"
while tmux has-session -t =vel_pkginputs 2>/dev/null || pgrep -f run_velmeshev_pkginputs.sh > /dev/null; do sleep 120; done
say "vel_pkginputs done; starting the sweep"
$PY -u $HERE/regime_sweep.py --max_cpu 4 --skip_drop_score --methods eclare2 \
    --configs p0+mmd10+mid+otfused+fraw+wloso p0+mmd10+mid+otfused+fraw+wloso+lam0 p0+mmd3+mid+otfused+fraw+wloso p0+mmd3+mid+otfused+fraw+wloso+lam0 \
    --targets DLPFC_Anderson DLPFC_Ma PFC_Zhu --reps 0 1 2 --exclude_teachers Midbrain_Adams \
    --gpus 1 2 3 4 5 7 8 9 >> "$LOG" 2>&1
say "sweep exit $?"
$PY $HERE/midbrain_free_check.py >> "$LOG" 2>&1
say "midbrain_free finished"
