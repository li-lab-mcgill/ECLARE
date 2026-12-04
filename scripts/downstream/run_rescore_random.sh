#!/bin/bash
## 2026-12-03: random-pairing sc-compReg runs under the corrected peak-gene correlation (Spearman), for the reproducibility comparison of
## fig3e_scompreg_repro.py (ECLARE runs H4B<s>pub[_r<k>]s vs random pairings). Female groups only: their sex selection is the same under
## both sex rules; male groups with exact sex would need new pairings / SEACells (C0x is the only corrected random run with them).
##   C0s, C1s  all female groups (C0 / C1: full runs, original settings)
##   C2s-C4s   female ExN (C2-C4 ran the pair stage only: --from_units)
## Re-scoring reuses the pairings and SEACells of the source arm (mdd_grn_rescore.py); argsort re-scoring of C2 is checked first.
export PATH=$HOME/.conda/envs/eclare_env/bin:$PATH MKL_THREADING_LAYER=GNU
cd "$(dirname "$0")"
OUT=$(python -c "import common; print(common.setup_env()[1])" | tail -1)/downstream/mdd_grn
log() { echo "$(date '+%F %T') $*" >> $OUT/rescore_random.log; }
log "check C2 female_ExN_Case (argsort re-score vs stored)"
python mdd_grn_rescore.py --src C2 --check female_ExN_Case >> $OUT/rescore_random.log 2>&1
FEM="female_Ast female_End female_ExN female_InN female_Mic female_Oli female_OPC"
pids=()
for s in 0 1; do
  log "rescore C${s}s start"
  ( python mdd_grn_rescore.py --src C$s --name C${s}s --groups $FEM --n_jobs 4 > $OUT/C${s}s.log 2>&1; log "rescore C${s}s finished (exit $?)" ) &
  pids+=($!)
done
for s in 2 3 4; do
  log "rescore C${s}s start"
  ( python mdd_grn_rescore.py --src C$s --name C${s}s --groups female_ExN --from_units --n_jobs 2 > $OUT/C${s}s.log 2>&1; log "rescore C${s}s finished (exit $?)" ) &
  pids+=($!)
done
wait "${pids[@]}"
log "all done"
