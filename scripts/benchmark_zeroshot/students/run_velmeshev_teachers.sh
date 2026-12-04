#!/bin/bash
## Harness CLIP teachers PFC_Zhu / PFC_V1_Wang -> Cortex_Velmeshev (Fig. 4 students in the harness), reps 0-2, as the MDD teachers of
## clip_teacher_nat08111004 (100 epochs, 256 units, 1 layer, --save_teacher). Two lanes (rep 0 first: the pilot students need it).
## Needs prepare_velmeshev.py (zeroshot_inputs/{raw,features,splits}).   bash run_velmeshev_teachers.sh
HERE=$(cd "$(dirname "$0")" && pwd); BENCH=$(dirname "$HERE")
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs} DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=~/.conda/envs/eclare_env/bin/python
TD=$OUTPATH/clip_teacher_nat08111004/Cortex_Velmeshev
LOG=$OUTPATH/student_regime/velmeshev_harness.log
run() {  # source rep gpu
  local out=$TD/$1/$2
  [ -f $out/teacher.pt ] && [ -f $out/done ] && return
  mkdir -p $out
  echo "$(date '+%F %T') teacher $1 rep $2 (gpu $3)" >> $LOG
  CUDA_VISIBLE_DEVICES=$3 $PY -u $BENCH/clip/clip_zs.py --source $1 --target Cortex_Velmeshev --rep $2 --outdir $out --save_teacher > $out/log_run.txt 2>&1
  echo "$(date '+%F %T') teacher $1 rep $2 exit $?" >> $LOG
}
lane() { local gpu=$1; shift; for spec in "$@"; do IFS=: read s r <<< "$spec"; run $s $r $gpu; done; }
( lane ${G1:-1} PFC_V1_Wang:0 PFC_V1_Wang:1 PFC_V1_Wang:2 ) &
( lane ${G2:-2} PFC_Zhu:0 PFC_Zhu:1 PFC_Zhu:2 ) &
wait
echo "$(date '+%F %T') velmeshev teachers finished" >> $LOG
