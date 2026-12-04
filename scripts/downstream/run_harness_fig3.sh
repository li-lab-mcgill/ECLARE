#!/bin/bash
## Fig. 3 with harness students (user request 2026-11-24: no separate package students for the downstream figures).
## MDD students = the Fig. 2c harness model (P0: no dropout, modality MMD 10, consensus OT on raw teacher similarities; harness teachers
## clip_teacher_nat08111004 rep 0, rep-0 split), five student seeds (seed 0 = the Fig. 2c rep-0 leaf, reproduced bit for bit), saved with
## --save_model; every MDD nucleus embedded (harness_student.py); female ExN GRN arms (mdd_grn.py --stages pair):
##   H4l<s>  LOSO weights (OT consensus and KD mixture)        H4u<s>  uniform weights (plain consensus, uniform in both losses)
## then the Fig. 3e substitute network per set, against the package arms N4l0-4 (current Fig. 3e) and N4c0-4.
## usage: bash run_harness_fig3.sh <gpu> [<gpu> ...]      log: $OUTPATH/downstream/harness_students/run_fig3.log
HERE=$(cd "$(dirname "$0")" && pwd); BENCH=$(dirname $HERE)/benchmark_zeroshot
export OUTPATH=/home/mcb/users/dmannk/scMultiCLIP/outputs ZS_INPUTS=/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=$HOME/.conda/envs/eclare_env/bin/python
HS=$OUTPATH/downstream/harness_students; LOG=$HS/run_fig3.log; GRN=$OUTPATH/downstream/mdd_grn
GPUS=("$@")
COMMON="--target MDD --rep 0 --teacher_dir $OUTPATH/clip_teacher_nat08111004 --dropout_p 0 --mmd_weight 10 --mmd_sigmas 0.02 0.05 0.1 0.2 0.35
        --ot_ensemble fused --fuse_raw --monitor --save_dropout_latents --save_model"
declare -A W=( [P0l]=loso [P0u]=uniform [P0lA]=loso [P0uA]=uniform )   # teacher weights per student set
declare -A POOL=( [P0l]=train [P0u]=train [P0lA]=all [P0uA]=all )      # MDD training nuclei: benchmark 40k pool / all non-eval nuclei
declare -A ARM=( [P0l]=H4l [P0u]=H4u [P0lA]=H4L [P0uA]=H4U )            # GRN arm prefix

train() {  # train <tag> <seed> <gpu>
  local d=$HS/$1/MDD/$2
  [ -f $d/latents_all_nuclei.npz ] && return
  mkdir -p $d
  if [ ! -f $d/student.pt ]; then
    echo "$(date '+%F %T') train $1 seed $2 (gpu $3)" >> $LOG
    CUDA_VISIBLE_DEVICES=$3 $PY $BENCH/students/student_native.py $COMMON --teacher_weights ${W[$1]} --mdd_pool ${POOL[$1]} --student_seed $2 --outdir $d > $d/log_run.txt 2>&1 \
      || { echo "$(date '+%F %T') FAILED train $1 $2" >> $LOG; return 1; }
  fi
  CUDA_VISIBLE_DEVICES=$3 $PY $HERE/harness_student.py $d --device cuda >> $d/log_run.txt 2>&1 && echo "$(date '+%F %T') embedded $1 seed $2" >> $LOG
}

grn() {  # grn <arm> <tag> <seed>
  local arm=$1
  if [ -f "$GRN/$arm/units/female_ExN_Case/scompreg.pkl" ] && [ -f "$GRN/$arm/units/female_ExN_Control/scompreg.pkl" ]; then return; fi
  echo "$(date '+%F %T') grn $arm" >> $LOG
  (cd $HERE && PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES= python -u mdd_grn.py --name $arm --model harness:downstream/harness_students/$2/MDD/$3 \
    --dropout off --groups female_ExN --stages pair --n_jobs 2 > $GRN/${arm}_fExN.log 2>&1)
  echo "$(date '+%F %T') grn $arm finished (exit $?)" >> $LOG
}

## seed 0 of the LOSO set = the smoke run (the Fig. 2c rep-0 model)
if [ -f $HS/smoke_P0_loso_0/latents_all_nuclei.npz ] && [ ! -e $HS/P0l/MDD/0 ]; then mkdir -p $HS/P0l/MDD; mv $HS/smoke_P0_loso_0 $HS/P0l/MDD/0; fi

## GPU lanes train and embed the students; three CPU lanes run each GRN arm once its student is embedded
JOBS=(${JOBS_LIST:-P0l:0 P0u:0 P0l:1 P0u:1 P0l:2 P0u:2 P0l:3 P0u:3 P0l:4 P0u:4})
NGRN=${GRN_LANES:-3}
gpu_lane() {
  local g=$1; shift
  for j in "$@"; do train ${j%%:*} ${j##*:} $g; done
}
grn_lane() {
  for j in "$@"; do
    t=${j%%:*}; s=${j##*:}; arm=${ARM[$t]}$s
    until [ -f $HS/$t/MDD/$s/latents_all_nuclei.npz ]; do
      grep -q "FAILED train $t $s" $LOG 2>/dev/null && continue 2
      sleep 60
    done
    grn $arm $t $s
  done
}
n=${#GPUS[@]}
for i in $(seq 0 $((n - 1))); do
  sel=(); for k in $(seq $i $n $((${#JOBS[@]} - 1))); do sel+=(${JOBS[$k]}); done
  gpu_lane ${GPUS[$i]} "${sel[@]}" &
done
for i in $(seq 0 $((NGRN - 1))); do
  sel=(); for k in $(seq $i $NGRN $((${#JOBS[@]} - 1))); do sel+=(${JOBS[$k]}); done
  grn_lane "${sel[@]}" &
done
wait
echo "$(date '+%F %T') students and arms done" >> $LOG
SETS=${COMPARE_SETS:-loso_package=N4l0,N4l1,N4l2,N4l3,N4l4 loso_harness=H4l0,H4l1,H4l2,H4l3,H4l4 plain_harness=H4u0,H4u1,H4u2,H4u3,H4u4 plain_package=N4c0,N4c1,N4c2,N4c3,N4c4}
TAG=${COMPARE_TAG:-harness}
cd $HERE && $PY fig3e_substitute.py --sets $SETS --outdir $GRN/fig3e_substitute/compare_$TAG >> $LOG 2>&1
$PY consensus_links_vs_paired.py --k 4 --tag _${TAG}_k4 --sets $SETS > $OUTPATH/downstream/paired_grn/consensus_links_${TAG}_k4.log 2>&1
echo "$(date '+%F %T') ALLDONE" >> $LOG
