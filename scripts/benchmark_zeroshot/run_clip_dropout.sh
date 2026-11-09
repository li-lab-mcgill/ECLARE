#!/bin/bash
## CLIP with dropout active at inference (user request 2026-11-09), for comparison with the KD-CLIP / ECLARE students:
##   paired targets: the 36 harness CLIP teachers (identical to Fig. 2a CLIP) re-embedded -> clip_dropout_nat<ID>/<T>/<S>/<rep>
##   MDD: published CLIP models re-embedded -> pub_clip_dropout_nat<ID>/MDD/<S>/<rep>; harness CLIP retrained (--inference_dropout)
##        -> clip_dropout_nat<ID>/MDD/<S>/<rep>. All scored with evaluate_latents.py --native.
ID=08111004; B=/home/mcb/users/dmannk/scMultiCLIP/ECLARE/scripts/benchmark_zeroshot
export OUTPATH=/home/mcb/users/dmannk/scMultiCLIP/outputs DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data ZS_INPUTS=/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=$HOME/.conda/envs/eclare_env/bin/python; O=$OUTPATH; DS="DLPFC_Anderson Midbrain_Adams DLPFC_Ma PFC_Zhu"
evaluate() { [ -f $1/done ] || JAX_PLATFORMS=cpu $PY $B/evaluate_latents.py --leaf $1 --method $2 --native > $1/log_eval.txt 2>&1; }
## MDD, harness CLIP retrained (GPU), 2 at a time on GPUs given as $1
train_mdd() { S=$1; r=$2; g=$3; L=$O/clip_dropout_nat$ID/MDD/$S/$r; mkdir -p $L
  [ -f $L/latents_target_eval.npz ] || CUDA_VISIBLE_DEVICES=$g $PY $B/clip/clip_zs.py --source $S --target MDD --rep $r --outdir $L --inference_dropout > $L/log_run.txt 2>&1
  evaluate $L clip_dropout; }
export -f train_mdd evaluate; export B PY O ID
GPUS=(${1:-1 2})
(i=0; for S in $DS; do for r in 0 1 2; do echo "$S $r ${GPUS[$((i % ${#GPUS[@]}))]}"; i=$((i+1)); done; done) | xargs -P ${#GPUS[@]} -L 1 bash -c 'train_mdd $0 $1 $2' &
## paired targets (CPU): re-embed teachers, then score
CUDA_VISIBLE_DEVICES= $PY $B/clip/clip_dropout_rescore.py --teacher_dir $O/clip_teacher_nat$ID --outroot $O/clip_dropout_nat$ID
for L in $O/clip_dropout_nat$ID/{DLPFC_Anderson,Midbrain_Adams,DLPFC_Ma,PFC_Zhu}/*/*; do evaluate $L clip_dropout; done
## MDD, published CLIP re-embedded with dropout (CPU)
for S in $DS; do for r in 0 1 2; do L=$O/pub_clip_dropout_nat$ID/MDD/$S/$r; mkdir -p $L
  [ -f $L/latents_target_eval.npz ] || CUDA_VISIBLE_DEVICES= $PY $B/mdd/reembed_published_mdd.py --model clip --source $S --rep $r --outdir $L --inference_dropout > $L/log_run.txt 2>&1
  evaluate $L pub_clip_dropout; done; done
wait
echo "clip dropout: all done $(date)"
