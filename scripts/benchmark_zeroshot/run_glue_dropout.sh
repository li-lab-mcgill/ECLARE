#!/bin/bash
## GLUE with encoder dropout active at inference (user question 2026-11-09), pilot: DLPFC_Anderson and MDD, replicates 0-2, one GPU each.
## Each model is encoded both ways: glue_dropout_nat<ID> (dropout on) and glue_nodropout_nat<ID> (same model, dropout off), both scored.
ID=08111004; B=/home/mcb/users/dmannk/scMultiCLIP/ECLARE/scripts/benchmark_zeroshot
export OUTPATH=/home/mcb/users/dmannk/scMultiCLIP/outputs DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data ZS_INPUTS=/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_DEVICE_ORDER=PCI_BUS_ID
GPY=$HOME/.conda/envs/glue_env/bin/python; PY=$HOME/.conda/envs/eclare_env/bin/python; O=$OUTPATH
run() { T=$1; r=$2; g=$3; L=$O/glue_dropout_nat$ID/$T/none/$r; L0=$O/glue_nodropout_nat$ID/$T/none/$r; mkdir -p $L $L0
  [ -f $L/latents_target_eval.npz ] || CUDA_VISIBLE_DEVICES=$g $GPY $B/glue/glue_native.py --target $T --rep $r --outdir $L --inference_dropout > $L/log_run.txt 2>&1 || { echo "FAILED $T $r"; return; }
  cp $L/latents_target_eval_nodropout.npz $L0/latents_target_eval.npz
  for x in "$L glue_dropout" "$L0 glue_nodropout"; do set -- $x; [ -f $1/done ] || JAX_PLATFORMS=cpu $PY $B/evaluate_latents.py --leaf $1 --method $2 --native > $1/log_eval.txt 2>&1; done
  echo "done $T $r $(date +%H:%M)"; }
export -f run; export B GPY PY O ID
printf "DLPFC_Anderson 0 1\nDLPFC_Anderson 1 2\nDLPFC_Anderson 2 3\nMDD 0 4\nMDD 1 5\nMDD 2 7\n" | xargs -P 6 -L 1 bash -c 'run $0 $1 $2'
echo "glue dropout: all done $(date)"
