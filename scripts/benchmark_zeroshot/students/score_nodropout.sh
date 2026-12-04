#!/bin/bash
## Score the dropout-off latents saved next to the dropout-on student latents (latents_target_eval_nodropout.npz):
##   <m>_nat<ID>/<T>/<S>/<rep>/latents_target_eval_nodropout.npz -> <m>_nodropout_nat<ID>/<T>/<S>/<rep>/latents_target_eval.npz, scored --native
## (user question 2026-11-09: students with dropout off at inference). CPU only, P jobs in parallel.
ID=${ID:-08111004}; P=${P:-12}; B=/home/mcb/users/dmannk/scMultiCLIP/ECLARE/scripts/benchmark_zeroshot
export OUTPATH=/home/mcb/users/dmannk/scMultiCLIP/outputs ZS_INPUTS=/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
PY=$HOME/.conda/envs/eclare_env/bin/python; O=$OUTPATH
for m in ${@:-kdclip eclare pub_kdclip pub_eclare}; do
  for f in $O/${m}_nat$ID/*/*/*/latents_target_eval_nodropout.npz; do
    L=$(dirname $f); rel=${L#$O/${m}_nat$ID/}; N=$O/${m}_nodropout_nat$ID/$rel; mkdir -p $N
    [ -f $N/latents_target_eval.npz ] || cp $f $N/latents_target_eval.npz
    [ -f $N/done ] || echo "$N ${m}_nodropout"
  done
done | xargs -P $P -L 1 bash -c "$PY $B/evaluate_latents.py --leaf \$0 --method \$1 --native > \$0/log_eval.txt 2>&1 && tail -n 1 \$0/log_eval.txt"
echo "score_nodropout: done $(date)"
