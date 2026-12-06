#!/bin/bash
# Paired-data validation, part A permutation null (Fig. S14 caption): 5 SEACells partitions x {Case, Control} of the female ExN units,
# then 200 permutations of the ATAC partners within condition per partition (part_a_permutation_null.py).
#   run_perm_null.sh [GPU list, default "1 2 3 4 5 7 8 9 1 2"]
# Outputs: $OUTPATH/downstream/paired_grn/perm_null/ (seacells/, summary.csv, summary.md, null_agreement.csv, ...); logs in logs/.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUTPATH=${OUTPATH:?set OUTPATH}
L=$OUTPATH/downstream/paired_grn/perm_null
mkdir -p $L/logs
GPUS=(${1:-1 2 3 4 5 7 8 9 1 2}); i=0
export MKL_THREADING_LAYER=GNU OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=${PY:-python}
cd "$HERE"
for s in 0 1 2 3 4; do for c in Case Control; do
  CUDA_VISIBLE_DEVICES=${GPUS[$((i % ${#GPUS[@]}))]} $PY -u part_a_permutation_null.py --stage seacells --seed $s --condition $c > $L/logs/seacells_${s}_${c}.log 2>&1 &
  i=$((i+1))
done; done
wait
n=$(ls $L/seacells/*.npz 2>/dev/null | wc -l)
[ "$n" -ne 10 ] && { echo "only $n of 10 SEACells partitions; null not started"; exit 1; }
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 $PY -u part_a_permutation_null.py --stage null --n_perm 200 > $L/logs/null.log 2>&1
echo "permutation null finished (exit $?)"
