#!/bin/bash
# extra seeds of the Fig. 4 / Fig. 5 student retrains (published regime 'pub', new regime 'new')
cd "$(dirname "$0")"
./train_student.sh dvpub1 4 Cortex_Velmeshev 25165730 9584_by_66620 10 --num_units 256 --num_layers 2 --distil_lambda 0.1 --dropout_p 0.3 --seed 1 > /dev/null 2>&1 &
./train_student.sh dvnew1 5 Cortex_Velmeshev 25165730 9584_by_66620 10 --num_units 256 --num_layers 2 --distil_lambda 0.1 --dropout_p 0 --mmd_weight 10 --mmd_sigmas 0.02 0.05 0.1 0.2 0.35 --fixed_temperatures --seed 1 > /dev/null 2>&1 &
./train_student.sh dvpub2 8 Cortex_Velmeshev 25165730 9584_by_66620 10 --num_units 256 --num_layers 2 --distil_lambda 0.1 --dropout_p 0.3 --seed 2 > /dev/null 2>&1 &
./train_student.sh dvnew2 9 Cortex_Velmeshev 25165730 9584_by_66620 10 --num_units 256 --num_layers 2 --distil_lambda 0.1 --dropout_p 0 --mmd_weight 10 --mmd_sigmas 0.02 0.05 0.1 0.2 0.35 --fixed_temperatures --seed 2 > /dev/null 2>&1 &
wait
./train_student.sh dmpub1 4 MDD 04163347 6816_by_55284 100 --source_dataset PFC_Zhu --mdd_exn_only --seed 1 > /dev/null 2>&1 &
./train_student.sh dmnew1 5 MDD 04163347 6816_by_55284 100 --source_dataset PFC_Zhu --mdd_exn_only --dropout_p 0 --mmd_weight 10 --mmd_sigmas 0.02 0.05 0.1 0.2 0.35 --fixed_temperatures --seed 1 > /dev/null 2>&1 &
./train_student.sh dmpub2 8 MDD 04163347 6816_by_55284 100 --source_dataset PFC_Zhu --mdd_exn_only --seed 2 > /dev/null 2>&1 &
./train_student.sh dmnew2 9 MDD 04163347 6816_by_55284 100 --source_dataset PFC_Zhu --mdd_exn_only --dropout_p 0 --mmd_weight 10 --mmd_sigmas 0.02 0.05 0.1 0.2 0.35 --fixed_temperatures --seed 2 > /dev/null 2>&1 &
wait
