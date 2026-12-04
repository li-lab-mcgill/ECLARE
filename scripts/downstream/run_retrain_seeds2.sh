#!/bin/bash
# Velmeshev retrains, two at a time (each loads the full 709k-nucleus RNA file, ~75 GB):
# published regime with the Sept 2025 teacher-weight temperature (dvpubw*), and the third new-regime seed (dvnew2)
cd "$(dirname "$0")"
# (started directly)
./train_student.sh dvpubw0 4 Cortex_Velmeshev 25165730 9584_by_66620 10 --num_units 256 --num_layers 2 --distil_lambda 0.1 --dropout_p 0.3 --seed 0 --hparams_json hparams/fig4_published_2025-09.json > /dev/null 2>&1 &
./train_student.sh dvpubw1 5 Cortex_Velmeshev 25165730 9584_by_66620 10 --num_units 256 --num_layers 2 --distil_lambda 0.1 --dropout_p 0.3 --seed 1 --hparams_json hparams/fig4_published_2025-09.json > /dev/null 2>&1 &
wait
./train_student.sh dvpubw2 4 Cortex_Velmeshev 25165730 9584_by_66620 10 --num_units 256 --num_layers 2 --distil_lambda 0.1 --dropout_p 0.3 --seed 2 --hparams_json hparams/fig4_published_2025-09.json > /dev/null 2>&1 &
./train_student.sh dvnew2 5 Cortex_Velmeshev 25165730 9584_by_66620 10 --num_units 256 --num_layers 2 --distil_lambda 0.1 --dropout_p 0 --mmd_weight 10 --mmd_sigmas 0.02 0.05 0.1 0.2 0.35 --fixed_temperatures --seed 2 > /dev/null 2>&1 &
wait
