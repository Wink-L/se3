#!/usr/bin/bash

task=(stack_d1 coffee_d2 hammer_cleanup_d1 nut_assembly_d0 stack_three_d1 square_d2 mug_cleanup_d1 coffee_preparation_d1)
# task=(stack_d1 threading_d2 coffee_d2 hammer_cleanup_d1 nut_assembly_d0 stack_three_d1 square_d2)

n_runs=${#task[@]}


mkdir -p ./logs_E3Flow

export WANDB_BASE_URL='https://api.bandw.top'
export WANDB_API_KEY='YOUR WANDB_API_KEY'

n_demo=100
seed=0
echo "Training with ${n_demo} demos and seed ${seed}."
# ours
for ((i=0; i<n_runs; i++));
do
  echo "Starting training ${task[$i]}."
  nohup python train.py --config-name=e3flow \
  task_name=${task[$i]} training.device=cuda:${i} \
  n_demo=${n_demo} \
  training.seed=${seed} \
  logging.project=logs_ours \
  logging.name=$(date '+%m%d_%H%M')_E3Flow_${task[$i]}_${n_demo}_${seed} \
  > ./logs_ours/$(date '+%m%d_%H%M')_E3Flow_${task[$i]}_${seed}_train.txt 2>&1 & sleep 1m
done

wait
