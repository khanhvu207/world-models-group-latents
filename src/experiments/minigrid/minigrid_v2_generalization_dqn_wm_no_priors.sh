#!/bin/bash

SIZE=3
HIDDEN_DIM=32
MAX_STEPS=50000
BATCH_SIZE=64
ENCODER_LR=1e-4
TRANSITION_LR=1e-4
MOMENTUM=0.9
WEIGHT_DECAY=0
PCT_DISABLE=0.2
GAMMA=0.97
DQN_STEPS=10000
Q_LR=1e-3
LOG_DIR=logs/minigrid_v2_dqn_pct20/5_seeds_no_priors

python3 minigrid_v2_generalization_dqn_wm_no_priors.py --size $SIZE --seed 42 --batch_size $BATCH_SIZE --max_steps $MAX_STEPS --hidden_dim $HIDDEN_DIM --encoder_lr $ENCODER_LR --transition_lr $TRANSITION_LR --momentum $MOMENTUM --weight_decay $WEIGHT_DECAY --log_dir $LOG_DIR --pct_transitions_disabled $PCT_DISABLE --gamma $GAMMA --dqn_steps $DQN_STEPS --q_lr $Q_LR
python3 minigrid_v2_generalization_dqn_wm_no_priors.py --size $SIZE --seed 21 --batch_size $BATCH_SIZE --max_steps $MAX_STEPS --hidden_dim $HIDDEN_DIM --encoder_lr $ENCODER_LR --transition_lr $TRANSITION_LR --momentum $MOMENTUM --weight_decay $WEIGHT_DECAY --log_dir $LOG_DIR --pct_transitions_disabled $PCT_DISABLE --gamma $GAMMA --dqn_steps $DQN_STEPS --q_lr $Q_LR
python3 minigrid_v2_generalization_dqn_wm_no_priors.py --size $SIZE --seed 3 --batch_size $BATCH_SIZE --max_steps $MAX_STEPS --hidden_dim $HIDDEN_DIM --encoder_lr $ENCODER_LR --transition_lr $TRANSITION_LR --momentum $MOMENTUM --weight_decay $WEIGHT_DECAY --log_dir $LOG_DIR --pct_transitions_disabled $PCT_DISABLE --gamma $GAMMA --dqn_steps $DQN_STEPS --q_lr $Q_LR
python3 minigrid_v2_generalization_dqn_wm_no_priors.py --size $SIZE --seed 23 --batch_size $BATCH_SIZE --max_steps $MAX_STEPS --hidden_dim $HIDDEN_DIM --encoder_lr $ENCODER_LR --transition_lr $TRANSITION_LR --momentum $MOMENTUM --weight_decay $WEIGHT_DECAY --log_dir $LOG_DIR --pct_transitions_disabled $PCT_DISABLE --gamma $GAMMA --dqn_steps $DQN_STEPS --q_lr $Q_LR
python3 minigrid_v2_generalization_dqn_wm_no_priors.py --size $SIZE --seed 1 --batch_size $BATCH_SIZE --max_steps $MAX_STEPS --hidden_dim $HIDDEN_DIM --encoder_lr $ENCODER_LR --transition_lr $TRANSITION_LR --momentum $MOMENTUM --weight_decay $WEIGHT_DECAY --log_dir $LOG_DIR --pct_transitions_disabled $PCT_DISABLE --gamma $GAMMA --dqn_steps $DQN_STEPS --q_lr $Q_LR
 