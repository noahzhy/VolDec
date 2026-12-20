#!/bin/bash
# GPU 0 chain: budget-matched color-drop ablation, then unseen-40-cluster generalization runs
PY=/datadrive/haoyu/VolDec/.venv/bin/python
S=/datadrive/haoyu/VolDec/scripts/train_voldec_1k.py
L=/datadrive/haoyu/VolDec/logs/1k
DL=1797734100
COMMON="--device cuda:0 --deadline-epoch $DL"
$PY -u $S --run-name voldec_1k_cd_matched --mode voldec --scenario seen --epochs 16 --batches-per-epoch 100 --clusters-per-batch 12 $COMMON > $L/voldec_1k_cd_matched.log 2>&1
UN="--scenario unseen40 --epochs 10 --batches-per-epoch 80 --clusters-per-batch 10"
$PY -u $S --run-name unseen1k_b3_single --mode b3_single $UN $COMMON > $L/unseen1k_b3_single.log 2>&1
$PY -u $S --run-name unseen1k_b3p_forced_resize --mode b3_forced_resize $UN $COMMON > $L/unseen1k_b3p_forced_resize.log 2>&1
$PY -u $S --run-name unseen1k_voldec_nocd --mode voldec --no-color-drop $UN $COMMON > $L/unseen1k_voldec_nocd.log 2>&1
echo CHAIN0_DONE > $L/chain0.done
