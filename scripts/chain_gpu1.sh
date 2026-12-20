#!/bin/bash
# GPU 1 chain: 1-shot cold-start runs, then unseen-40 + diffusion
PY=/datadrive/haoyu/VolDec/.venv/bin/python
S=/datadrive/haoyu/VolDec/scripts/train_voldec_1k.py
L=/datadrive/haoyu/VolDec/logs/1k
DIFF=/datadrive/haoyu/VolDec/data/mvp1000/diffusion_ft
DL=1797734100
COMMON="--device cuda:1 --deadline-epoch $DL"
OS="--scenario oneshot --epochs 10 --batches-per-epoch 80 --clusters-per-batch 10"
$PY -u $S --run-name cs1_1k_b3_single --mode b3_single $OS $COMMON > $L/cs1_1k_b3_single.log 2>&1
$PY -u $S --run-name cs1_1k_b3p_forced_resize --mode b3_forced_resize $OS $COMMON > $L/cs1_1k_b3p_forced_resize.log 2>&1
$PY -u $S --run-name cs1_1k_voldec_nocd --mode voldec --no-color-drop $OS $COMMON > $L/cs1_1k_voldec_nocd.log 2>&1
$PY -u $S --run-name cs1_1k_voldec_nocd_diff --mode voldec --no-color-drop $OS --diff-dir $DIFF --diff-max-per-sku 4 $COMMON > $L/cs1_1k_voldec_nocd_diff.log 2>&1
UN="--scenario unseen40 --epochs 10 --batches-per-epoch 80 --clusters-per-batch 10"
$PY -u $S --run-name unseen1k_voldec_nocd_diff --mode voldec --no-color-drop $UN --diff-dir $DIFF --diff-max-per-sku 4 $COMMON > $L/unseen1k_voldec_nocd_diff.log 2>&1
echo CHAIN1_DONE > $L/chain1.done
