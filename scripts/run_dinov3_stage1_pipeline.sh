#!/usr/bin/env bash
set -euo pipefail

cd /datadrive/haoyu/VolDec
export CUDA_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=4

PY=/datadrive/haoyu/VolDec/.venv/bin/python
TORCHRUN=/datadrive/haoyu/VolDec/.venv/bin/torchrun
RP2K_DIR="$(cat /datadrive/haoyu/VolDec/data/public_twin/rp2k_path.txt)"
CKPT_BEST=/datadrive/haoyu/VolDec/results/omnisku120k_dinov3/checkpoints/stage1_dinov3_best.pt

RESUME_ARGS=()
if [[ -f "${CKPT_BEST}" ]]; then
  echo "=== [Stage 1 DINOv3-L/16-384] Found ${CKPT_BEST}, resuming training ==="
  RESUME_ARGS=(--resume "${CKPT_BEST}")
else
  echo "=== [Stage 1 DINOv3-L/16-384] Starting fresh 3-epoch DDP training ==="
fi

"${TORCHRUN}" --nproc_per_node=2 --master_port=29518 \
  scripts/stage1_pretrain_dinov3_ddp.py \
  --data-dir /datadrive/haoyu/VolDec/data/omnisku120k \
  --backbone /datadrive/haoyu/VolDec/models/dinov3-vitl16-pretrain \
  --out-dir /datadrive/haoyu/VolDec/results/omnisku120k_dinov3/checkpoints \
  --metrics-dir /datadrive/haoyu/VolDec/results/omnisku120k_dinov3/metrics \
  --split-layer 12 \
  --epochs 3 \
  --pairs-per-gpu 96 \
  --gradcache-chunk 48 \
  --eval-batch-size 96 \
  --num-workers 8 \
  --lr-backbone 4e-5 \
  --lr-norm 1e-4 \
  --weight-decay 0.01 \
  --warmup-frac 0.05 \
  --temperature 0.05 \
  --triplet-margin 0.25 \
  --triplet-weight 0.5 \
  --photo-aug-prob 0.5 \
  --seed 42 \
  "${RESUME_ARGS[@]}"

echo "=== [Stage 1 DINOv3-L/16-384] Launching Dual-Benchmark Eval (OmniSKU-120K + RP2K) ==="
"${PY}" scripts/eval_dinov3_stage1_all.py \
  --rp2k-dir "${RP2K_DIR}" \
  --dinov3-s1-ckpt "${CKPT_BEST}" \
  --out-json /datadrive/haoyu/VolDec/results/omnisku120k_dinov3/metrics/dinov3_stage1_dual_eval.json \
  --out-md /datadrive/haoyu/VolDec/results/DINOV3_STAGE1_BENCHMARK_REPORT.md \
  --batch-size 64

echo "=== [Stage 1 DINOv3-L/16-384] PIPELINE COMPLETE ==="
