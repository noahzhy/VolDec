#!/usr/bin/env bash
set -euo pipefail

ROOT="/datadrive/haoyu/VolDec"
PY="${ROOT}/.venv/bin/python"
TORCHRUN="${ROOT}/.venv/bin/torchrun"
DATA_DIR="${ROOT}/data/omnisku120k"
BACKBONE="${ROOT}/models/siglip2-base-patch16-384"
OUT_ROOT="${ROOT}/results/omnisku120k_siglip2_base"
CKPT_ROOT="${OUT_ROOT}/checkpoints"
METRICS_DIR="${OUT_ROOT}/metrics"
LOG_DIR="${ROOT}/logs/omnisku120k_siglip2_base"

mkdir -p "${CKPT_ROOT}/s1_tight" "${CKPT_ROOT}/s1_tight_aug" "${CKPT_ROOT}/stage2" "${METRICS_DIR}" "${LOG_DIR}"
cd "${ROOT}"

export PYTHONUNBUFFERED=1
export NCCL_DEBUG=WARN
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MALLOC_ARENA_MAX=2

echo "================================================================"
echo "[Resume SigLIP2-Base 56K] START $(date '+%Y-%m-%d %H:%M:%S')"
echo "[Resume] Waiting for surviving s1_baseline PIDs 2164438 / 2164439..."
echo "================================================================"

while kill -0 2164438 2>/dev/null || kill -0 2164439 2>/dev/null; do
  sleep 60
done

# Give GPU memory a few seconds to release
sleep 10
echo "[Resume] s1_baseline exited at $(date '+%Y-%m-%d %H:%M:%S')"
tail -n 8 "${LOG_DIR}/s1_baseline.log" || true

# Verify s1_baseline finished epoch 3
"${PY}" -c "
import json
d = json.loads(open('${METRICS_DIR}/s1_baseline/stage1_history.json').read())
eps = [x['epoch'] for x in d['history']]
print('[Resume] s1_baseline finished epochs:', eps, 'best R@1:', d['best_val_seen_r1'])
assert 3 in eps, f's1_baseline did not finish epoch 3: {eps}'
"

# --- [1b/7] Eval Zero-Shot Base-384 (raw) + s1_baseline ---
echo "[1b/7] Evaluating Zero-Shot Base-384 (raw) + s1_baseline..."
"${PY}" -u scripts/eval_omnisku120k_suite.py \
  --data-dir "${DATA_DIR}" \
  --backbone "${BACKBONE}" \
  --stage1-ckpt "${CKPT_ROOT}/s1_baseline/stage1_best.pt" \
  --out-json "${METRICS_DIR}/eval_s1_baseline.json" \
  --skip-stage2 \
  --error-attribution \
  > "${LOG_DIR}/eval_s1_baseline.log" 2>&1
echo "[1b/7] eval_s1_baseline done at $(date '+%Y-%m-%d %H:%M:%S')"

# --- [2/7] Stage 1 Run 2: s1_tight (+tight_crop_catalog) ---
echo "[2/7] Training s1_tight (+tight_crop_catalog pad=0.03)..."
"${TORCHRUN}" --nproc_per_node=2 --master_port=29522 scripts/stage1_pretrain_ddp.py \
  --data-dir "${DATA_DIR}" \
  --backbone "${BACKBONE}" \
  --out-dir "${CKPT_ROOT}/s1_tight" \
  --metrics-dir "${METRICS_DIR}/s1_tight" \
  --split-layer 6 \
  --epochs 3 \
  --pairs-per-gpu 96 \
  --gradcache-chunk 96 \
  --num-workers 8 \
  --lr-backbone 4e-5 \
  --lr-head 1e-4 \
  --tight-crop-catalog \
  --tight-crop-pad-frac 0.03 \
  > "${LOG_DIR}/s1_tight.log" 2>&1
echo "[2/7] s1_tight done at $(date '+%Y-%m-%d %H:%M:%S')"

echo "[2b/7] Evaluating Zero-Shot Base-384 (+tight_crop_catalog) + s1_tight (+postproc +attribution)..."
"${PY}" -u scripts/eval_omnisku120k_suite.py \
  --data-dir "${DATA_DIR}" \
  --backbone "${BACKBONE}" \
  --stage1-ckpt "${CKPT_ROOT}/s1_tight/stage1_best.pt" \
  --out-json "${METRICS_DIR}/eval_s1_tight.json" \
  --skip-stage2 \
  --tight-crop-catalog \
  --tight-crop-pad-frac 0.03 \
  --postproc-suite \
  --error-attribution \
  > "${LOG_DIR}/eval_s1_tight.log" 2>&1
echo "[2b/7] eval_s1_tight done at $(date '+%Y-%m-%d %H:%M:%S')"

# --- [3/7] Stage 1 Run 3: s1_tight_aug (+tight_crop_catalog +rot90 0.08 +wide_crop 0.15) ---
echo "[3/7] Training s1_tight_aug (+tight_crop_catalog +rot90=0.08 +wide_crop=0.15)..."
"${TORCHRUN}" --nproc_per_node=2 --master_port=29523 scripts/stage1_pretrain_ddp.py \
  --data-dir "${DATA_DIR}" \
  --backbone "${BACKBONE}" \
  --out-dir "${CKPT_ROOT}/s1_tight_aug" \
  --metrics-dir "${METRICS_DIR}/s1_tight_aug" \
  --split-layer 6 \
  --epochs 3 \
  --pairs-per-gpu 96 \
  --gradcache-chunk 96 \
  --num-workers 8 \
  --lr-backbone 4e-5 \
  --lr-head 1e-4 \
  --tight-crop-catalog \
  --tight-crop-pad-frac 0.03 \
  --rot90-prob 0.08 \
  --wide-crop-prob 0.15 \
  > "${LOG_DIR}/s1_tight_aug.log" 2>&1
echo "[3/7] s1_tight_aug done at $(date '+%Y-%m-%d %H:%M:%S')"

echo "[3b/7] Evaluating s1_tight_aug (+postproc +attribution)..."
"${PY}" -u scripts/eval_omnisku120k_suite.py \
  --data-dir "${DATA_DIR}" \
  --backbone "${BACKBONE}" \
  --stage1-ckpt "${CKPT_ROOT}/s1_tight_aug/stage1_best.pt" \
  --out-json "${METRICS_DIR}/eval_s1_tight_aug.json" \
  --skip-stage2 \
  --skip-zeroshot \
  --tight-crop-catalog \
  --tight-crop-pad-frac 0.03 \
  --postproc-suite \
  --error-attribution \
  > "${LOG_DIR}/eval_s1_tight_aug.log" 2>&1
echo "[3b/7] eval_s1_tight_aug done at $(date '+%Y-%m-%d %H:%M:%S')"

# --- [4/7] Select winning Stage 1 checkpoint (strictly by val_seen R@1) ---
WIN_NAME=$("${PY}" -c "
import json
t = json.loads(open('${METRICS_DIR}/eval_s1_tight.json').read())['stage1']['val_seen']['overall']['R@1']
a = json.loads(open('${METRICS_DIR}/eval_s1_tight_aug.json').read())['stage1']['val_seen']['overall']['R@1']
print('s1_tight_aug' if a >= t else 's1_tight')
")
S1_WIN="${CKPT_ROOT}/${WIN_NAME}/stage1_best.pt"
echo "[4/7] Winning Stage 1 checkpoint (by val_seen R@1): ${WIN_NAME} -> ${S1_WIN}"

# --- [5/7] Stage 2 Prep for Base-384 (refresh spec_boxes + 768-d text cache + causal boxes) ---
echo "[5/7] Refreshing spec_boxes for replaced SKUs + Base-384 768-d text cache + causal boxes..."
CUDA_VISIBLE_DEVICES="" "${PY}" -u scripts/omnisku/refresh_spec_boxes_for_replaced.py \
  > "${LOG_DIR}/refresh_spec_boxes.log" 2>&1

"${PY}" -u scripts/cache_stage2_text_embeds.py \
  --data-dir "${DATA_DIR}" \
  --backbone "${BACKBONE}" \
  --out "${DATA_DIR}/stage2_text_embeds_base.pt" \
  --device auto \
  --batch-size 256 \
  > "${LOG_DIR}/cache_stage2_text_embeds_base.log" 2>&1

"${PY}" -u scripts/extract_flavor_boxes_and_merge.py \
  --data-dir "${DATA_DIR}" \
  --backbone "${BACKBONE}" \
  --spec-cache "${DATA_DIR}/spec_boxes_cache_refreshed.json" \
  --out "${DATA_DIR}/causal_boxes_catalog_base.json" \
  --device auto \
  --batch-size 128 \
  --num-workers 8 \
  > "${LOG_DIR}/extract_flavor_boxes_base.log" 2>&1
echo "[5/7] Stage 2 prep done at $(date '+%Y-%m-%d %H:%M:%S')"

# --- [6/7] Stage 2 VolDec-V4 CF-Lite DDP (Base-384) ---
echo "[6/7] Training Stage 2 VolDec-V4 CF-Lite on ${WIN_NAME}..."
"${TORCHRUN}" --nproc_per_node=2 --master_port=29524 scripts/train_voldec_v4.py \
  --run-name omnisku120k_base_cflite \
  --omnisku-dir "${DATA_DIR}" \
  --stage1-ckpt "${S1_WIN}" \
  --causal-boxes-json "${DATA_DIR}/causal_boxes_catalog_base.json" \
  --text-embeds-pt "${DATA_DIR}/stage2_text_embeds_base.pt" \
  --omnisku-out-dir "${CKPT_ROOT}/stage2" \
  --omnisku-metrics-dir "${METRICS_DIR}/stage2" \
  --backbone-type siglip2 \
  --backbone "${BACKBONE}" \
  --lora-last-n 6 \
  --branch-lora \
  --branch-lora-rank 8 \
  --ar-alpha 0.10 \
  --homog-max-warp 0.12 \
  --tight-crop-pad-frac 0.03 \
  --rot90-prob 0.08 \
  --wide-crop-prob 0.15 \
  --cf-prob 0.5 \
  --cf-spec-only \
  --causal-jepa \
  --dual-gran-siglip \
  --flavor-hue-protect \
  --lambda-cf-vol 1.5 \
  --lambda-cf-ser 0.0 \
  --beta-decorr 1.5 \
  --lambda-replay 0.15 \
  --lambda-jepa 0.5 \
  --lambda-siglip 0.4 \
  --lr-head 3e-4 \
  --lr-lora 1.5e-4 \
  --lora-weight-decay 0.01 \
  --twin-skus-per-gpu 12 \
  --easy-skus-per-gpu 4 \
  --skus-per-cluster 3 \
  --batches-per-epoch 1200 \
  --epochs 12 \
  --patience 3 \
  --monitor-queries 8000 \
  --monitor-gallery-min 12000 \
  --num-workers 6 \
  > "${LOG_DIR}/stage2_ddp.log" 2>&1
echo "[6/7] Stage 2 done at $(date '+%Y-%m-%d %H:%M:%S')"

# --- [7/7] Full Unified Evaluation (Stage 1 + Stage 2 + Hybrid + PostProc + Attribution + Stress + Audit) ---
echo "[7/7] Running full evaluation on ${WIN_NAME} + stage2_best.pt..."
"${PY}" -u scripts/eval_omnisku120k_suite.py \
  --data-dir "${DATA_DIR}" \
  --backbone "${BACKBONE}" \
  --stage1-ckpt "${S1_WIN}" \
  --stage2-ckpt "${CKPT_ROOT}/stage2/stage2_best.pt" \
  --out-json "${METRICS_DIR}/eval_full_base_suite.json" \
  --out-md "${OUT_ROOT}/EVAL_FULL_BASE_AUTO.md" \
  --skip-zeroshot \
  --tight-crop-catalog \
  --tight-crop-pad-frac 0.03 \
  --eval-hybrid \
  --postproc-suite \
  --error-attribution \
  > "${LOG_DIR}/eval_full_base_suite.log" 2>&1

echo "================================================================"
echo "[Resume SigLIP2-Base 56K] ALL STAGES COMPLETE $(date '+%Y-%m-%d %H:%M:%S')"
echo "Winning Stage 1: ${WIN_NAME}"
echo "================================================================"
