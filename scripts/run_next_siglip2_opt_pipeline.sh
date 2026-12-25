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
BLUR_JSON="${DATA_DIR}/stage2_train_blur_scores.json"

mkdir -p \
  "${CKPT_ROOT}/s1_tight_degrade_aug" \
  "${CKPT_ROOT}/stage2_unfiltered" \
  "${CKPT_ROOT}/stage2_blur_filtered" \
  "${METRICS_DIR}/s1_tight_degrade_aug" \
  "${METRICS_DIR}/stage2_unfiltered" \
  "${METRICS_DIR}/stage2_blur_filtered" \
  "${LOG_DIR}"
cd "${ROOT}"

export PYTHONUNBUFFERED=1
export NCCL_DEBUG=WARN
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MALLOC_ARENA_MAX=2

echo "================================================================"
echo "[Next-Opt SigLIP2-Base Pipeline] START $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================"

test -f "${CKPT_ROOT}/s1_baseline/stage1_best.pt"
test -f "${CKPT_ROOT}/s1_tight/stage1_best.pt"
test -f "${METRICS_DIR}/eval_s1_tight.json"
test -f "${BLUR_JSON}"

# --- [1/6] RP2K Zero-Shot Cross-Dataset Baselines for s1_baseline & s1_tight ---
echo "[1/6] Evaluating RP2K baselines (s1_baseline & s1_tight)..."
"${PY}" -u scripts/eval_omnisku120k_suite.py \
  --backbone "${BACKBONE}" \
  --stage1-ckpt "${CKPT_ROOT}/s1_baseline/stage1_best.pt" \
  --out-json "${METRICS_DIR}/eval_rp2k_s1_baseline.json" \
  --only-rp2k --skip-stage2 \
  > "${LOG_DIR}/eval_rp2k_s1_baseline.log" 2>&1

"${PY}" -u scripts/eval_omnisku120k_suite.py \
  --backbone "${BACKBONE}" \
  --stage1-ckpt "${CKPT_ROOT}/s1_tight/stage1_best.pt" \
  --out-json "${METRICS_DIR}/eval_rp2k_s1_tight.json" \
  --only-rp2k --skip-stage2 \
  > "${LOG_DIR}/eval_rp2k_s1_tight.log" 2>&1
echo "[1/6] RP2K baselines done at $(date '+%Y-%m-%d %H:%M:%S')"

# --- [2/6] Stage 1 Run 3: s1_tight_degrade_aug (+tight_crop +real_degrade=0.35 +rot90=0.08 +wide_crop=0.15) ---
echo "[2/6] Training s1_tight_degrade_aug..."
"${TORCHRUN}" --nproc_per_node=2 --master_port=29531 scripts/stage1_pretrain_ddp.py \
  --data-dir "${DATA_DIR}" \
  --backbone "${BACKBONE}" \
  --out-dir "${CKPT_ROOT}/s1_tight_degrade_aug" \
  --metrics-dir "${METRICS_DIR}/s1_tight_degrade_aug" \
  --split-layer 6 \
  --epochs 3 \
  --pairs-per-gpu 96 \
  --gradcache-chunk 96 \
  --num-workers 8 \
  --lr-backbone 4e-5 \
  --lr-head 1e-4 \
  --tight-crop-catalog \
  --tight-crop-pad-frac 0.03 \
  --real-degrade-prob 0.35 \
  --rot90-prob 0.08 \
  --wide-crop-prob 0.15 \
  > "${LOG_DIR}/s1_tight_degrade_aug.log" 2>&1
echo "[2/6] s1_tight_degrade_aug train done at $(date '+%Y-%m-%d %H:%M:%S')"

# --- [2b/6] Full Stage 1 Eval + PostProc + 3-way Attribution + RP2K ---
echo "[2b/6] Evaluating s1_tight_degrade_aug (OmniSKU + PostProc + Attribution + RP2K)..."
"${PY}" -u scripts/eval_omnisku120k_suite.py \
  --data-dir "${DATA_DIR}" \
  --backbone "${BACKBONE}" \
  --stage1-ckpt "${CKPT_ROOT}/s1_tight_degrade_aug/stage1_best.pt" \
  --out-json "${METRICS_DIR}/eval_s1_tight_degrade_aug.json" \
  --skip-stage2 \
  --skip-zeroshot \
  --tight-crop-catalog \
  --tight-crop-pad-frac 0.03 \
  --postproc-suite \
  --error-attribution \
  --eval-rp2k \
  > "${LOG_DIR}/eval_s1_tight_degrade_aug.log" 2>&1
echo "[2b/6] eval_s1_tight_degrade_aug done at $(date '+%Y-%m-%d %H:%M:%S')"

# Log val_seen delta vs s1_tight (sanity check)
"${PY}" -c "
import json
t = json.loads(open('${METRICS_DIR}/eval_s1_tight.json').read())['stage1']['val_seen']['overall']['R@1']
d = json.loads(open('${METRICS_DIR}/eval_s1_tight_degrade_aug.json').read())['stage1']['val_seen']['overall']['R@1']
diff = d - t
print(f'[Sanity] val_seen R@1: s1_tight={t:.2f}% -> s1_tight_degrade_aug={d:.2f}% ({diff:+.2f} pp)')
if diff < -3.0:
    print(f'[WARNING] s1_tight_degrade_aug dropped >3 pp on val_seen ({diff:+.2f} pp)!')
"

S1_FOR_S2="${CKPT_ROOT}/s1_tight_degrade_aug/stage1_best.pt"

# --- [3/6] Stage 2 Prep (on cleaned catalog) ---
echo "[3/6] Stage 2 prep (refresh spec_boxes, Base-384 text embeds, causal boxes)..."
if [ ! -f "${DATA_DIR}/spec_boxes_cache_refreshed.json" ]; then
  CUDA_VISIBLE_DEVICES="" "${PY}" -u scripts/omnisku/refresh_spec_boxes_for_replaced.py \
    > "${LOG_DIR}/refresh_spec_boxes.log" 2>&1
fi

if [ ! -f "${DATA_DIR}/stage2_text_embeds_base.pt" ]; then
  "${PY}" -u scripts/cache_stage2_text_embeds.py \
    --data-dir "${DATA_DIR}" \
    --backbone "${BACKBONE}" \
    --out "${DATA_DIR}/stage2_text_embeds_base.pt" \
    --device auto \
    --batch-size 256 \
    > "${LOG_DIR}/cache_stage2_text_embeds_base.log" 2>&1
fi

if [ ! -f "${DATA_DIR}/causal_boxes_catalog_base.json" ]; then
  "${PY}" -u scripts/extract_flavor_boxes_and_merge.py \
    --data-dir "${DATA_DIR}" \
    --backbone "${BACKBONE}" \
    --spec-cache "${DATA_DIR}/spec_boxes_cache_refreshed.json" \
    --out "${DATA_DIR}/causal_boxes_catalog_base.json" \
    --device auto \
    --batch-size 128 \
    --num-workers 8 \
    > "${LOG_DIR}/extract_flavor_boxes_base.log" 2>&1
fi
echo "[3/6] Stage 2 prep done at $(date '+%Y-%m-%d %H:%M:%S')"

# --- [4/6] Stage 2 Run A: stage2_unfiltered (controlled baseline on s1_tight_degrade_aug) ---
echo "[4/6] Training Stage 2 Run A (stage2_unfiltered, blur_filter_pct=0.0)..."
"${TORCHRUN}" --nproc_per_node=2 --master_port=29532 scripts/train_voldec_v4.py \
  --run-name omnisku120k_base_cflite_unfiltered \
  --omnisku-dir "${DATA_DIR}" \
  --stage1-ckpt "${S1_FOR_S2}" \
  --causal-boxes-json "${DATA_DIR}/causal_boxes_catalog_base.json" \
  --text-embeds-pt "${DATA_DIR}/stage2_text_embeds_base.pt" \
  --omnisku-out-dir "${CKPT_ROOT}/stage2_unfiltered" \
  --omnisku-metrics-dir "${METRICS_DIR}/stage2_unfiltered" \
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
  --blur-filter-pct 0.0 \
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
  --epochs 10 \
  --patience 3 \
  --monitor-queries 8000 \
  --monitor-gallery-min 12000 \
  --num-workers 6 \
  > "${LOG_DIR}/stage2_unfiltered.log" 2>&1
echo "[4/6] stage2_unfiltered train done at $(date '+%Y-%m-%d %H:%M:%S')"

echo "[4b/6] Evaluating stage2_unfiltered (OmniSKU + Hybrid + Attribution + RP2K)..."
"${PY}" -u scripts/eval_omnisku120k_suite.py \
  --data-dir "${DATA_DIR}" \
  --backbone "${BACKBONE}" \
  --stage1-ckpt "${S1_FOR_S2}" \
  --stage2-ckpt "${CKPT_ROOT}/stage2_unfiltered/stage2_best.pt" \
  --out-json "${METRICS_DIR}/eval_stage2_unfiltered.json" \
  --out-md "${OUT_ROOT}/EVAL_STAGE2_UNFILTERED_AUTO.md" \
  --skip-zeroshot \
  --tight-crop-catalog \
  --tight-crop-pad-frac 0.03 \
  --eval-hybrid \
  --error-attribution \
  --eval-rp2k \
  > "${LOG_DIR}/eval_stage2_unfiltered.log" 2>&1
echo "[4b/6] eval_stage2_unfiltered done at $(date '+%Y-%m-%d %H:%M:%S')"

# --- [5/6] Stage 2 Run B: stage2_blur_filtered (drop bottom 12% global, 15% vol/microtext, keep-best-1 fallback) ---
echo "[5/6] Training Stage 2 Run B (stage2_blur_filtered, global=0.12 vol=0.15)..."
"${TORCHRUN}" --nproc_per_node=2 --master_port=29533 scripts/train_voldec_v4.py \
  --run-name omnisku120k_base_cflite_blur_filtered \
  --omnisku-dir "${DATA_DIR}" \
  --stage1-ckpt "${S1_FOR_S2}" \
  --causal-boxes-json "${DATA_DIR}/causal_boxes_catalog_base.json" \
  --text-embeds-pt "${DATA_DIR}/stage2_text_embeds_base.pt" \
  --omnisku-out-dir "${CKPT_ROOT}/stage2_blur_filtered" \
  --omnisku-metrics-dir "${METRICS_DIR}/stage2_blur_filtered" \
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
  --blur-scores-json "${BLUR_JSON}" \
  --blur-filter-pct 0.12 \
  --blur-filter-vol-pct 0.15 \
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
  --epochs 10 \
  --patience 3 \
  --monitor-queries 8000 \
  --monitor-gallery-min 12000 \
  --num-workers 6 \
  > "${LOG_DIR}/stage2_blur_filtered.log" 2>&1
echo "[5/6] stage2_blur_filtered train done at $(date '+%Y-%m-%d %H:%M:%S')"

echo "[5b/6] Full eval stage2_blur_filtered (OmniSKU + Hybrid + PostProc + Attribution + RP2K)..."
"${PY}" -u scripts/eval_omnisku120k_suite.py \
  --data-dir "${DATA_DIR}" \
  --backbone "${BACKBONE}" \
  --stage1-ckpt "${S1_FOR_S2}" \
  --stage2-ckpt "${CKPT_ROOT}/stage2_blur_filtered/stage2_best.pt" \
  --out-json "${METRICS_DIR}/eval_stage2_blur_filtered.json" \
  --out-md "${OUT_ROOT}/EVAL_STAGE2_BLUR_FILTERED_AUTO.md" \
  --skip-zeroshot \
  --tight-crop-catalog \
  --tight-crop-pad-frac 0.03 \
  --eval-hybrid \
  --postproc-suite \
  --error-attribution \
  --eval-rp2k \
  > "${LOG_DIR}/eval_stage2_blur_filtered.log" 2>&1

echo "================================================================"
echo "[Next-Opt SigLIP2-Base Pipeline] ALL STAGES COMPLETE $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================"
