#!/usr/bin/env bash
set -euo pipefail

ROOT="/datadrive/haoyu/VolDec"
PY="${ROOT}/.venv/bin/python"
TORCHRUN="${ROOT}/.venv/bin/torchrun"
DATA_DIR="${ROOT}/data/omnisku120k"
LOG_DIR="${ROOT}/logs/omnisku120k"
OUT_CKPT="${ROOT}/results/omnisku120k/checkpoints"
OUT_METRICS="${ROOT}/results/omnisku120k/metrics"

mkdir -p "${LOG_DIR}" "${OUT_CKPT}" "${OUT_METRICS}"
cd "${ROOT}"

export PYTHONUNBUFFERED=1
export NCCL_DEBUG=WARN
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MALLOC_ARENA_MAX=2

echo "================================================================"
echo "[Pipeline] Starting OmniSKU-120K Dual-L20 Two-Stage Pipeline"
echo "[Pipeline] Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================"

# --- Stage 1.2: Parallel CPU RapidOCR spec_boxes extraction (0 GPU!) ---
echo "[Stage 1.2] Launching extract_spec_boxes_cpu.py in background (22 CPU workers, CUDA_VISIBLE_DEVICES='')..."
CUDA_VISIBLE_DEVICES="" nice -n 10 "${PY}" -u scripts/extract_spec_boxes_cpu.py \
  --data-dir "${DATA_DIR}" \
  --out "${DATA_DIR}/spec_boxes_cache.json" \
  --workers 22 \
  --chunksize 16 \
  > "${LOG_DIR}/extract_spec_boxes_cpu.log" 2>&1 &
OCR_PID=$!
echo "[Stage 1.2] OCR_PID=${OCR_PID} -> ${LOG_DIR}/extract_spec_boxes_cpu.log"

# --- Stage 1.1: Full Retail-Domain Backbone DDP Fine-Tuning (GPU 0 & 1) ---
echo "[Stage 1.1] Launching stage1_pretrain_ddp.py on 2x L20 (BF16, SDPA, no grad ckpt, h12-GradCache)..."
S1_RC=0
"${TORCHRUN}" --nproc_per_node=2 --master_port=29511 scripts/stage1_pretrain_ddp.py \
  --data-dir "${DATA_DIR}" \
  --backbone "${ROOT}/models/siglip2-large-patch16-384" \
  --out-dir "${OUT_CKPT}" \
  --metrics-dir "${OUT_METRICS}" \
  --epochs 3 \
  --pairs-per-gpu 96 \
  --gradcache-chunk 48 \
  --num-workers 8 \
  --lr-backbone 4e-5 \
  --lr-head 1e-4 \
  > "${LOG_DIR}/stage1_ddp.log" 2>&1 || S1_RC=$?
echo "[Stage 1.1] Finished with exit code ${S1_RC} at $(date '+%Y-%m-%d %H:%M:%S')"
if [ "${S1_RC}" -ne 0 ]; then
  echo "[Stage 1.1] ERROR: stopping background OCR_PID=${OCR_PID}..."
  kill "${OCR_PID}" 2>/dev/null || true
  wait "${OCR_PID}" 2>/dev/null || true
  exit "${S1_RC}"
fi

# --- Wait for parallel CPU RapidOCR to finish ---
echo "[Stage 1.2] Waiting for OCR_PID=${OCR_PID}..."
wait "${OCR_PID}"
OCR_RC=$?
echo "[Stage 1.2] Finished with exit code ${OCR_RC} at $(date '+%Y-%m-%d %H:%M:%S')"
test "${OCR_RC}" -eq 0
test -f "${DATA_DIR}/spec_boxes_cache.done"

# --- Stage 2 Prep (1/2): flavor_boxes + merge causal_boxes_catalog.json ---
echo "[Stage 2 Prep 1/2] Extracting flavor_boxes & merging causal_boxes_catalog.json..."
"${PY}" -u scripts/extract_flavor_boxes_and_merge.py \
  --data-dir "${DATA_DIR}" \
  --backbone "${ROOT}/models/siglip2-large-patch16-384" \
  --spec-cache "${DATA_DIR}/spec_boxes_cache.json" \
  --out "${DATA_DIR}/causal_boxes_catalog.json" \
  --device auto \
  --batch-size 128 \
  --num-workers 8 \
  > "${LOG_DIR}/extract_flavor_boxes.log" 2>&1
echo "[Stage 2 Prep 1/2] Done at $(date '+%Y-%m-%d %H:%M:%S')"

# --- Stage 2 Prep (2/2): Offline Bilingual Dual-Granularity Text Feature Cache ---
echo "[Stage 2 Prep 2/2] Caching offline dual-granularity SigLIP 2-Large text embeds..."
"${PY}" -u scripts/cache_stage2_text_embeds.py \
  --data-dir "${DATA_DIR}" \
  --backbone "${ROOT}/models/siglip2-large-patch16-384" \
  --out "${DATA_DIR}/stage2_text_embeds.pt" \
  --device auto \
  --batch-size 256 \
  > "${LOG_DIR}/cache_stage2_text_embeds.log" 2>&1
echo "[Stage 2 Prep 2/2] Done at $(date '+%Y-%m-%d %H:%M:%S')"

# --- Stage 3: Stage 2 VolDec-V4 (s2l_v4_frp + Exp_Causal_CF_Lite) DDP ---
echo "[Stage 3] Launching train_voldec_v4.py (OmniSKU-120K CF-Lite DDP, 2x L20)..."
"${TORCHRUN}" --nproc_per_node=2 --master_port=29512 scripts/train_voldec_v4.py \
  --run-name omnisku120k_cflite \
  --omnisku-dir "${DATA_DIR}" \
  --stage1-ckpt "${OUT_CKPT}/stage1_best.pt" \
  --causal-boxes-json "${DATA_DIR}/causal_boxes_catalog.json" \
  --text-embeds-pt "${DATA_DIR}/stage2_text_embeds.pt" \
  --omnisku-out-dir "${OUT_CKPT}" \
  --omnisku-metrics-dir "${OUT_METRICS}" \
  --backbone-type siglip2 \
  --backbone "${ROOT}/models/siglip2-large-patch16-384" \
  --lora-last-n 6 \
  --branch-lora \
  --branch-lora-rank 8 \
  --ar-alpha 0.10 \
  --homog-max-warp 0.12 \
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
  --epochs 14 \
  --patience 4 \
  --monitor-queries 8000 \
  --monitor-gallery-min 12000 \
  --num-workers 6 \
  > "${LOG_DIR}/stage2_ddp.log" 2>&1
echo "[Stage 3] Done at $(date '+%Y-%m-%d %H:%M:%S')"

# --- Stage 4: Unified Acceptance Evaluation & Markdown Report ---
echo "[Stage 4] Running eval_omnisku120k_suite.py..."
"${PY}" -u scripts/eval_omnisku120k_suite.py \
  --data-dir "${DATA_DIR}" \
  --backbone "${ROOT}/models/siglip2-large-patch16-384" \
  --stage1-ckpt "${OUT_CKPT}/stage1_best.pt" \
  --stage2-ckpt "${OUT_CKPT}/stage2_best.pt" \
  --out-json "${OUT_METRICS}/omnisku120k_eval_suite.json" \
  --out-md "${ROOT}/results/OMNISKU120K_VOLDEC_CFLITE_REPORT.md" \
  > "${LOG_DIR}/stage4_eval.log" 2>&1

echo "================================================================"
echo "[Pipeline] ALL 4 STAGES COMPLETED SUCCESSFULLY!"
echo "[Pipeline] Report: ${ROOT}/results/OMNISKU120K_VOLDEC_CFLITE_REPORT.md"
echo "[Pipeline] Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================"
