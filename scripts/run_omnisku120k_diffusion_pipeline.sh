#!/usr/bin/env bash
set -euo pipefail

ROOT="/datadrive/haoyu/VolDec"
PY="${ROOT}/.venv/bin/python"
TORCHRUN="${ROOT}/.venv/bin/torchrun"
DATA_DIR="${ROOT}/data/omnisku120k"
REG_JSONL="${DATA_DIR}/diffusion_registered_pairs.jsonl"
DIFF_OUT="${ROOT}/results/omnisku120k/diffusion"
LOG_DIR="${ROOT}/logs/omnisku120k_diffusion"
WAIT_PID_FILE="${ROOT}/logs/omnisku120k/pipeline_master.pid"
REG_PID_FILE="${LOG_DIR}/register_cpu.pid"
WAIT_PID=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --wait-pid)
      WAIT_PID="$2"
      shift 2
      ;;
    *)
      echo "Unknown arg: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "${WAIT_PID}" && -f "${WAIT_PID_FILE}" ]]; then
  WAIT_PID="$(cat "${WAIT_PID_FILE}" | tr -d '[:space:]')"
fi

mkdir -p "${LOG_DIR}" "${DIFF_OUT}/fit" "${DIFF_OUT}/figures" "${DIFF_OUT}/metrics"
cd "${ROOT}"

export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export NCCL_DEBUG=WARN
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MALLOC_ARENA_MAX=2

echo "================================================================"
echo "[DiffPipeline] OmniSKU-120K Catalog-to-Shelf Diffusion Relay (Registered)"
echo "[DiffPipeline] Start Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "[DiffPipeline] WAIT_PID=${WAIT_PID:-none}"
echo "================================================================"

if [[ -n "${WAIT_PID}" ]] && kill -0 "${WAIT_PID}" 2>/dev/null; then
  echo "[DiffPipeline] Waiting cleanly for VolDec pipeline PID=${WAIT_PID} to exit (tail --pid, 0% CPU, 0 GPU)..."
  tail --pid="${WAIT_PID}" -f /dev/null
  echo "[DiffPipeline] Detected PID=${WAIT_PID} exited at $(date '+%Y-%m-%d %H:%M:%S')"
fi

# Ensure RootSIFT+RANSAC CPU registration has completed before GPU training
if [[ ! -f "${REG_JSONL}.done" ]]; then
  if [[ -f "${REG_PID_FILE}" ]]; then
    REG_PID="$(cat "${REG_PID_FILE}" | tr -d '[:space:]')"
    if [[ -n "${REG_PID}" ]] && kill -0 "${REG_PID}" 2>/dev/null; then
      echo "[DiffPipeline] Waiting for CPU registration PID=${REG_PID} to finish..."
      tail --pid="${REG_PID}" -f /dev/null
    fi
  fi
fi

if [[ ! -f "${REG_JSONL}.done" ]]; then
  echo "[DiffPipeline] ${REG_JSONL}.done missing; running CPU registration now..."
  CUDA_VISIBLE_DEVICES="" nice -n 10 "${PY}" -u scripts/register_omnisku_diffusion_pairs_cpu.py \
    --data-dir "${DATA_DIR}" \
    --workers 22 \
    --out "${REG_JSONL}" \
    --audit-out "${DIFF_OUT}/registration_audit.json" \
    > "${LOG_DIR}/register_cpu.log" 2>&1
fi

test -f "${REG_JSONL}.done"
test -s "${REG_JSONL}"
echo "[DiffPipeline] Verified registered pairs ready: ${REG_JSONL}"

echo "[DiffPipeline] Current GPU status:"
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv

echo "[DiffPipeline] Running quick GPU smoke preflight (Stage D1 + D2)..."
SMOKE_DIR="${DIFF_OUT}/smoke_fit"
rm -rf "${SMOKE_DIR}"
mkdir -p "${SMOKE_DIR}"
"${TORCHRUN}" --nproc_per_node=2 --master_port=29521 scripts/train_omnisku_diffusion_384.py \
  --data-dir "${DATA_DIR}" \
  --reg-jsonl "${REG_JSONL}" \
  --out "${SMOKE_DIR}" \
  --size 384 \
  --rank 32 \
  --batch 16 \
  --num-workers 4 \
  --smoke \
  > "${LOG_DIR}/smoke_d1.log" 2>&1

"${PY}" -u scripts/train_omnisku_print_decoder_384.py \
  --data-dir "${DATA_DIR}" \
  --reg-jsonl "${REG_JSONL}" \
  --adapter-ckpt "${SMOKE_DIR}/refiner_384.pt" \
  --out "${SMOKE_DIR}" \
  --size 384 \
  --batch 12 \
  --num-workers 4 \
  --device auto \
  --smoke \
  > "${LOG_DIR}/smoke_d2.log" 2>&1
rm -rf "${SMOKE_DIR}"
echo "[DiffPipeline] Smoke preflight PASSED at $(date '+%Y-%m-%d %H:%M:%S')"

echo "[Stage D1] Launching 2x L20 DDP native-384 BK-SDM LoRA Adapter training..."
"${TORCHRUN}" --nproc_per_node=2 --master_port=29521 scripts/train_omnisku_diffusion_384.py \
  --data-dir "${DATA_DIR}" \
  --reg-jsonl "${REG_JSONL}" \
  --out "${DIFF_OUT}/fit" \
  --size 384 \
  --rank 32 \
  --epochs 30 \
  --steps 400 \
  --batch 16 \
  --grad-accum 1 \
  --lr 1.5e-4 \
  --eta-min 1e-5 \
  --warmup-steps 200 \
  --const-frac 0.55 \
  --min-epochs 20 \
  --patience 4 \
  --min-delta 1.5e-4 \
  --max-dev 1024 \
  --num-workers 8 \
  --seed 42 \
  > "${LOG_DIR}/stage_d1_adapter.log" 2>&1
echo "[Stage D1] Finished at $(date '+%Y-%m-%d %H:%M:%S')"

echo "[Stage D2] Launching native-384 PrintDecoder calibration..."
"${PY}" -u scripts/train_omnisku_print_decoder_384.py \
  --data-dir "${DATA_DIR}" \
  --reg-jsonl "${REG_JSONL}" \
  --adapter-ckpt "${DIFF_OUT}/fit/refiner_384.pt" \
  --out "${DIFF_OUT}/fit" \
  --size 384 \
  --epochs 12 \
  --steps 150 \
  --batch 12 \
  --lr 1.8e-3 \
  --eta-min 3e-4 \
  --max-dev 512 \
  --num-workers 8 \
  --device auto \
  --seed 42 \
  > "${LOG_DIR}/stage_d2_decoder.log" 2>&1
echo "[Stage D2] Finished at $(date '+%Y-%m-%d %H:%M:%S')"

echo "[Stage D3] Generating unseen test_coldstart views & running full eval suite..."
"${PY}" -u scripts/eval_omnisku_diffusion.py \
  --data-dir "${DATA_DIR}" \
  --checkpoint "${DIFF_OUT}/fit/refiner_384_with_decoder.pt" \
  --out-root "${DIFF_OUT}" \
  --out-md "${ROOT}/results/OMNISKU120K_DIFFUSION_REPORT.md" \
  --views-per-sku 4 \
  --size 384 \
  --seed 42 \
  > "${LOG_DIR}/stage_d3_eval.log" 2>&1
echo "[Stage D3] Finished at $(date '+%Y-%m-%d %H:%M:%S')"

echo "================================================================"
echo "[DiffPipeline] ALL DIFFUSION STAGES COMPLETED SUCCESSFULLY!"
echo "[DiffPipeline] Checkpoint: ${DIFF_OUT}/fit/refiner_384_with_decoder.pt"
echo "[DiffPipeline] Report: ${ROOT}/results/OMNISKU120K_DIFFUSION_REPORT.md"
echo "[DiffPipeline] Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================"
