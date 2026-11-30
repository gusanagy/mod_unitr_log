#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

CFG_FILE="tools/cfgs/custom_models/bev_record_unitr_map.yaml"
# Caminho padrão (novo layout sem cfgs/). Ajuste conforme seu experimento ou use --pretrained.
# Experimentos antigos ficam em output/cfgs/custom_models/... (layout legado).
PRETRAINED_PATH="output/custom_models/bev_record_unitr/train_from_finetune_weights/ckpt/checkpoint_epoch_500.pth"
EPOCHS=200
BATCH_SIZE=1
WORKERS=0
EXTRA_TAG="bev_map_$(date +%Y%m%d_%H%M%S)"
NUM_EPOCHS_TO_EVAL=20
MAX_WAITING_MINS=0
LOGGER_ITER_INTERVAL=20
CKPT_SAVE_INTERVAL=1
MAX_CKPT_SAVE_NUM=20
CKPT_PATH=""
USE_AMP=0
SKIP_EVAL=0
DISABLE_LOSS_PLOT=0

PRETRAIN_IGNORE_PREFIXES=(
  "dense_head"
)

usage() {
  cat <<'EOF'
Uso:
  bash tools/scripts/train_bev_unitr_map.sh [opcoes]

Opcoes principais:
  --cfg <path>           Arquivo de configuracao
  --pretrained <path>    Checkpoint base de deteccao para inicializar o backbone
  --ckpt <path>          Retomar um treino de mapa ja iniciado
  --epochs <int>         Numero de epocas
  --batch-size <int>     Batch size
  --workers <int>        Dataloader workers
  --tag <str>            Extra tag de saida
  --ckpt-save-interval <int>  Salva checkpoint a cada N epocas
  --use-amp              Habilita AMP
  --skip-eval            Pula avaliacao ao final
  -h, --help             Mostra ajuda
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cfg) CFG_FILE="$2"; shift 2 ;;
    --pretrained) PRETRAINED_PATH="$2"; shift 2 ;;
    --ckpt) CKPT_PATH="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --tag) EXTRA_TAG="$2"; shift 2 ;;
    --ckpt-save-interval) CKPT_SAVE_INTERVAL="$2"; shift 2 ;;
    --use-amp) USE_AMP=1; shift 1 ;;
    --skip-eval) SKIP_EVAL=1; shift 1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Opcao desconhecida: $1"; usage; exit 1 ;;
  esac
done

if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDA_HOME="${CONDA_PREFIX}"
  export PATH="${CUDA_HOME}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
fi

CMD=(
  python tools/train.py
  --cfg_file "${CFG_FILE}"
  --batch_size "${BATCH_SIZE}"
  --workers "${WORKERS}"
  --epochs "${EPOCHS}"
  --extra_tag "${EXTRA_TAG}"
  --num_epochs_to_eval "${NUM_EPOCHS_TO_EVAL}"
  --max_waiting_mins "${MAX_WAITING_MINS}"
  --logger_iter_interval "${LOGGER_ITER_INTERVAL}"
  --ckpt_save_interval "${CKPT_SAVE_INTERVAL}"
  --max_ckpt_save_num "${MAX_CKPT_SAVE_NUM}"
  --eval_map
)

if [[ -n "${CKPT_PATH}" ]]; then
  CMD+=(--ckpt "${CKPT_PATH}")
else
  CMD+=(--pretrained_model "${PRETRAINED_PATH}")
  CMD+=(--pretrained_ignore_prefixes "${PRETRAIN_IGNORE_PREFIXES[@]}")
fi

if [[ "${USE_AMP}" -eq 1 ]]; then
  CMD+=(--use_amp)
fi
if [[ "${SKIP_EVAL}" -eq 1 ]]; then
  CMD+=(--skip_eval)
fi
if [[ "${DISABLE_LOSS_PLOT}" -eq 1 ]]; then
  CMD+=(--disable_loss_plot)
fi

printf '  %q' "${CMD[@]}"
echo
"${CMD[@]}"
