#!/usr/bin/env bash
set -euo pipefail

# Fine-tuning script for BEV dataset using legacy UniTR weights as initialization.
# It keeps the current dataloader/config and drops class/camera-related weights.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

CFG_FILE="tools/cfgs/custom_models/bev_record_unitr.yaml"
PRETRAINED_PATH="weights/unitr_mapseg.pth"
EPOCHS=30
BATCH_SIZE=1
WORKERS=0
EXTRA_TAG="bev_finetune_$(date +%Y%m%d_%H%M%S)"
NUM_EPOCHS_TO_EVAL=1
MAX_WAITING_MINS=0
LOGGER_ITER_INTERVAL=20
CKPT_SAVE_INTERVAL=10
MAX_CKPT_SAVE_NUM=20
CKPT_PATH=""
USE_AMP=0
SKIP_EVAL=0
DISABLE_LOSS_PLOT=0
LOSS_PLOT_KEYS=""

# Default filters:
# - Class heads (heatmap/class encoding) are dataset-class dependent.
# - View-transform is camera-setup dependent.
PRETRAIN_IGNORE_PREFIXES=(
  "dense_head.heatmap_head"
  "dense_head.class_encoding"
  "dense_head.prediction_head.heatmap"
  "vtransform"
)
PRETRAIN_IGNORE_REGEX=()

usage() {
  cat <<'EOF'
Uso:
  bash tools/scripts/finetuning_train.sh [opcoes]

Opcoes principais:
  --cfg <path>                 Arquivo de configuracao
  --pretrained <path>          Checkpoint base para finetune
  --epochs <int>               Numero de epocas
  --batch-size <int>           Batch size
  --workers <int>              Dataloader workers
  --tag <str>                  Extra tag de saida
  --ckpt <path>                Retomar de checkpoint ja iniciado (ignora --pretrained para init)
  --num-epochs-to-eval <int>   Quantas epocas finais avaliar
  --max-waiting-mins <int>     Espera maxima para eval
  --logger-iter-interval <int> Intervalo de log por iteracao
  --ckpt-save-interval <int>   Salvar checkpoint a cada N epocas
  --max-ckpt-save-num <int>    Max checkpoints mantidos
  --ignore-prefix <prefix>     Adiciona prefixo para ignorar no load do pretrained (pode repetir)
  --ignore-regex <regex>       Adiciona regex para ignorar no load do pretrained (pode repetir)
  --clear-default-ignores      Remove filtros padrao de classe/camera
  --use-amp                    Habilita AMP
  --skip-eval                  Nao roda avaliacao apos treino
  --disable-loss-plot          Nao gera loss_curves.png
  --loss-plot-keys "<k1 k2>"   Chaves para plotar (ex.: "loss loss_heatmap loss_bbox")
  -h, --help                   Mostra ajuda
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cfg) CFG_FILE="$2"; shift 2 ;;
    --pretrained) PRETRAINED_PATH="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --tag) EXTRA_TAG="$2"; shift 2 ;;
    --ckpt) CKPT_PATH="$2"; shift 2 ;;
    --num-epochs-to-eval) NUM_EPOCHS_TO_EVAL="$2"; shift 2 ;;
    --max-waiting-mins) MAX_WAITING_MINS="$2"; shift 2 ;;
    --logger-iter-interval) LOGGER_ITER_INTERVAL="$2"; shift 2 ;;
    --ckpt-save-interval) CKPT_SAVE_INTERVAL="$2"; shift 2 ;;
    --max-ckpt-save-num) MAX_CKPT_SAVE_NUM="$2"; shift 2 ;;
    --ignore-prefix) PRETRAIN_IGNORE_PREFIXES+=("$2"); shift 2 ;;
    --ignore-regex) PRETRAIN_IGNORE_REGEX+=("$2"); shift 2 ;;
    --clear-default-ignores) PRETRAIN_IGNORE_PREFIXES=(); PRETRAIN_IGNORE_REGEX=(); shift 1 ;;
    --use-amp) USE_AMP=1; shift 1 ;;
    --skip-eval) SKIP_EVAL=1; shift 1 ;;
    --disable-loss-plot) DISABLE_LOSS_PLOT=1; shift 1 ;;
    --loss-plot-keys) LOSS_PLOT_KEYS="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Opcao desconhecida: $1"; usage; exit 1 ;;
  esac
done

if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDA_HOME="${CONDA_PREFIX}"
  export PATH="${CUDA_HOME}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
fi

export UNITR_THREE_NN_CHUNK="${UNITR_THREE_NN_CHUNK:-64}"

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
)

if [[ -n "${CKPT_PATH}" ]]; then
  CMD+=(--ckpt "${CKPT_PATH}")
else
  CMD+=(--pretrained_model "${PRETRAINED_PATH}")
fi

if [[ "${#PRETRAIN_IGNORE_PREFIXES[@]}" -gt 0 ]]; then
  CMD+=(--pretrained_ignore_prefixes "${PRETRAIN_IGNORE_PREFIXES[@]}")
fi
if [[ "${#PRETRAIN_IGNORE_REGEX[@]}" -gt 0 ]]; then
  CMD+=(--pretrained_ignore_regex "${PRETRAIN_IGNORE_REGEX[@]}")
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
if [[ -n "${LOSS_PLOT_KEYS}" ]]; then
  # shellcheck disable=SC2206
  LOSS_KEYS_ARR=(${LOSS_PLOT_KEYS})
  CMD+=(--loss_plot_keys "${LOSS_KEYS_ARR[@]}")
fi

echo "Fine-tuning com pesos base: ${PRETRAINED_PATH}"
echo "Filtros de pretrained (prefixos): ${PRETRAIN_IGNORE_PREFIXES[*]:-<nenhum>}"
if [[ "${#PRETRAIN_IGNORE_REGEX[@]}" -gt 0 ]]; then
  echo "Filtros de pretrained (regex): ${PRETRAIN_IGNORE_REGEX[*]}"
fi
printf '  %q' "${CMD[@]}"
echo
"${CMD[@]}"
