#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

CFG_FILE="tools/cfgs/custom_models/bev_record_unitr.yaml"
EPOCHS=30
BATCH_SIZE=1
WORKERS=0
EXTRA_TAG="bev_train_$(date +%Y%m%d_%H%M%S)"
NUM_EPOCHS_TO_EVAL=1
MAX_WAITING_MINS=0
LOGGER_ITER_INTERVAL=20
CKPT_SAVE_INTERVAL=10
MAX_CKPT_SAVE_NUM=20
CKPT_PATH=""
PRETRAINED_PATH=""
USE_AMP=0
SKIP_EVAL=0
DISABLE_LOSS_PLOT=0
LOSS_PLOT_KEYS=""

usage() {
  cat <<'EOF'
Uso:
  bash tools/scripts/train_bev_unitr.sh [opcoes]

Opcoes principais:
  --cfg <path>                 Arquivo de configuracao (default: tools/cfgs/custom_models/bev_record_unitr.yaml)
  --epochs <int>               Numero de epocas (default: 30)
  --batch-size <int>           Batch size (default: 1)
  --workers <int>              Dataloader workers (default: 0)
  --tag <str>                  Extra tag de saida
  --ckpt <path>                Retomar de checkpoint
  --pretrained <path>          Pesos pretrained
  --num-epochs-to-eval <int>   Quantas epocas finais avaliar (default: 1)
  --max-waiting-mins <int>     Espera maxima para eval (default: 0)
  --logger-iter-interval <int> Intervalo de log por iteracao (default: 20)
  --ckpt-save-interval <int>   Salvar checkpoint a cada N epocas (default: 1)
  --max-ckpt-save-num <int>    Max checkpoints mantidos (default: 20)
  --use-amp                    Habilita AMP
  --skip-eval                  Nao roda avaliacao apos treino
  --disable-loss-plot          Nao gera loss_curves.png
  --loss-plot-keys "<k1 k2>"   Chaves para plotar no grafico (ex.: "loss loss_heatmap loss_bbox")
  -h, --help                   Mostra ajuda
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cfg) CFG_FILE="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --tag) EXTRA_TAG="$2"; shift 2 ;;
    --ckpt) CKPT_PATH="$2"; shift 2 ;;
    --pretrained) PRETRAINED_PATH="$2"; shift 2 ;;
    --num-epochs-to-eval) NUM_EPOCHS_TO_EVAL="$2"; shift 2 ;;
    --max-waiting-mins) MAX_WAITING_MINS="$2"; shift 2 ;;
    --logger-iter-interval) LOGGER_ITER_INTERVAL="$2"; shift 2 ;;
    --ckpt-save-interval) CKPT_SAVE_INTERVAL="$2"; shift 2 ;;
    --max-ckpt-save-num) MAX_CKPT_SAVE_NUM="$2"; shift 2 ;;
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
fi
if [[ -n "${PRETRAINED_PATH}" ]]; then
  CMD+=(--pretrained_model "${PRETRAINED_PATH}")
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

echo "Executando treino com parametros:"
printf '  %q' "${CMD[@]}"
echo
"${CMD[@]}"
