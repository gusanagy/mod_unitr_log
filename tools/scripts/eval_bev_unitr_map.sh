#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

CFG_FILE="tools/cfgs/custom_models/bev_record_unitr_map.yaml"
# Caminho padrão (novo layout sem cfgs/). Passe --ckpt para especificar outro checkpoint.
# Experimentos antigos ficam em output/cfgs/custom_models/... (layout legado).
CKPT_PATH="output/custom_models/bev_record_unitr/train_from_finetune_weights/ckpt/checkpoint_epoch_500.pth"
EXTRA_TAG="bev_map_eval_$(date +%Y%m%d_%H%M%S)"
WORKERS=0
BATCH_SIZE=1
MAX_SAMPLES=0

usage() {
  cat <<'EOF'
Uso:
  bash tools/scripts/eval_bev_unitr_map.sh [opcoes]

Opcoes principais:
  --cfg <path>         Arquivo de configuracao
  --ckpt <path>        Checkpoint a avaliar
  --tag <str>          Extra tag de saida
  --workers <int>      Dataloader workers
  --batch-size <int>   Batch size
  --max-samples <int>  Limita a avaliacao para N amostras
  -h, --help           Mostra ajuda
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cfg) CFG_FILE="$2"; shift 2 ;;
    --ckpt) CKPT_PATH="$2"; shift 2 ;;
    --tag) EXTRA_TAG="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --max-samples) MAX_SAMPLES="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Opcao desconhecida: $1"; usage; exit 1 ;;
  esac
done

CMD=(
  python tools/test.py
  --cfg_file "${CFG_FILE}"
  --ckpt "${CKPT_PATH}"
  --extra_tag "${EXTRA_TAG}"
  --workers "${WORKERS}"
  --batch_size "${BATCH_SIZE}"
  --eval_map
  --save_to_file
)

if [[ "${MAX_SAMPLES}" -gt 0 ]]; then
  CMD+=(--max_samples "${MAX_SAMPLES}")
fi

printf '  %q' "${CMD[@]}"
echo
"${CMD[@]}"
