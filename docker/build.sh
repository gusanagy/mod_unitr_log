#!/usr/bin/env bash
# =============================================================================
# docker/build.sh — Constrói a imagem Docker do UniTR
#
# Uso:
#   bash docker/build.sh                      # imagem padrão: unitr:latest
#   IMAGE_TAG=v1.0 bash docker/build.sh       # tag específica
#   NO_CACHE=1 bash docker/build.sh           # força rebuild sem cache
# =============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_NAME="${IMAGE_NAME:-unitr}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
NO_CACHE="${NO_CACHE:-0}"

EXTRA_ARGS=()
if [[ "${NO_CACHE}" -eq 1 ]]; then
    EXTRA_ARGS+=(--no-cache)
fi

echo "================================================"
echo "  Construindo: ${IMAGE_NAME}:${IMAGE_TAG}"
echo "  Contexto   : ${ROOT_DIR}"
echo "  Dockerfile : ${ROOT_DIR}/docker/Dockerfile"
echo "================================================"

docker build \
    "${EXTRA_ARGS[@]}" \
    -t "${IMAGE_NAME}:${IMAGE_TAG}" \
    -f "${ROOT_DIR}/docker/Dockerfile" \
    "${ROOT_DIR}"

echo ""
echo "✅ Imagem construída: ${IMAGE_NAME}:${IMAGE_TAG}"
echo ""
echo "Próximos passos:"
echo "  1. Copie o arquivo de configuração local:"
echo "       cp docker/.env.example docker/.env"
echo ""
echo "  2. Edite docker/.env com seus caminhos e parâmetros."
echo ""
echo "  3. Execute um experimento:"
echo "       # Treino:"
echo "       EXTRA_TAG=exp_v1 docker compose -f docker/docker-compose.yml up train"
echo ""
echo "       # Fine-tuning:"
echo "       EXTRA_TAG=finetune_v1 docker compose -f docker/docker-compose.yml up finetune"
echo ""
echo "       # Shell interativo:"
echo "       docker compose -f docker/docker-compose.yml run shell"
