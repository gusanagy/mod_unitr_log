# =============================================================================
# UniTR — Imagem Docker para reprodução de experimentos
#
# Base  : nvidia/cuda:11.3.1-cudnn8-devel-ubuntu20.04
# Stack : Python 3.8 | PyTorch 1.10.1+cu113 | spconv-cu113 2.3.6
# GPU   : testado em RTX 5060 Ti 8 GB (compute capability 8.6+)
#
# Build:
#   bash docker/build.sh
# ou:
#   docker build -t unitr:latest -f docker/Dockerfile .
# =============================================================================

FROM nvidia/cuda:11.3.1-cudnn8-devel-ubuntu20.04

# Evita prompts interativos durante o apt
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda
ENV PATH="${CUDA_HOME}/bin:${PATH}"
ENV LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}"

# ---------------------------------------------------------------------------
# Dependências do sistema
# ---------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    wget \
    ca-certificates \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    python3.8 \
    python3.8-dev \
    python3-pip \
    ninja-build \
    && rm -rf /var/lib/apt/lists/*

# Garante que python/pip apontem para 3.8
RUN ln -sf /usr/bin/python3.8 /usr/bin/python3 \
    && ln -sf /usr/bin/python3 /usr/bin/python \
    && pip3 install --upgrade pip setuptools wheel

# ---------------------------------------------------------------------------
# PyTorch 1.10.1 + CUDA 11.3 (mesma versão do ambiente conda do projeto)
# ---------------------------------------------------------------------------
RUN pip3 install --no-cache-dir \
    torch==1.10.1+cu113 \
    torchvision==0.11.2+cu113 \
    torchaudio==0.10.1+cu113 \
    --extra-index-url https://download.pytorch.org/whl/cu113

# ---------------------------------------------------------------------------
# spconv + cumm (operações de convolução esparsa 3D)
# ---------------------------------------------------------------------------
RUN pip3 install --no-cache-dir \
    spconv-cu113==2.3.6 \
    cumm-cu113==0.4.11

# ---------------------------------------------------------------------------
# torch-scatter (necessário para operações de agregação no UniTR)
# ---------------------------------------------------------------------------
RUN pip3 install --no-cache-dir \
    torch-scatter==2.1.2 \
    -f https://data.pyg.org/whl/torch-1.10.1+cu113.html

# ---------------------------------------------------------------------------
# Dependências Python principais
# ---------------------------------------------------------------------------
RUN pip3 install --no-cache-dir \
    numpy==1.23.3 \
    numba==0.48.0 \
    llvmlite==0.31.0 \
    easydict==1.13 \
    pyyaml==6.0.2 \
    scikit-image==0.21.0 \
    scikit-learn==1.3.2 \
    scipy==1.10.1 \
    tqdm==4.67.1 \
    tensorboardX==2.6.2.2 \
    matplotlib==3.7.5 \
    pandas==2.0.3 \
    opencv-python-headless==4.12.0.88 \
    nuscenes-devkit==1.0.5 \
    SharedArray==3.0.0 \
    pyquaternion==0.9.9 \
    shapely==1.8.4 \
    kornia==0.7.3 \
    fire==0.7.0 \
    motmetrics==1.4.0 \
    pyarrow==17.0.0 \
    polars==1.8.2 \
    descartes==1.1.0 \
    xmltodict==0.14.2

# ---------------------------------------------------------------------------
# Copiar e instalar o pacote pcdet (operações CUDA customizadas)
# Feito em camadas separadas para melhor cache de build
# ---------------------------------------------------------------------------
WORKDIR /workspace/unitr

# 1) Copiar apenas os arquivos necessários para o build do pcdet
COPY setup.py requirements.txt ./
COPY pcdet/ ./pcdet/

RUN pip3 install --no-cache-dir -r requirements.txt \
    && pip3 install -e . --no-build-isolation

# ---------------------------------------------------------------------------
# Copiar o restante do projeto
# ---------------------------------------------------------------------------
COPY tools/ ./tools/
COPY maps/ ./maps/
COPY weights/ ./weights/

# ---------------------------------------------------------------------------
# Variáveis de ambiente de runtime
# ---------------------------------------------------------------------------
# Reduz uso de VRAM no three_nn (64 é seguro para GPUs com ≥ 8 GB)
ENV UNITR_THREE_NN_CHUNK=64

WORKDIR /workspace/unitr

ENTRYPOINT ["/bin/bash"]
