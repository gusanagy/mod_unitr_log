# Docker — UniTR

Container Docker para reprodução e portabilidade de experimentos do UniTR em outras máquinas.

## Stack

| Componente | Versão |
|-----------|--------|
| CUDA | 11.3.1 |
| cuDNN | 8 |
| Ubuntu | 20.04 |
| Python | 3.8 |
| PyTorch | 1.10.1+cu113 |
| spconv | 2.3.6 (cu113) |
| torch-scatter | 2.1.2 |

**GPU mínima:** NVIDIA com CUDA Compute Capability ≥ 8.0 e ≥ 8 GB VRAM (testado em RTX 5060 Ti 8 GB).

---

## Pré-requisitos

1. **Docker** ≥ 20.10  
   ```bash
   docker --version
   ```

2. **NVIDIA Container Toolkit**  
   ```bash
   # Ubuntu/Debian
   distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
   curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
   curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list \
     | sudo tee /etc/apt/sources.list.d/nvidia-docker.list
   sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
   sudo systemctl restart docker
   ```
   Teste: `docker run --rm --gpus all nvidia/cuda:11.3.1-base-ubuntu20.04 nvidia-smi`

3. **Pesos pretrained** em `weights/unitr_mapseg.pth`  
   Veja [weights/README.md](../weights/README.md) para instruções de download.

---

## Build da imagem

```bash
bash docker/build.sh
```

> **Primeira build:** ~20-40 min (compilação das ops CUDA do pcdet).  
> **Rebuilds subsequentes:** rápido (camadas cacheadas).

Para forçar rebuild completo sem cache:
```bash
NO_CACHE=1 bash docker/build.sh
```

---

## Configuração local

```bash
cp docker/.env.example docker/.env
# Edite docker/.env com os caminhos e parâmetros da sua máquina
```

Parâmetros principais do `.env`:

| Variável | Padrão | Descrição |
|----------|--------|-----------|
| `GPUS` | `0` | Índice da GPU |
| `DATA_DIR` | `./data` | Dataset no host |
| `WEIGHTS_DIR` | `./weights` | Pesos pretrained |
| `OUTPUT_DIR` | `./output` | Saídas (logs, ckpts) |
| `EPOCHS` | `30` | Épocas de treino |
| `BATCH_SIZE` | `1` | Batch size |
| `EXTRA_TAG` | `docker_run` | Tag do experimento |
| `UNITR_THREE_NN_CHUNK` | `64` | Chunk three_nn (VRAM) |

---

## Serviços disponíveis

### Treino do zero

```bash
EXTRA_TAG=exp_v1 docker compose -f docker/docker-compose.yml up train
```

### Fine-tuning a partir de pesos pretrained

```bash
EXTRA_TAG=finetune_v1 \
WEIGHTS_FILE=unitr_mapseg.pth \
  docker compose -f docker/docker-compose.yml up finetune
```

### Treino do modelo de mapa (UniTR-MAP)

```bash
EXTRA_TAG=map_v1 \
PRETRAINED_CKPT=/workspace/unitr/output/custom_models/bev_record_unitr/exp_v1/ckpt/checkpoint_epoch_30.pth \
  docker compose -f docker/docker-compose.yml up train-map
```

### Avaliação de checkpoint

```bash
CKPT=/workspace/unitr/output/custom_models/bev_record_unitr/exp_v1/ckpt/checkpoint_epoch_30.pth \
EXTRA_TAG=eval_v1 \
  docker compose -f docker/docker-compose.yml up eval
```

### Shell interativo (debug)

```bash
docker compose -f docker/docker-compose.yml run shell
```

---

## Volumes montados no container

| Caminho no container | Origem no host | Modo |
|----------------------|---------------|------|
| `/workspace/unitr/data` | `$DATA_DIR` | read-only |
| `/workspace/unitr/weights` | `$WEIGHTS_DIR` | read-only |
| `/workspace/unitr/output` | `$OUTPUT_DIR` | leitura/escrita |
| `/workspace/unitr/debug_vis` | `$DEBUG_DIR` | leitura/escrita |

---

## Dicas

### Usar GPU específica

```bash
GPUS=1 EXTRA_TAG=exp_gpu1 docker compose -f docker/docker-compose.yml up train
```

### Ver logs em tempo real

```bash
docker compose -f docker/docker-compose.yml logs -f train
```

### Retomar treino a partir de checkpoint

```bash
# No shell do container:
bash tools/scripts/train_bev_unitr.sh \
  --ckpt output/custom_models/bev_record_unitr/exp_v1/ckpt/checkpoint_epoch_20.pth \
  --tag exp_v1_resumed
```

### Comparar experimentos após o treino

```bash
# No host (com pandas instalado):
python tools/compare_experiments.py output/custom_models/bev_record_unitr/
```

---

## Reprodução em outra máquina

1. Copie o projeto: `git clone <repo>`  
2. Copie os pesos para `weights/unitr_mapseg.pth`  
3. Monte/copie os dados em `data/`  
4. `bash docker/build.sh`  
5. `cp docker/.env.example docker/.env` → ajuste GPU e caminhos  
6. `EXTRA_TAG=repro_v1 docker compose -f docker/docker-compose.yml up finetune`
