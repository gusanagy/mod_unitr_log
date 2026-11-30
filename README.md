# UniTR — BEV Record Dataset

Adaptação do framework [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) com o modelo
**UniTR** (Unified Transformer) para detecção 3D e segmentação semântica BEV em um
dataset industrial customizado.

## Modelos

| Modelo | Tarefa | Config |
|--------|--------|--------|
| **UniTR** | Detecção 3D (LiDAR + câmeras) | `tools/cfgs/custom_models/bev_record_unitr.yaml` |
| **UniTR-MAP** | Detecção 3D + segmentação do mapa BEV | `tools/cfgs/custom_models/bev_record_unitr_map.yaml` |

**6 classes:** `carga` · `estrutura` · `humano` · `maquina` · `navegavel` · `obstrucao`  
**3 câmeras:** ZED Left · Fisheye Left · Fisheye Right  
**Range:** ±75.2 m XY, −2 a +4 m Z

## Início rápido

```bash
# 1. Configurar ambiente
conda env create -f environment.yaml -n unitr
conda activate unitr
export CUDA_HOME=$CONDA_PREFIX UNITR_THREE_NN_CHUNK=64
pip install -e . --no-build-isolation

# 2. Colocar os pesos pretrained
# Baixar unitr_mapseg.pth e colocar em weights/ (ver weights/README.md)

# 3. Fine-tuning
bash tools/scripts/finetuning_train.sh --tag meu_exp --epochs 30

# 4. Avaliação
python tools/test.py \
  --cfg_file tools/cfgs/custom_models/bev_record_unitr.yaml \
  --batch_size 1 \
  --ckpt output/custom_models/bev_record_unitr/meu_exp/ckpt/checkpoint_epoch_30.pth
```

## Documentação

| Documento | Descrição |
|-----------|-----------|
| **[docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md)** | Guia completo: estrutura, dados, treino, inferência |
| **[docs/QUICK_REFERENCE.md](docs/QUICK_REFERENCE.md)** | Referência rápida de comandos |
| **[docs/gt_adjustments.md](docs/gt_adjustments.md)** | Guia de diagnóstico e ajuste do ground truth |
| **[docker/README.md](docker/README.md)** | Reprodução via Docker em outra máquina |
| **[weights/README.md](weights/README.md)** | Como baixar os pesos pretrained |

## Stack

- Python 3.8 · PyTorch 1.10.1 · CUDA 11.3
- spconv-cu113 2.3.6 · nuscenes-devkit 1.0.5
- GPU testada: RTX 5060 Ti 8 GB (batch_size=1)
