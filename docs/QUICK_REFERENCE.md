# Quick Reference — UniTR BEV Record

Referência rápida com os comandos mais usados no dia a dia.
Guia completo: [PROJECT_GUIDE.md](PROJECT_GUIDE.md)

> Todos os comandos devem ser executados a partir da **raiz do repositório** com
> o ambiente `unitr` ativo.

---

## Ambiente

```bash
conda activate unitr
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
export UNITR_THREE_NN_CHUNK=64   # crítico para não estourar VRAM
```

---

## Processar dados (novo record)

```bash
# 1. PCDs → NPY
bash tools/convert_pcds.sh

# 2. XML tracklets → labels TXT
bash tools/convert_tracklets.sh

# 3. Gerar índices PKL
python tools/create_bev_infos.py tools/cfgs/dataset_configs/bev_record_dataset.yaml

# 4. Verificar GT visualmente
python tools/visualize_bev_gt.py \
  --dataset_root data/bev_dataset/record_2025-10-15_09-54-30 \
  frame --index 0 --output debug_vis/check_gt.png
```

---

## Treino

```bash
# Fine-tuning a partir dos pesos pretrained (uso mais comum)
bash tools/scripts/finetuning_train.sh --tag meu_exp --epochs 30

# Treino do zero
bash tools/scripts/train_bev_unitr.sh --tag meu_exp --epochs 30

# Treino do modelo de mapa (em cima de ckpt de detecção)
bash tools/scripts/train_bev_unitr_map.sh \
  --pretrained output/custom_models/bev_record_unitr/meu_exp/ckpt/checkpoint_epoch_30.pth \
  --tag map_v1

# Sanity check — 1 época rápida sem eval
bash tools/scripts/sanity_check.sh
```

---

## Avaliação

```bash
# Avaliar um checkpoint
python tools/test.py \
  --cfg_file tools/cfgs/custom_models/bev_record_unitr.yaml \
  --batch_size 1 --workers 0 \
  --ckpt output/custom_models/bev_record_unitr/meu_exp/ckpt/checkpoint_epoch_30.pth \
  --extra_tag eval_v1

# Avaliar todos os checkpoints de uma pasta
python tools/test.py \
  --cfg_file tools/cfgs/custom_models/bev_record_unitr.yaml \
  --batch_size 1 \
  --ckpt_dir output/custom_models/bev_record_unitr/meu_exp/ckpt \
  --eval_all --extra_tag eval_all
```

---

## Visualização

```bash
# Ver GT de um frame no BEV
python tools/visualize_bev_gt.py \
  --dataset_root data/bev_dataset/record_2025-10-15_09-54-30 \
  frame --index 0 --show_class_name --output debug_vis/gt.png

# Ver predições do modelo em um frame
python tools/visualize_bev_predictions.py \
  --image data/bev_dataset/record_2025-10-15_09-54-30/data/zed_left/1760532874.604852.png \
  --det-cfg tools/cfgs/custom_models/bev_record_unitr.yaml \
  --det-ckpt output/custom_models/bev_record_unitr/meu_exp/ckpt/checkpoint_epoch_30.pth \
  --score-thresh 0.3

# TensorBoard
tensorboard --logdir output/custom_models/bev_record_unitr/meu_exp/tensorboard
```

---

## Comparar experimentos

```bash
# Tabela de todos os runs
python tools/compare_experiments.py output/custom_models/bev_record_unitr/

# CSV para exportar
python tools/compare_experiments.py output/custom_models/bev_record_unitr/ --csv > runs.csv
```

---

## Docker

```bash
bash docker/build.sh                         # build (uma vez por máquina)
cp docker/.env.example docker/.env           # configurar caminhos
EXTRA_TAG=exp docker compose -f docker/docker-compose.yml up finetune   # treinar
docker compose -f docker/docker-compose.yml run shell                   # shell
```

---

## Caminhos importantes

| O quê | Caminho |
|-------|---------|
| Dataset ativo | `data/bev_dataset/record_2025-10-15_09-54-30/` |
| Config UniTR | `tools/cfgs/custom_models/bev_record_unitr.yaml` |
| Config UniTR-MAP | `tools/cfgs/custom_models/bev_record_unitr_map.yaml` |
| Config dataset (LiDAR only) | `tools/cfgs/dataset_configs/bev_record_dataset.yaml` |
| Config dataset (multimodal) | `tools/cfgs/dataset_configs/bev_record_multimodal_dataset.yaml` |
| Pesos pretrained | `weights/unitr_mapseg.pth` |
| Saídas de treino | `output/custom_models/bev_record_unitr/<tag>/` |
