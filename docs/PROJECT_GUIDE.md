# Guia do Projeto UniTR — BEV Record Dataset

Este guia descreve como o repositório está organizado, como processar os dados,
como treinar os modelos e como rodar inferência e avaliação.

---

## Índice

1. [Visão Geral do Repositório](#1-visão-geral-do-repositório)
2. [Configuração do Ambiente](#2-configuração-do-ambiente)
3. [Estrutura dos Dados](#3-estrutura-dos-dados)
4. [Pipeline de Processamento de Dados](#4-pipeline-de-processamento-de-dados)
5. [Treinamento](#5-treinamento)
6. [Avaliação e Inferência](#6-avaliação-e-inferência)
7. [Ferramentas de Visualização](#7-ferramentas-de-visualização)
8. [Scripts Utilitários](#8-scripts-utilitários)
9. [Gerenciamento de Experimentos](#9-gerenciamento-de-experimentos)
10. [Docker — Reprodução em outra máquina](#10-docker--reprodução-em-outra-máquina)

---

## 1. Visão Geral do Repositório

Este repositório é uma adaptação do framework [OpenPCDet](https://github.com/open-mmlab/OpenPCDet)
com o modelo **UniTR** (Unified Transformer for 3D Object Detection) ajustado para um
dataset industrial customizado chamado **bev_record**.

### Modelos disponíveis

| Modelo | Descrição | Config |
|--------|-----------|--------|
| **UniTR** | Detecção 3D multimodal (LiDAR + câmeras) | `tools/cfgs/custom_models/bev_record_unitr.yaml` |
| **UniTR-MAP** | Detecção 3D + segmentação semântica do mapa BEV | `tools/cfgs/custom_models/bev_record_unitr_map.yaml` |

### Estrutura de diretórios

```
unitr/
├── data/                          ← dados do dataset (gitignore)
│   └── bev_dataset/
│       └── record_2025-10-15_09-54-30/   ← record ativo
│           ├── annotations/              ← XMLs e PCDs brutos
│           ├── data/                     ← imagens das câmeras
│           │   ├── zed_left/             ← câmera estéreo (principal)
│           │   ├── fisheye_left/         ← olho de peixe esquerdo
│           │   └── fisheye_right/        ← olho de peixe direito
│           ├── points/                   ← nuvens de pontos .npy (geradas)
│           ├── labels/                   ← anotações .txt por frame (geradas)
│           ├── ImageSets/                ← listas de IDs de treino/val
│           │   ├── train.txt
│           │   └── val.txt
│           ├── bev_infos_train.pkl       ← índice gerado (create_bev_infos.py)
│           ├── bev_infos_val.pkl
│           ├── bev_dbinfos_train.pkl     ← banco de GT para augmentação
│           ├── gt_database/              ← objetos individuais para gt_sampling
│           ├── matrizes_finais_bev.json  ← extrínsecos LiDAR↔câmeras↔EGO
│           └── calibrations/             ← intrínsecos das câmeras (.csv)
│
├── weights/                       ← pesos pretrained (gitignore, ver weights/README.md)
│   └── unitr_mapseg.pth           ← pesos oficiais UniTR pretrained no nuScenes
│
├── output/                        ← saídas de experimentos (gitignore)
│   └── custom_models/
│       ├── bev_record_unitr/<tag>/
│       └── bev_record_unitr_map/<tag>/
│
├── pcdet/                         ← código do framework OpenPCDet
│   ├── datasets/custom/           ← dataset customizado BEV
│   ├── models/mm_backbone/        ← implementação do backbone UniTR
│   ├── models/detectors/          ← UniTR e UniTRMAP
│   └── models/dense_heads/        ← TransFusionHead e BEVSegmentationHead
│
├── tools/
│   ├── train.py                   ← script principal de treino
│   ├── test.py                    ← script de avaliação/inferência
│   ├── create_bev_infos.py        ← gera PKLs de índice do dataset
│   ├── convert_pcds.sh            ← PCD bruto → NPY
│   ├── convert_tracklets.sh       ← XML de tracklets → labels TXT
│   ├── compare_experiments.py     ← compara métricas de runs
│   ├── visualize_bev_gt.py        ← visualiza ground truth no BEV
│   ├── visualize_bev_predictions.py ← visualiza predições do modelo
│   ├── scripts/                   ← scripts shell de treino/eval
│   └── cfgs/                      ← configs YAML de modelos e datasets
│
├── docker/                        ← container para reprodução
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── build.sh
│   └── .env.example
│
└── docs/                          ← documentação
    ├── PROJECT_GUIDE.md           ← este arquivo
    └── gt_adjustments.md          ← guia de ajuste de qualidade do GT
```

### Classes do dataset

| Classe | Descrição |
|--------|-----------|
| `carga` | Caixas, paletes e itens transportados |
| `estrutura` | Pilares, paredes, scaffolding fixo |
| `humano` | Operadores e pedestres |
| `maquina` | Empilhadeiras, veículos industriais |
| `navegavel` | Área navegável (corredor, piso livre) |
| `obstrucao` | Obstáculos genéricos no caminho |

### Sensores

| Sensor | Tipo | Resolução |
|--------|------|-----------|
| LiDAR Velodyne | 3D scanner | ~1500 pts/frame (após crop ±75m) |
| ZED Left | Câmera estéreo RGB | 1280×720 |
| Fisheye Left | Grande angular RGB | 1280×720 |
| Fisheye Right | Grande angular RGB | 1280×720 |

**Range de percepção:** ±75.2m em X e Y, −2m a +4m em Z (mode lidar-only)
ou −5m a +3m (mode multimodal).

---

## 2. Configuração do Ambiente

### Opção A — Conda (recomendado para desenvolvimento local)

```bash
# Clonar e entrar no repositório
git clone <url-do-repo>
cd unitr

# Criar o ambiente a partir do arquivo (Python 3.8 + CUDA 11.3 + PyTorch 1.10.1)
conda env create -f environment.yaml -n unitr
conda activate unitr

# Configurar variáveis de ambiente
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}

# Compilar as extensões CUDA do pcdet
pip install -e . --no-build-isolation
```

> **Variável crítica:** `UNITR_THREE_NN_CHUNK=64` limita o consumo de VRAM no `three_nn`.
> Adicione ao `.bashrc` ou defina antes de cada treino:
> ```bash
> export UNITR_THREE_NN_CHUNK=64
> ```

### Opção B — Docker (recomendado para reprodução)

```bash
bash docker/build.sh
cp docker/.env.example docker/.env
# Edite docker/.env com seus caminhos
docker compose -f docker/docker-compose.yml run shell
```

Ver [docker/README.md](../docker/README.md) para instruções completas.

---

## 3. Estrutura dos Dados

### Formato dos arquivos de nuvem de pontos (`.npy`)

Cada frame é um array NumPy de shape `(N, 4)` com dtype `float32`:

```
colunas: [x, y, z, intensity]
```

- **Frame de coordenadas:** LiDAR (X aponta para frente, Y para a esquerda, Z para cima)
- **Nomeação:** timestamp unix em segundos, e.g. `1760532874.604852.npy`

### Formato dos arquivos de label (`.txt`)

Uma linha por objeto, espaço como separador:

```
x  y  z  l  w  h  yaw  class_name
```

| Campo | Descrição |
|-------|-----------|
| `x, y, z` | Centro da bounding box 3D no frame LiDAR (metros) |
| `l` | Comprimento (eixo X quando yaw=0) |
| `w` | Largura (eixo Y quando yaw=0) |
| `h` | Altura (eixo Z) |
| `yaw` | Rotação em torno de Z (rad); 0 = eixo longo alinhado com +X |
| `class_name` | Uma das 6 classes listadas acima |

**Exemplo:**
```
3.9 -4.11 0.13 1.13 1.03 1.23 0.0 carga
14.43 0.15 6.17 3.73 9.73 19.01 0.0 estrutura
1.72 -1.2 0.71 1.73 0.86 1.0 0.0 humano
```

### Arquivo de calibração extríseca (`matrizes_finais_bev.json`)

Contém as poses dos sensores no frame EGO/base do robô. Chaves principais:
- `lidar_front_link` — pose do LiDAR
- `camera_zed_left_calib_link`, `camera_left_calib_link`, `camera_right_calib_link` — câmeras

Convenção: `base_to_sensor` (a pose transforma do frame base para o frame do sensor).

---

## 4. Pipeline de Processamento de Dados

O pipeline converte os dados brutos gravados pelo robô em arquivos prontos para treino.
**Execute na ordem abaixo em cada novo record.**

```
Dados brutos (record_xxx/)
    ├── annotations/pointclouds/velodyne_points/   ← PCDs do LiDAR
    └── annotations/pointclouds/tracklet_labels.xml ← anotações
              │
              ▼ Passo 1: convert_pcds.sh
         points/{timestamp}.npy       ← nuvens em formato NumPy
              │
              ▼ Passo 2: convert_tracklets.sh
         labels/{timestamp}.txt       ← labels por frame (x y z l w h yaw class)
              │
              ▼ Passo 3: create_bev_infos.py
    bev_infos_{train,val}.pkl         ← índices para o DataLoader
    bev_dbinfos_train.pkl             ← banco de GT para augmentação
    gt_database/                      ← objetos recortados por classe
```

### Passo 1 — Converter PCDs para NPY

```bash
bash tools/convert_pcds.sh
```

Lê todos os `.pcd` em `annotations/pointclouds/velodyne_points/` e salva como `.npy`
em `data/bev_dataset/record_xxx/points/`.

Internamente chama `tools/pcd_to_npy.py`. Suporta PCD binário e ASCII; tenta usar `open3d`
se disponível, senão usa parser puro Python como fallback.

### Passo 2 — Converter anotações XML para labels TXT

```bash
bash tools/convert_tracklets.sh
```

Lê `annotations/pointclouds/tracklet_labels.xml` e gera um `.txt` por frame em `labels/`.

**Variáveis de controle (ajustar conforme necessidade do record):**

```bash
# Convenção do eixo Z no XML
Z_MODE=center          # tz é o centróide (padrão)
Z_MODE=bottom          # tz é a base da caixa → converte para centro: z + h/2
Z_MODE=top             # tz é o topo → converte para centro: z - h/2

# Convenção do yaw no XML
YAW_OFFSET=0.0         # offset adicional em radianos (padrão: 0)
YAW_NEGATE=0           # negatar o yaw antes do offset (0=não, 1=sim)

# Exemplo: se o XML usa convenção de câmera (+Y forward, yaw = 0 em +Y)
YAW_OFFSET=1.5707963 bash tools/convert_tracklets.sh

# Exemplo: se yaw é no sentido horário e precisa ser negado
YAW_NEGATE=1 YAW_OFFSET=0 bash tools/convert_tracklets.sh
```

> ⚠️ Se não souber qual convenção usar, consulte [docs/gt_adjustments.md](gt_adjustments.md)
> para o processo completo de diagnóstico.

### Passo 3 — Gerar arquivos de índice (PKLs)

```bash
python tools/create_bev_infos.py tools/cfgs/dataset_configs/bev_record_dataset.yaml
```

Gera em `data/bev_dataset/record_xxx/`:
- `bev_infos_train.pkl` / `bev_infos_val.pkl` — índice de frames com metadados
- `bev_dbinfos_train.pkl` — índice do banco de GT para augmentação `gt_sampling`
- `gt_database/` — segmentos de nuvem de pontos recortados por objeto
- `camera_metadata_{train,val}.json` — calibrações por frame em formato JSON

O script usa as classes definidas em `CLASS_NAMES` do YAML, ou detecta automaticamente
a partir dos arquivos `.txt` se não especificado.

### Verificar qualidade do GT (recomendado)

Após gerar os labels, verificar se as caixas 3D estão alinhadas com as nuvens de pontos:

```bash
# 1. Diagnóstico visual — gera painel BEV com diferentes hipóteses de yaw/z
python tools/diag_gt_hypotheses.py \
  --data_root data/bev_dataset/record_2025-10-15_09-54-30 \
  --frame_index 0 \
  --out debug_vis/hypothesis_frame0.png

# 2. Diagnóstico quantitativo — mede pontos dentro das caixas por hipótese
python tools/validate_bev_box_geometry.py \
  --data_root data/bev_dataset/record_2025-10-15_09-54-30 \
  --max_frames 20

# 3. Estatísticas das caixas GT (dimensões e contagens por classe)
python tools/analyze_bev_box_stats.py \
  --data_root data/bev_dataset/record_2025-10-15_09-54-30 \
  --class_order carga,estrutura,humano,maquina,navegavel,obstrucao

# 4. Visualização do ground truth no BEV
python tools/visualize_bev_gt.py \
  --dataset_root data/bev_dataset/record_2025-10-15_09-54-30 \
  --xlim -40,40 --ylim -40,40 --show_class_name \
  frame --index 0 --output debug_vis/gt_frame0.png
```

### Verificar o dataloader multimodal

```bash
# Carrega um batch e mostra shapes — útil para diagnosticar problemas de câmera
cd <raiz-do-projeto>
conda activate unitr
python tools/check_multimodal_dataloader.py \
  --cfg_file tools/cfgs/dataset_configs/bev_record_multimodal_dataset.yaml \
  --batch_size 1 --workers 0
```

Saída esperada:
```
Dataset: BevRecordDataset | samples: 25
Batch keys:
  - camera_imgs: (1, 3, 3, 256, 704)   # (B, N_cams, C, H, W)
  - lidar2image: (1, 3, 4, 4)           # (B, N_cams, 4, 4)
  - voxels: (N_voxels, 5, 4)
  ...
```

---

## 5. Treinamento

Todos os scripts de treino devem ser executados a partir da **raiz do repositório**.
As saídas vão para `output/custom_models/<modelo>/<tag>/`.

### 5.1 Fine-tuning do UniTR (detecção) a partir dos pesos pretrained

Fluxo principal para adaptar o backbone UniTR (treinado no nuScenes) ao dataset BEV:

```bash
# Garantir que os pesos estão em weights/
ls weights/unitr_mapseg.pth

# Fine-tuning com configurações padrão
bash tools/scripts/finetuning_train.sh

# Com parâmetros customizados
bash tools/scripts/finetuning_train.sh \
  --epochs 50 \
  --batch-size 1 \
  --tag finetune_v1 \
  --ckpt-save-interval 5 \
  --num-epochs-to-eval 3
```

**O que o script faz automaticamente:**
- Ignora os pesos dos heads de classe (`dense_head.heatmap_head.*`) e da view-transform
  (`vtransform.*`) ao carregar o pretrained — essas camadas são reinicializadas para o dataset BEV
- Salva `loss_history.csv` e `loss_curves.png` ao final
- Executa avaliação nas últimas N épocas após o treino

**Parâmetros principais do `finetuning_train.sh`:**

| Flag | Padrão | Descrição |
|------|--------|-----------|
| `--cfg` | `tools/cfgs/custom_models/bev_record_unitr.yaml` | Config do modelo |
| `--pretrained` | `weights/unitr_mapseg.pth` | Pesos de inicialização |
| `--epochs` | `30` | Número de épocas |
| `--batch-size` | `1` | Batch size (recomendado 1 para 8 GB VRAM) |
| `--workers` | `0` | Workers do DataLoader |
| `--tag` | `bev_finetune_YYYYMMDD_HHMMSS` | Tag do experimento |
| `--ckpt` | — | Retomar de checkpoint existente (substitui `--pretrained`) |
| `--num-epochs-to-eval` | `1` | Quantas épocas finais avaliar |
| `--ckpt-save-interval` | `10` | Salvar ckpt a cada N épocas |
| `--use-amp` | — | Habilitar mixed precision (reduz VRAM) |
| `--skip-eval` | — | Não rodar avaliação após treino |
| `--ignore-prefix PREFIX` | — | Ignorar keys adicionais no pretrained |

### 5.2 Treino do zero (UniTR — detecção)

```bash
bash tools/scripts/train_bev_unitr.sh \
  --epochs 30 \
  --tag train_v1 \
  --ckpt-save-interval 5
```

### 5.3 Treino do modelo de mapa (UniTR-MAP)

O UniTR-MAP é treinado **em cima** de um checkpoint já treinado de detecção:

```bash
bash tools/scripts/train_bev_unitr_map.sh \
  --pretrained output/custom_models/bev_record_unitr/finetune_v1/ckpt/checkpoint_epoch_30.pth \
  --epochs 200 \
  --tag map_v1 \
  --ckpt-save-interval 10
```

> O script ignora automaticamente os pesos do `dense_head` de detecção e inicializa
> o novo head de segmentação BEV do zero.

### 5.4 Retomar um treino interrompido

```bash
# O script detecta automaticamente o último checkpoint em output/.../ckpt/
# Basta fornecer o mesmo --tag do treino anterior:
bash tools/scripts/finetuning_train.sh \
  --tag finetune_v1 \
  --epochs 50

# Ou fornecer o checkpoint explicitamente:
bash tools/scripts/finetuning_train.sh \
  --ckpt output/custom_models/bev_record_unitr/finetune_v1/ckpt/checkpoint_epoch_20.pth \
  --tag finetune_v1 \
  --epochs 50
```

### 5.5 Chamada direta ao `train.py`

```bash
conda activate unitr
export CUDA_HOME=$CONDA_PREFIX UNITR_THREE_NN_CHUNK=64

python tools/train.py \
  --cfg_file tools/cfgs/custom_models/bev_record_unitr.yaml \
  --batch_size 1 \
  --workers 0 \
  --epochs 30 \
  --extra_tag meu_experimento \
  --pretrained_model weights/unitr_mapseg.pth \
  --pretrained_ignore_prefixes dense_head.heatmap_head dense_head.class_encoding vtransform \
  --ckpt_save_interval 5 \
  --num_epochs_to_eval 2 \
  --logger_iter_interval 20
```

### 5.6 Sanity check — 1 época sem avaliação

Verificar que o pipeline de dados e o modelo estão funcionando antes de treinar:

```bash
bash tools/scripts/sanity_check.sh
```

### Estrutura do diretório de saída por experimento

```
output/custom_models/bev_record_unitr/<tag>/
├── experiment_meta.yaml        ← metadados automáticos (git hash, hostname, LR, etc.)
├── bev_record_unitr.yaml       ← cópia do config usado
├── train_YYYYMMDD-HHMMSS.log   ← log completo do treino
├── loss_history.csv            ← loss por época (epoch, loss, loss_heatmap, ...)
├── loss_curves.png             ← gráfico das curvas de loss
├── ckpt/
│   ├── checkpoint_epoch_10.pth
│   ├── checkpoint_epoch_20.pth
│   └── ...
├── tensorboard/                ← logs do TensorBoard
└── eval/
    └── eval_with_train/
        └── epoch_30/val/       ← resultados de avaliação por época
```

---

## 6. Avaliação e Inferência

### 6.1 Avaliação de um checkpoint específico

```bash
python tools/test.py \
  --cfg_file tools/cfgs/custom_models/bev_record_unitr.yaml \
  --batch_size 1 \
  --workers 0 \
  --ckpt output/custom_models/bev_record_unitr/finetune_v1/ckpt/checkpoint_epoch_30.pth \
  --extra_tag eval_v1
```

### 6.2 Avaliação de todos os checkpoints de uma pasta

```bash
python tools/test.py \
  --cfg_file tools/cfgs/custom_models/bev_record_unitr.yaml \
  --batch_size 1 \
  --ckpt_dir output/custom_models/bev_record_unitr/finetune_v1/ckpt \
  --eval_all \
  --extra_tag eval_all_v1
```

### 6.3 Avaliação do modelo de mapa (UniTR-MAP)

```bash
bash tools/scripts/eval_bev_unitr_map.sh \
  --ckpt output/custom_models/bev_record_unitr_map/map_v1/ckpt/checkpoint_epoch_50.pth \
  --tag eval_map_v1
```

Ou diretamente:

```bash
python tools/test.py \
  --cfg_file tools/cfgs/custom_models/bev_record_unitr_map.yaml \
  --batch_size 1 \
  --ckpt <caminho_do_ckpt> \
  --extra_tag eval_map_v1 \
  --eval_map \
  --save_to_file
```

### 6.4 Medir latência de inferência

```bash
python tools/test.py \
  --cfg_file tools/cfgs/custom_models/bev_record_unitr.yaml \
  --batch_size 1 \
  --ckpt <caminho> \
  --infer_time
```

### 6.5 Métricas de avaliação

O framework usa a métrica **KITTI AP (Average Precision)** adaptada para as 6 classes do dataset.
Os resultados são salvos em `output/.../eval/epoch_<N>/val/` e logados no arquivo `.log`.

Para o modelo de mapa, são calculados **IoU por classe** (segmentação BEV semântica).

---

## 7. Ferramentas de Visualização

### 7.1 Visualizar Ground Truth no BEV

```bash
# Frame único — gera imagem PNG
python tools/visualize_bev_gt.py \
  --dataset_root data/bev_dataset/record_2025-10-15_09-54-30 \
  --xlim -40,40 --ylim -40,40 \
  --show_class_name \
  frame --index 0 --output debug_vis/gt_frame0.png

# Especificar por timestamp
python tools/visualize_bev_gt.py \
  --dataset_root data/bev_dataset/record_2025-10-15_09-54-30 \
  frame --frame 1760532874.604852 --output debug_vis/gt_ts.png

# Gerar vídeo de todo o split de validação
python tools/visualize_bev_gt.py \
  --dataset_root data/bev_dataset/record_2025-10-15_09-54-30 \
  video --split val --fps 5 --output debug_vis/gt_val.mp4

# Visualização 3D interativa com Open3D
python tools/visualize_bev_gt.py \
  --dataset_root data/bev_dataset/record_2025-10-15_09-54-30 \
  open3d --frame 1760532874.604852
```

### 7.2 Visualizar predições do modelo (detecção + mapa)

```bash
# Roda inferência em um frame e gera imagem qualitativa com BEV + projeção nas câmeras
python tools/visualize_bev_predictions.py \
  --image data/bev_dataset/record_2025-10-15_09-54-30/data/zed_left/1760532874.604852.png \
  --det-cfg tools/cfgs/custom_models/bev_record_unitr.yaml \
  --det-ckpt output/custom_models/bev_record_unitr/finetune_v1/ckpt/checkpoint_epoch_30.pth \
  --score-thresh 0.3

# Com o modelo de mapa também:
python tools/visualize_bev_predictions.py \
  --image data/bev_dataset/record_2025-10-15_09-54-30/data/zed_left/1760532874.604852.png \
  --det-cfg tools/cfgs/custom_models/bev_record_unitr.yaml \
  --det-ckpt <det_ckpt> \
  --map-cfg tools/cfgs/custom_models/bev_record_unitr_map.yaml \
  --map-ckpt <map_ckpt> \
  --score-thresh 0.3 \
  --seg-thresh 0.5
```

### 7.3 Diagnóstico de qualidade do GT

```bash
# Painel visual com múltiplas hipóteses de yaw/z lado a lado
python tools/diag_gt_hypotheses.py \
  --data_root data/bev_dataset/record_2025-10-15_09-54-30 \
  --frame_index 0 \
  --out debug_vis/hypothesis_frame0.png

# Diagnóstico quantitativo (mede pontos dentro das caixas)
python tools/validate_bev_box_geometry.py \
  --data_root data/bev_dataset/record_2025-10-15_09-54-30 \
  --max_frames 20
```

### 7.4 Visualização dos estágios do pipeline

```bash
# Mostra como os dados são transformados em cada etapa do pipeline
python tools/plot_pipeline_stages.py \
  --data_root data/bev_dataset/record_2025-10-15_09-54-30 \
  --frame_index 0
```

---

## 8. Scripts Utilitários

| Script | Uso |
|--------|-----|
| `tools/convert_pcds.sh` | Converte PCDs brutos para NPY |
| `tools/convert_tracklets.sh` | Converte XML de tracklets para TXT de labels |
| `tools/create_bev_infos.py <cfg>` | Gera os PKLs de índice do dataset |
| `tools/check_multimodal_dataloader.py` | Valida shapes do batch multimodal |
| `tools/analyze_bev_box_stats.py` | Estatísticas de dimensões das caixas GT por classe |
| `tools/validate_bev_box_geometry.py` | Diagnóstico quantitativo de alinhamento do GT |
| `tools/diag_gt_hypotheses.py` | Diagnóstico visual das hipóteses de yaw/z |
| `tools/plot_pipeline_stages.py` | Visualiza os estágios de transformação |
| `tools/compare_experiments.py` | Compara métricas de múltiplos experimentos |
| `tools/pcd_to_npy.py` | Conversor PCD→NPY (chamado por convert_pcds.sh) |
| `tools/xml_tracklets_to_labels.py` | Conversor XML→TXT (chamado por convert_tracklets.sh) |

---

## 9. Gerenciamento de Experimentos

### Acompanhar métricas de runs

Cada treino salva automaticamente:
- `experiment_meta.yaml` — metadados (git hash, hostname, hiperparâmetros)
- `loss_history.csv` — loss por época
- `loss_curves.png` — gráfico visual

### Comparar runs

```bash
# Todos os runs de um modelo:
python tools/compare_experiments.py output/custom_models/bev_record_unitr/

# Runs específicos:
python tools/compare_experiments.py \
  output/custom_models/bev_record_unitr/finetune_v1 \
  output/custom_models/bev_record_unitr/finetune_v2

# Exportar como CSV:
python tools/compare_experiments.py output/custom_models/bev_record_unitr/ --csv > runs.csv
```

### Monitorar com TensorBoard

```bash
tensorboard --logdir output/custom_models/bev_record_unitr/finetune_v1/tensorboard
# Abrir: http://localhost:6006
```

### Nota sobre experimentos legados

Experimentos realizados antes da reorganização do repositório estão em
`output/cfgs/custom_models/...`. Os novos ficam em `output/custom_models/...`
(sem o segmento `cfgs/`). Ambos podem ser avaliados passando o caminho do ckpt explicitamente.

---

## 10. Docker — Reprodução em outra máquina

Ver [docker/README.md](../docker/README.md) para o guia completo.

Resumo de início rápido:

```bash
# 1. Build da imagem (necessário apenas uma vez por máquina)
bash docker/build.sh

# 2. Configurar caminhos locais
cp docker/.env.example docker/.env
# Editar docker/.env: DATA_DIR, WEIGHTS_DIR, GPUS, etc.

# 3. Rodar fine-tuning
EXTRA_TAG=repro_v1 docker compose -f docker/docker-compose.yml up finetune

# 4. Rodar avaliação
CKPT=/workspace/unitr/output/custom_models/bev_record_unitr/repro_v1/ckpt/checkpoint_epoch_30.pth \
  docker compose -f docker/docker-compose.yml up eval
```

**Requisitos de hardware:**
- GPU NVIDIA com compute capability ≥ 8.0
- ≥ 8 GB VRAM (testado em RTX 5060 Ti 8 GB com batch_size=1)
- ≥ 16 GB RAM do sistema
