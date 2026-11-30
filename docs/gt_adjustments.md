# Prompt Codex — Ajustes Essenciais para Qualidade do Ground Truth (BEV Record Dataset)

## Contexto

Este projeto usa o framework OpenPCDet (UniTR) para detecção 3D com dados de um dataset customizado
chamado `bev_record`. O pipeline de dados passa pelas seguintes etapas:

1. `convert_pcds.sh` → converte `.pcd` → `.npy` (pontos LiDAR, shape N×4: x,y,z,intensity)
2. `convert_tracklets.sh` + `xml_tracklets_to_labels.py` → converte `tracklet_labels.xml` → `labels/{timestamp}.txt`
   (formato por linha: `x y z l w h yaw class_name`, todos no frame LiDAR)
3. `create_bev_infos.py` → serializa metadados em `bev_infos_{train,val}.pkl`
4. `custom_dataset.py` → DataLoader que lê `.npy` + `.txt` e alimenta o modelo
5. `data_processor.py` → voxelização, range clipping, augmentação

O modelo usa convenção OpenPCDet:
- Eixo X aponta para frente, Y para a esquerda, Z para cima (frame LiDAR)
- Caixa 3D: `[x, y, z, l, w, h, yaw]` onde (x,y,z) é o **centróide**, (l,w,h) são comprimento/largura/altura
- **yaw = 0 quando o eixo longo (l) da caixa aponta em +X**; cresce no sentido anti-horário visto de cima

Arquivos-chave:
- `tools/xml_tracklets_to_labels.py` — conversão de XML para labels
- `tools/convert_tracklets.sh` — wrapper shell com variáveis Z_MODE, YAW_OFFSET, YAW_NEGATE
- `pcdet/datasets/custom/custom_dataset.py` — DataLoader customizado
- `pcdet/datasets/processor/data_processor.py` — voxelização e filtragem
- `tools/cfgs/dataset_configs/bev_record_dataset.yaml` — configuração do dataset
- `tools/validate_bev_box_geometry.py` — testa hipóteses de yaw/z quantitativamente
- `tools/diag_gt_hypotheses.py` — visualiza hipóteses de yaw/z em painéis BEV lado a lado
- `tools/plot_pipeline_stages.py` — visualiza os estágios de transformação do pipeline

---

## Problemas Identificados e Ajustes Essenciais

### AJUSTE 1 — Validar e corrigir a convenção de Yaw

**Problema:** O XML de tracklets pode usar yaw=0 em +Y (convenção câmera/EGO) em vez de +X
(convenção OpenPCDet/LiDAR). Isso causa caixas orientadas incorretamente no BEV mesmo
que a posição (x,y,z) esteja certa.

**Como diagnosticar:**
```bash
# Teste quantitativo — hipótese com mais pontos dentro das caixas é a correta
conda activate unitr
python tools/validate_bev_box_geometry.py \
  --data_root data/bev_dataset/record_2025-10-15_09-54-30 \
  --max_frames 20

# Teste visual — gera grid de painéis BEV para cada hipótese
python tools/diag_gt_hypotheses.py \
  --data_root data/bev_dataset/record_2025-10-15_09-54-30 \
  --frame_index 0 \
  --out debug_vis/hypothesis_frame0.png
```

**O que procurar:** A hipótese com maior `nonzero` ratio e maior `avg_pts` nos resultados de
`validate_bev_box_geometry.py` é a que melhor descreve os dados. Visualmente em
`diag_gt_hypotheses.py`, as caixas devem envolver os clusters de pontos correspondentes.

**Correção:** Reexecutar `convert_tracklets.sh` com as variáveis corretas:
```bash
# Se yaw precisar de offset de 90°:
YAW_OFFSET=1.5707963 ./tools/convert_tracklets.sh

# Se yaw precisar ser negado:
YAW_NEGATE=1 ./tools/convert_tracklets.sh

# Se ambos:
YAW_NEGATE=1 YAW_OFFSET=1.5707963 ./tools/convert_tracklets.sh
```

Após reconverter, recriar os infos:
```bash
python tools/create_bev_infos.py --cfg_file tools/cfgs/dataset_configs/bev_record_dataset.yaml
```

---

### AJUSTE 2 — Validar e corrigir a convenção de Z (centróide vs base/topo)

**Problema:** O campo `tz` no XML pode representar a base ou o topo da caixa em vez do
centróide. Se não corrigido, as caixas ficam deslocadas verticalmente, prejudicando o filtro
por range em `data_processor.py` e a augmentação `gt_sampling`.

**Como diagnosticar:** No output de `validate_bev_box_geometry.py`, comparar:
- `raw` vs `z_plus_h2` (tz = base) vs `z_minus_h2` (tz = topo)
A hipótese com mais pontos dentro das caixas indica a convenção real.

Visualmente em `plot_pipeline_stages.py`, verificar se as caixas aparecem dentro dos clusters
de pontos ou flutuando/afundadas.

**Correção:** Reexecutar a conversão com o z_mode correto:
```bash
# Se tz é a base da caixa:
Z_MODE=bottom ./tools/convert_tracklets.sh

# Se tz é o topo:
Z_MODE=top ./tools/convert_tracklets.sh
```

---

### AJUSTE 3 — Verificar alinhamento do frame de coordenadas das anotações

**Problema:** As coordenadas `(tx, ty, tz)` no XML podem estar no frame EGO/base do robô, não
no frame LiDAR. O script `xml_tracklets_to_labels.py` **não aplica** nenhuma transformação de
frame — assume que as coordenadas já estão no frame LiDAR.

**Como diagnosticar:**
```bash
# Renderizar um frame com os pontos e as caixas
python tools/visualize_bev_gt.py \
  --dataset_root data/bev_dataset/record_2025-10-15_09-54-30 \
  --xlim -30,30 --ylim -30,30 --show_class_name \
  frame --index 0
```

Se as caixas aparecerem sistematicamente deslocadas em relação aos clusters de pontos
(mesmo com yaw e z corretos), o frame de coordenadas está errado.

**Correção necessária em `xml_tracklets_to_labels.py`:** Adicionar transformação
`T_base_lidar` (lida de `matrizes_finais_bev.json`) para converter poses do frame base
para o frame LiDAR antes de salvar os labels. Esta é a transformação mais crítica e requer
código novo na função `build_labels_per_frame`.

A matriz a usar é `T_base_lidar` do JSON, campo `lidar_front_link`. A transformação de cada
pose é:
```python
import numpy as np
# pose_base: [x, y, z, 1] no frame base
# T_base_lidar: 4×4, transforma base → LiDAR (ou inversa, depender da convenção do JSON)
pose_lidar = T_lidar_base @ pose_base  # verificar convenção do JSON
```

---

### AJUSTE 4 — Corrigir o split treino/validação para ser temporal

**Problema:** Em `xml_tracklets_to_labels.py` (linhas 189-200), o split 80/20 é feito sobre
a lista de timestamps sortidos como **strings**, não como números. Timestamps como float
`1760532874.604852` sortidos como string podem não preservar a ordem cronológica. Além disso,
o corte por posição no array faz com que o mesmo tracklet apareça tanto em treino quanto em val.

**Correção:** Em `xml_tracklets_to_labels.py`, na função `main()`, substituir o split por:
```python
sample_ids = sorted(labels_dict.keys(), key=lambda x: float(x))  # sort numérico
n = len(sample_ids)
ntrain = int(n * 0.8)
# train = primeiros 80% (início da sequência), val = últimos 20% (fim da sequência)
```

Isso garante que val sempre contém frames do final da gravação, sem sobreposição de tracklets.

---

### AJUSTE 5 — Verificar integridade do grid de voxelização

**Problema:** O grid size `(range_max - range_min) / voxel_size` deve resultar em inteiro exato.
Com `POINT_CLOUD_RANGE=[-75.2, -75.2, -2, 75.2, 75.2, 4]` e `VOXEL_SIZE=[0.1, 0.1, 0.15]`:
- XY: `150.4 / 0.1 = 1504.0` ✓
- Z: `6.0 / 0.15 = 40.0` ✓

Se o range ou voxel_size for alterado, verificar se a divisão é exata. Se não for, o
`VoxelGenerator` do spconv trunca silenciosamente e o último voxel fica fora do range real.

**Como verificar automaticamente:**
```python
import numpy as np
pc_range = np.array([-75.2, -75.2, -2, 75.2, 75.2, 4])
voxel_size = np.array([0.1, 0.1, 0.15])
grid = (pc_range[3:] - pc_range[:3]) / voxel_size
assert np.allclose(grid, np.round(grid)), f"Grid não-inteiro: {grid}"
```

---

### AJUSTE 6 — Validar a cadeia de calibração câmera↔LiDAR (se usando câmeras)

**Problema:** A construção de `lidar2image` em `custom_dataset.py` (linhas 531-542) depende de
`sensor2lidar_rotation` e `sensor2lidar_translation` lidos de `matrizes_finais_bev.json`. Se
a convenção do JSON for `sensor_to_base` (em vez do padrão `base_to_sensor`), as matrizes
ficam invertidas.

**Como diagnosticar:** Selecionar um objeto visível em uma câmera e no LiDAR:
```python
# Pegar centróide de uma caixa GT e projetar na imagem
from pcdet.datasets.custom.custom_dataset import CustomDataset
# ... carregar dataset ...
info = dataset.custom_infos[0]
cam_info = info['cams']['zed_left']
lidar2image = cam_info['lidar2image']  # 4×4
# Pegar centro de uma caixa
box = info['annos']['gt_boxes_lidar'][0]  # [x, y, z, l, w, h, yaw]
pt = np.array([box[0], box[1], box[2], 1.0])
uv = lidar2image @ pt
uv = uv[:2] / uv[2]  # perspectiva
print(f"Projeção pixel: ({uv[0]:.1f}, {uv[1]:.1f})")
# Deve cair dentro da imagem e sobre o objeto visível
```

**Correção:** Se a projeção estiver errada, alterar `SENSOR_POSE_CONVENTION: 'sensor_to_base'`
no YAML de configuração da câmera ou verificar se a matriz no JSON precisa ser transposta/invertida.

---

## Ordem de Execução Recomendada

```
1. python tools/diag_gt_hypotheses.py --frame_index 0  # diagnóstico visual rápido
2. python tools/validate_bev_box_geometry.py --max_frames 20  # diagnóstico quantitativo
3. python tools/plot_pipeline_stages.py --frame_index 0  # ver todo o pipeline
4. Ajustar convert_tracklets.sh com Z_MODE / YAW_OFFSET / YAW_NEGATE conforme indicado
5. Reexecutar: ./tools/convert_tracklets.sh
6. Reexecutar: python tools/create_bev_infos.py --cfg_file tools/cfgs/dataset_configs/bev_record_dataset.yaml
7. Repetir steps 1-3 para confirmar que as caixas estão alinhadas
8. Iniciar o treino: python tools/train.py ...
```

---

## Checklist de Qualidade do GT

- [ ] Caixas alinham com clusters de pontos no BEV (visual, `diag_gt_hypotheses.py`)
- [ ] Hipótese `raw` tem o maior `nonzero_ratio` em `validate_bev_box_geometry.py`
- [ ] Z das caixas está dentro do range `[-2, 4]` para a maioria das classes
- [ ] Nenhuma classe tem `avg_pts < 5` (filtro `filter_by_min_points` no gt_sampling)
- [ ] Split temporal: val usa timestamps > que todos os timestamps de treino
- [ ] Grid size é inteiro exato para o range e voxel_size escolhidos
- [ ] `bev_infos_train.pkl` e `bev_infos_val.pkl` existem e têm frames > 0
