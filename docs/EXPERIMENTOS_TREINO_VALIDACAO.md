# Experimentos de Treino e Validacao

Este documento organiza os experimentos de treino e validacao para o estado atual do repositorio, antes de novas implementacoes. O foco e o pipeline `BEV Record + UniTR`, cobrindo deteccao 3D multimodal e segmentacao de mapa BEV.

O objetivo aqui nao e introduzir codigo novo, e sim deixar claro:

- o que ja esta estruturado no projeto;
- o que ja foi exercitado em runs anteriores;
- o que ja pode ser testado agora apenas com configuracao e dados;
- o que ainda depende de pequenas implementacoes ou novas estruturas de dataset;
- como priorizar os proximos experimentos de forma rastreavel.

## 1. Estado atual do repositorio

### 1.1 Datasets e estrutura local ja existentes

O repositorio ja contem uma estrutura funcional para dataset customizado em formato OpenPCDet, com o dataset principal em:

`data/bev_dataset/record_2025-10-15_09-54-30`

Esse dataset ja esta organizado com os elementos necessarios para treino e validacao:

- `points/`
- `labels/`
- `ImageSets/train.txt` e `ImageSets/val.txt`
- `calibrations/`
- `data/zed_left`, `data/fisheye_left`, `data/fisheye_right`
- `gt_database/`
- arquivos de poses e extrinsecos usados para camera e mapa

Tambem ha suporte no codigo para:

- camera + lidar sincronizados;
- mapa rasterizado para segmentacao BEV;
- geracao de `infos` e metadados auxiliares.

### 1.2 Configs principais ja criados

Os principais arquivos ativos para o fluxo atual sao:

- Deteccao multimodal: `tools/cfgs/custom_models/bev_record_unitr.yaml`
- Segmentacao de mapa: `tools/cfgs/custom_models/bev_record_unitr_map.yaml`
- Dataset multimodal de deteccao: `tools/cfgs/dataset_configs/bev_record_multimodal_dataset.yaml`
- Dataset multimodal com mapa: `tools/cfgs/dataset_configs/bev_record_multimodal_map_dataset.yaml`

No estado atual:

- a deteccao usa `UniTR` com camera + lidar;
- a segmentacao de mapa usa `UniTRMAP` com `BEVSegmentationHead`;
- o split de treino/validacao e controlado por `ImageSets/train.txt` e `ImageSets/val.txt`;
- a avaliacao de deteccao segue o formato estilo KITTI;
- a avaliacao de mapa calcula IoU por threshold e `map/mean/iou@max`.

### 1.3 Scripts e utilitarios ja disponiveis

O repositorio ja tem scripts suficientes para uma primeira rodada consistente de pesquisa experimental:

- Preparacao de infos: `tools/create_bev_infos.py`
- Sanity check do dataloader: `tools/check_multimodal_dataloader.py`
- Treino base de deteccao: `tools/scripts/train_bev_unitr.sh`
- Fine-tuning com pesos pretrained: `tools/scripts/finetuning_train.sh`
- Treino de mapa com bootstrap da deteccao: `tools/scripts/train_bev_unitr_map.sh`
- Avaliacao: `tools/test.py`
- Comparacao entre runs: `tools/compare_experiments.py`
- Estatisticas de caixas: `tools/analyze_bev_box_stats.py`
- Diagnostico de geometria/rotacao: `tools/diag_gt_hypotheses.py`
- Visualizacao de GT: `tools/visualize_bev_gt.py`
- Visualizacao de predicoes: `tools/visualize_bev_predictions.py`

### 1.4 Estrutura de saida de experimentos

Hoje existem dois layouts relevantes de output:

- legado: `output/cfgs/custom_models/...`
- novo layout previsto no `train.py`: `output/custom_models/...`

O codigo ja foi adaptado para simplificar o path dos novos experimentos, mas os runs historicos observados no repositorio ainda estao principalmente no layout legado. O utilitario `tools/compare_experiments.py` ja aceita os dois formatos.

### 1.5 Historico de runs ja presentes

Pelo estado atual de `output/`, o projeto ja passou por:

- `sanity` runs de treino e avaliacao;
- `finetune` de deteccao;
- `threshold` sweeps de pos-processamento;
- `map_smoke`, `map_bootstrap` e `map_resume`;
- runs mais longos de deteccao e de mapa.

Exemplos encontrados:

- Deteccao: `finetune_bev_v1`, `finetune_bev_v1_cont`, `train_from_finetune_weights`
- Mapa: `map_bootstrap_1ep`, `bev_map_resume_fix`, `bev_map_resume_eval_fix`

Isso e importante porque evita repetir testes exploratorios ja cobertos e ajuda a separar:

- validacao de infraestrutura;
- treino real de baseline;
- ajuste de threshold;
- transferencia deteccao -> mapa.

## 2. O que o pipeline suporta hoje sem nova implementacao

Ja e possivel executar imediatamente:

- treino `from scratch` em dados reais;
- fine-tuning a partir de pesos externos ou internos;
- treino de segmentacao de mapa inicializado por pesos de deteccao;
- avaliacao quantitativa de deteccao e de mapa;
- comparacao entre runs;
- diagnostico qualitativo e geometrico;
- experimentos de hiperparametros feitos por variacao de `yaml` e flags de shell.

Em outras palavras, o projeto ja suporta muito bem o bloco:

- real only;
- pretrained -> real;
- detection -> map;
- sweep de treinamento e pos-processamento.

## 3. O que ainda nao esta plenamente estruturado

Alguns experimentos pedidos fazem sentido, mas ainda nao aparecem como fluxo fechado no codigo atual:

- pre-treinamento formal em dados simulados com pipeline dedicado;
- treino conjunto real + simulado com sampler balanceado por dominio;
- curriculum automatizado simulado -> real;
- ablacoes por dominio com metricas separadas por origem do dado;
- variacoes estruturais maiores do modelo orientadas por fraquezas observadas.

Esses itens podem ser organizados em dois grupos:

### 3.1 Ja possiveis com preparacao de dados e novas configs

- treino apenas em simulado;
- pre-treinamento em simulado seguido de fine-tuning em real;
- treino em dados reais + simulados via dataset fisicamente mesclado no mesmo layout;
- comparacao entre diferentes proporcoes de dados se a mescla for feita offline.

### 3.2 Dependem de pequenas implementacoes

- dataset multi-root com duas fontes nativas, sem mesclar arquivos manualmente;
- sampler com ponderacao entre real e simulado;
- logs e metricas por dominio;
- experiment launcher para grid de hiperparametros;
- ablacoes de arquitetura com maior automacao.

## 4. Protocolo recomendado de validacao

Antes de ampliar o espaco experimental, vale padronizar a leitura de resultado.

### 4.1 Para deteccao

Usar como criterio principal:

- metricas de validacao no split `val`;
- AP da avaliacao estilo KITTI;
- recalls registrados em `RECALL_THRESH_LIST`;
- inspecao qualitativa de falso positivo, falso negativo e erro de orientacao.

Usar como criterio auxiliar:

- `loss_history.csv`;
- `loss_curves.png`;
- estabilidade do treino;
- numero medio de objetos previstos;
- inspeccao visual em `tools/visualize_bev_predictions.py`.

Nao escolher o melhor modelo apenas por loss de treino.

### 4.2 Para mapa

Usar como criterio principal:

- `map/mean/iou@max`;
- IoU da classe `navegavel` nos thresholds mais relevantes para uso final;
- estabilidade visual das mascaras preditas.

Usar como criterio auxiliar:

- loss final;
- artefatos salvos com `--save_to_file`;
- comparacao entre GT e predicao em casos dificeis.

### 4.3 Artefatos obrigatorios por experimento

Cada experimento deveria produzir ou preservar:

- `experiment_meta.yaml`
- `loss_history.csv`
- `loss_curves.png`
- `ckpt/`
- logs de treino
- resultados de `eval/`

Isso ja esta em boa parte suportado no fluxo atual.

## 5. Experimentos recomendados no estado atual

Abaixo esta a fila sugerida antes de mexer em arquitetura.

### Fase 0. Baselines de infraestrutura

Objetivo: garantir que as comparacoes futuras sao confiaveis.

Experimentos:

- `sanity` de 1 epoca para deteccao no dataset real
- `sanity` de 1 epoca para mapa
- checagem do dataloader multimodal
- validacao geometrica de GT e yaw
- inspecao visual de GT e predicoes

Ferramentas:

- `tools/scripts/sanity_check.sh`
- `tools/check_multimodal_dataloader.py`
- `tools/diag_gt_hypotheses.py`
- `tools/visualize_bev_gt.py`
- `tools/visualize_bev_predictions.py`

Gate para seguir:

- treino roda sem quebra;
- checkpoints e losses sao salvos;
- avaliacao fecha;
- GT parece geometricamente correto.

### Fase 1. Baselines de deteccao em dados reais

Objetivo: fixar o baseline minimo do projeto no dominio real.

Experimentos:

1. `Real scratch`
   Usa `tools/scripts/train_bev_unitr.sh` sem `--pretrained`.

2. `Real finetune externo`
   Usa `tools/scripts/finetuning_train.sh` com pesos externos como inicializacao.

3. `Real finetune interno`
   Reaproveita um checkpoint forte do proprio projeto e continua treino.

4. `Real threshold sweep`
   Mantem os pesos e varre thresholds e NMS para entender quanto do ganho e treino e quanto e pos-processamento.

Pergunta que essa fase responde:

- o modelo aprende de fato no dado real?
- vale mais comecar `from scratch` ou com inicializacao pretrained?
- o gargalo atual esta no treinamento ou no pos-processamento?

### Fase 2. Baselines de mapa

Objetivo: medir o quanto a deteccao ajuda a segmentacao de mapa.

Experimentos:

1. `Map from detection bootstrap`
   Usa `tools/scripts/train_bev_unitr_map.sh` inicializando com checkpoint de deteccao e ignorando `dense_head`.

2. `Map from scratch`
   Mesmo config de mapa, mas sem peso inicial.

3. `Map resume/long run`
   Continua o melhor run de mapa para observar se o ganho ainda existe apos o bootstrap inicial.

Pergunta que essa fase responde:

- a reutilizacao do backbone de deteccao acelera o treino de mapa?
- o ganho aparece so no inicio ou permanece no resultado final?

### Fase 3. Dados simulados

Objetivo: abrir a trilha de pre-treinamento e transferencia de dominio.

Esses experimentos ainda pedem preparacao de dataset e configs dedicadas, mas a infraestrutura principal ja comporta o fluxo.

Experimentos:

1. `Sim only scratch`
   Treinar um baseline so com dados simulados em um dataset no mesmo formato do `BevRecordDataset`.

2. `Sim pretrain -> Real finetune`
   Pre-treinar em simulado e depois usar `--pretrained_model` no treino real.

3. `Sim threshold and failure audit`
   Antes de transferir, entender em quais classes e cenarios o modelo treinado em simulado falha.

Recomendacao pratica:

- duplicar os `dataset_configs` atuais trocando apenas `DATA_PATH` e, se necessario, `CLASS_NAMES`, `MAP_CLASS_TO_KITTI` e regras de camera;
- manter exatamente o mesmo layout de diretorios para reduzir variaveis.

### Fase 4. Dados reais + simulados

Objetivo: explorar ganho de cobertura sem degradar aderencia ao mundo real.

Esse bloco ainda nao esta fechado como fluxo nativo no codigo atual, mas vale definir desde ja a estrategia experimental.

Experimentos:

1. `Merged dataset offline`
   Unir exemplos reais e simulados em uma unica arvore de dataset no formato atual, com split controlado por `ImageSets`.

2. `Sim -> Real curriculum`
   Primeiro treino em simulado, depois fine-tuning apenas em real.

3. `Joint mixed training`
   Treino unico em dados mesclados, idealmente testando proporcoes como:
   - 50/50
   - 70/30 com prioridade para real
   - 30/70 para maximizar diversidade

4. `Joint mixed + real last-mile`
   Treina em misto e fecha com poucas epocas so em real.

Hipotese principal:

- dados simulados devem ajudar cobertura e robustez;
- dados reais devem corrigir o gap de dominio;
- a melhor receita provavelmente nao sera `sim only`, mas sim `sim -> real` ou `misto -> real`.

## 6. Experimentos de hiperparametros

Esses experimentos sao importantes porque o repositorio ja tem sinais de treino longo, fine-tuning e sweep de threshold, mas ainda vale transformar isso em protocolo.

### 6.1 Prioridade alta

- `LR`: testar pelo menos 3 niveis ao redor do valor atual
- `WEIGHT_DECAY`
- numero total de epocas
- `LOSS_WEIGHTS` da `TransFusionHead`
- `CLASS_NMS_RADIUS`
- `SCORE_THRESH` e `NMS_THRESH`
- intensidade de augmentacao geometrica

### 6.2 Prioridade media

- `QUERY_RADIUS`
- `NUM_PROPOSALS`
- `DROPOUT`
- `PCT_START` do one-cycle
- resolucao do raster de mapa
- thresholds de binarizacao do mapa

### 6.3 O que medir

Para cada sweep:

- metrica principal de validacao;
- custo computacional;
- estabilidade entre seeds ou reruns;
- tipo de erro que melhora e tipo de erro que piora.

## 7. Variacoes de modelo orientadas pelos pontos fracos

Essa deve ser a fase seguinte aos baselines, nao a primeira.

### 7.1 Se houver muito falso negativo em objetos pequenos ou raros

Testar:

- ajuste de `LOSS_WEIGHTS`
- ajuste de `Hungarian cost`
- ajuste de `CLASS_NMS_RADIUS`
- reequilibrio de dados
- maior enfase em augmentacao
- mais epocas de fine-tuning em real

### 7.2 Se houver erro frequente de yaw, dimensao ou centro

Testar:

- revisao de geometria do GT com `diag_gt_hypotheses.py`
- ajuste de pesos de `bbox`, `iou` e `iou_reg`
- revisao de thresholds sugeridos por `tools/analyze_bev_box_stats.py`
- variacao no `QUERY_RADIUS`

### 7.3 Se houver dependencia fraca da camera ou fusao instavel

Testar:

- ablacoes de camera+lidar contra variantes mais simples;
- ajuste de resolucao de imagem;
- ajuste do `VTRANSFORM`;
- alteracao dos blocos de fusao `IMAGE2LIDAR` e `LIDAR2IMAGE`.

Observacao:

essas ultimas ablacoes podem exigir configs adicionais ou pequenas mudancas no codigo, entao devem entrar depois de provar que o baseline esta consistente.

### 7.4 Se o mapa falhar em contornos ou fronteiras de navegabilidade

Testar:

- thresholds do raster de GT;
- grid de saida do mapa;
- loss focal do head de segmentacao;
- treinamento com bootstrap de deteccao vs scratch;
- mais dados reais especificamente em bordas, transicoes e oclusoes.

## 8. Ordem sugerida de implementacao experimental

Para reduzir retrabalho, a fila recomendada e:

1. consolidar baseline real de deteccao;
2. consolidar baseline real de mapa;
3. padronizar comparacao entre runs e selecao de checkpoint;
4. abrir trilha `sim only`;
5. abrir trilha `sim -> real`;
6. abrir trilha `real + simulado`;
7. depois disso, entrar em variacoes de arquitetura guiadas pelos erros.

## 9. Convencao recomendada de nomes

Para melhorar leitura de `output/`, usar tags consistentes:

- `real_scratch_v1`
- `real_finetune_ext_v1`
- `real_finetune_ext_v1_lr3e4`
- `sim_scratch_v1`
- `sim2real_ft_v1`
- `mixed7030_v1`
- `map_bootstrap_det_v1`
- `map_scratch_v1`
- `weakness_smallobj_loss_v1`

Idealmente o nome do experimento deve responder:

- qual dominio de dados foi usado;
- qual estrategia de inicializacao foi usada;
- qual e a variacao principal do teste.

## 10. Comandos base para executar os experimentos

Os comandos abaixo refletem o estado atual do repositorio.

### 10.1 Preparar infos do dataset

```bash
python tools/create_bev_infos.py tools/cfgs/dataset_configs/bev_record_multimodal_dataset.yaml
```

### 10.2 Validar dataloader multimodal

```bash
python tools/check_multimodal_dataloader.py \
  --cfg_file tools/cfgs/dataset_configs/bev_record_multimodal_dataset.yaml \
  --batch_size 1 \
  --workers 0
```

### 10.3 Treino real `from scratch`

```bash
bash tools/scripts/train_bev_unitr.sh \
  --cfg tools/cfgs/custom_models/bev_record_unitr.yaml \
  --epochs 30 \
  --batch-size 1 \
  --workers 0 \
  --tag real_scratch_v1
```

### 10.4 Fine-tuning em dados reais

```bash
bash tools/scripts/finetuning_train.sh \
  --cfg tools/cfgs/custom_models/bev_record_unitr.yaml \
  --pretrained weights/unitr_mapseg.pth \
  --epochs 30 \
  --batch-size 1 \
  --workers 0 \
  --tag real_finetune_ext_v1
```

### 10.5 Treino de mapa com bootstrap da deteccao

```bash
bash tools/scripts/train_bev_unitr_map.sh \
  --cfg tools/cfgs/custom_models/bev_record_unitr_map.yaml \
  --pretrained output/cfgs/custom_models/bev_record_unitr/train_from_finetune_weights/ckpt/checkpoint_epoch_500.pth \
  --epochs 200 \
  --batch-size 1 \
  --workers 0 \
  --tag map_bootstrap_det_v1
```

### 10.6 Comparar experimentos

```bash
python tools/compare_experiments.py output/cfgs/custom_models/bev_record_unitr/
python tools/compare_experiments.py output/cfgs/custom_models/bev_record_unitr_map/
```

### 10.7 Avaliar checkpoint especifico

```bash
python tools/test.py \
  --cfg_file tools/cfgs/custom_models/bev_record_unitr.yaml \
  --ckpt output/cfgs/custom_models/bev_record_unitr/train_from_finetune_weights/ckpt/checkpoint_epoch_500.pth \
  --batch_size 1 \
  --workers 0 \
  --extra_tag real_finetune_ext_v1
```

## 11. Resumo executivo

No estado atual, o repositorio ja esta pronto para uma linha de pesquisa bem organizada em:

- treino real `from scratch`;
- fine-tuning com pesos pretrained;
- bootstrap deteccao -> mapa;
- validacao quantitativa e qualitativa;
- comparacao e rastreabilidade de runs.

O que ainda falta para cobrir completamente a agenda desejada e principalmente:

- estruturar os dados simulados no mesmo formato do dataset atual;
- definir a estrategia de mistura real + simulado;
- automatizar um pouco melhor os sweeps e as metricas por dominio.

Portanto, antes de implementar novas variantes de modelo, a prioridade correta e:

- fechar os baselines;
- medir transferencia de pesos;
- medir impacto de dados simulados;
- so depois atacar variacoes arquiteturais guiadas pelos erros reais observados.
