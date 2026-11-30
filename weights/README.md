# weights/

Este diretório armazena os pesos pretrained utilizados nos experimentos do UniTR.

Os arquivos `.pth` são ignorados pelo git (ver `.gitignore`) — **não faça commit de pesos aqui**.

## Pesos utilizados neste projeto

| Arquivo | Descrição | Origem |
|---------|-----------|--------|
| `unitr_mapseg.pth` | Pesos oficiais do UniTR (MapSeg) — backbone pretrained no nuScenes | [UniTR GitHub Releases](https://github.com/Haiyang-W/UniTR/releases) |

## Como baixar

```bash
# Opção 1: wget direto
wget -P weights/ <URL_DO_PESO>

# Opção 2: Copiar de outra máquina
scp usuario@lawson:/path/to/unitr_mapseg.pth weights/
```

## Notas

- O script `tools/scripts/finetuning_train.sh` usa por padrão `weights/unitr_mapseg.pth`
- Ao usar Docker, o diretório `weights/` é montado como read-only em `/workspace/unitr/weights/`
