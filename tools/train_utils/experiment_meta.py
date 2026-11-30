"""
experiment_meta.py
------------------
Gera um arquivo experiment_meta.yaml no diretório de saída de cada run,
contendo informações de rastreabilidade: configuração usada, commit git,
hostname, parâmetros de treino e timestamp de início.

Uso (chamado automaticamente por tools/train.py):
    from train_utils.experiment_meta import write_experiment_meta
    write_experiment_meta(output_dir, args, cfg)
"""

import datetime
import socket
import subprocess
from pathlib import Path

import yaml


def _git_info() -> dict:
    """Coleta informações do repositório git atual."""
    def _run(cmd):
        try:
            return subprocess.check_output(
                cmd, stderr=subprocess.DEVNULL
            ).decode().strip()
        except Exception:
            return "unknown"

    hash_ = _run(["git", "rev-parse", "--short", "HEAD"])
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    dirty_output = _run(["git", "status", "--porcelain"])
    dirty = bool(dirty_output and dirty_output != "unknown")

    return {
        "hash": hash_,
        "branch": branch,
        "dirty": dirty,
    }


def write_experiment_meta(output_dir: Path, args, cfg) -> Path:
    """
    Salva experiment_meta.yaml em output_dir com metadados do experimento.

    Parâmetros
    ----------
    output_dir : Path
        Diretório de saída do experimento (onde ficam logs, ckpts etc.)
    args :
        Namespace retornado por parse_config() em train.py
    cfg :
        Configuração EasyDict do experimento

    Retorna
    -------
    Path do arquivo salvo.
    """
    meta = {
        "experiment": {
            "tag": args.extra_tag,
            "cfg_file": args.cfg_file,
            "model_name": cfg.MODEL.get("NAME", "unknown"),
            "dataset": cfg.DATA_CONFIG.get("DATASET", "unknown"),
            "class_names": cfg.get("CLASS_NAMES", []),
            "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "workers": args.workers,
            "use_amp": getattr(args, "use_amp", False),
            "fix_random_seed": getattr(args, "fix_random_seed", False),
            "pretrained_model": getattr(args, "pretrained_model", None),
            "resume_ckpt": getattr(args, "ckpt", None),
            "pretrained_ignore_prefixes": getattr(args, "pretrained_ignore_prefixes", None),
            "pretrained_ignore_regex": getattr(args, "pretrained_ignore_regex", None),
            "optimizer": cfg.OPTIMIZATION.get("OPTIMIZER", "unknown"),
            "lr": cfg.OPTIMIZATION.get("LR", None),
            "weight_decay": cfg.OPTIMIZATION.get("WEIGHT_DECAY", None),
        },
        "environment": {
            "hostname": socket.gethostname(),
            "git": _git_info(),
        },
    }

    meta_path = output_dir / "experiment_meta.yaml"
    with open(meta_path, "w", encoding="utf-8") as f:
        yaml.dump(meta, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    return meta_path
